import { useEffect, useRef, useState } from 'react'
import { useWavesurfer } from '@wavesurfer/react'
import WaveSurfer from 'wavesurfer.js'
import RecordPlugin from 'wavesurfer.js/dist/plugins/record.esm.js'
import Regions from 'wavesurfer.js/dist/plugins/regions.esm.js'
import encodeWav from 'audiobuffer-to-wav'
import { LoaderCircle, Pause, Play, Search, X } from 'lucide-react'
import { clipSeconds, time, type Clip } from './audio'

export function useRecorder(recording: boolean, onDone: (blob: Blob) => void, onError: (message: string) => void) {
  const container = useRef<HTMLDivElement>(null)
  const recorder = useRef<RecordPlugin | null>(null)
  const [elapsed, setElapsed] = useState<number | null>(null)
  const actions = useRef({ onDone, onError })
  actions.current = { onDone, onError }

  useEffect(() => {
    if (!recording) {
      setElapsed(null)
      return
    }
    let active = true
    const wave = WaveSurfer.create({
      container: container.current!, height: 110, waveColor: '#e9512a', cursorWidth: 0,
      barWidth: 3, barGap: 3, barRadius: 2, interact: false,
    })
    const mic = wave.registerPlugin(RecordPlugin.create({
      renderRecordedAudio: false, scrollingWaveform: true,
    }))
    recorder.current = mic
    mic.on('record-start', () => { if (active) setElapsed(0) })
    mic.on('record-progress', ms => { if (active) setElapsed(Math.floor(ms / 100) / 10) })
    mic.on('record-end', blob => {
      if (active) actions.current.onDone(blob)
    })
    async function begin() {
      try {
        await mic.startRecording({ echoCancellation: false, noiseSuppression: false, autoGainControl: false })
        if (!active) {
          mic.stopRecording()
          mic.stopMic()
        }
      } catch {
        if (active) actions.current.onError('Allow microphone access on localhost or HTTPS, or upload an audio file.')
      }
    }
    void begin()
    return () => {
      active = false
      recorder.current = null
      if (mic.isRecording()) mic.stopRecording()
      mic.stopMic()
      wave.destroy()
    }
  }, [recording])

  // Allow for codec frame boundaries when stopping at the minimum duration.
  const canStop = elapsed !== null && elapsed >= clipSeconds + 0.2
  function stop() {
    if (canStop) recorder.current?.stopRecording()
  }
  return { container, elapsed, canStop, stop }
}

type EditorProps = {
  clip: Clip
  busy: boolean
  empty: boolean
  onClear: () => void
  onSearch: (start: number) => void
  onChange: () => void
}

export function Editor({ clip, busy, empty, onClear, onSearch, onChange }: EditorProps) {
  const container = useRef<HTMLDivElement>(null)
  const [start, setStart] = useState(clip.start)
  const [error, setError] = useState(false)
  const region = useRef<ReturnType<Regions['addRegion']> | null>(null)
  const { wavesurfer, isPlaying } = useWavesurfer({
    container, height: 94, barWidth: 2, barGap: 2, barRadius: 2,
    waveColor: '#78796e', progressColor: '#262820', cursorColor: '#dd3e17', cursorWidth: 2,
    interact: false, normalize: true,
  })
  const limit = Math.max(0, clip.buffer.duration - clipSeconds)

  function move(next: number) {
    if (busy) return
    wavesurfer?.pause()
    const value = Math.min(limit, Math.max(0, next))
    region.current?.setOptions({ start: value, end: value + clipSeconds })
    setStart(value)
    onChange()
  }

  const moveRef = useRef(move)
  moveRef.current = move
  useEffect(() => {
    if (!wavesurfer) return
    let active = true
    const regions = wavesurfer.registerPlugin(Regions.create())
    const preview = new Blob([encodeWav(clip.buffer)], { type: 'audio/wav' })
    // WaveSurfer may normalize peaks in place. Keep the original samples intact for search.
    const peaks = clip.buffer.getChannelData(0).slice()
    wavesurfer.loadBlob(preview, [peaks], clip.buffer.duration).then(() => {
      if (!active) return
      const selection = regions.addRegion({
        start: clip.start, end: clip.start + clipSeconds, drag: limit > 0, resize: false,
        color: 'rgba(240, 79, 36, .24)',
      })
      region.current = selection
      // WaveSurfer clips the two edges independently. Rebuild the window from its clamped start.
      selection.on('update', () => moveRef.current(selection.start))
    }).catch(() => { if (active) setError(true) })
    return () => { active = false; region.current = null }
  }, [wavesurfer, clip, limit])

  function preview() {
    if (!wavesurfer) return
    if (isPlaying) wavesurfer.pause()
    else void wavesurfer.play(start, start + clipSeconds).catch(() => setError(true))
  }

  return <section className="panel">
    <div className="line">
      <span className="tag">5-second clip</span>
      <button className="plain" onClick={onClear}><X size={17}/>Clear</button>
    </div>
    <h2 className="clip-title" title={clip.name}>{clip.name}</h2>
    <p>{limit > 0 ? 'Drag the selection or click the waveform to choose five seconds.' : 'Preview your clip before searching.'}</p>
    <div className="wave" ref={container} style={{ pointerEvents: busy ? 'none' : 'auto' }}
      onClick={event => {
        if (event.nativeEvent.composedPath().some(node => node instanceof Element && node.getAttribute('part')?.includes('region'))) return
        const box = event.currentTarget.getBoundingClientRect()
        move((event.clientX - box.left) / box.width * clip.buffer.duration - clipSeconds / 2)
      }}/>
    {limit > 0 && <div className="line selection-range">
      <input aria-label="Selection start" className="scrubber" type="range" min="0"
        max={limit} step=".05" value={start} aria-valuetext={time(start)}
        onChange={e => move(Number(e.target.value))} disabled={busy}/>
      <span className="mono" aria-label="Full duration">{time(clip.buffer.duration)}</span>
    </div>}
    <div className="line tools">
      <button className="secondary" onClick={preview} disabled={busy || error}>
        {isPlaying ? <Pause size={17}/> : <Play size={17}/>} {isPlaying ? 'Pause' : 'Preview'}
      </button>
      <span className="mono">{time(start)} – {time(start + clipSeconds)}</span>
      <button className="primary" disabled={busy || empty} onClick={() => {wavesurfer?.pause(); onSearch(start)}}>
        {busy ? <LoaderCircle className="spin" size={19}/> : <Search size={19}/>}
        {busy ? 'Searching…' : 'Search library'}
      </button>
    </div>
    {error && <p role="alert">Preview is unavailable. You can still search this clip.</p>}
  </section>
}
