import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { AudioLines, CircleHelp, LoaderCircle, Mic, Square, Upload, X } from 'lucide-react'
import { audioExtensions, decode, getJson, sliceWav, time, type Clip, type Results as ResultData, type Track } from './audio'
import { Sleeve } from './Artwork'
import { Editor, useRecorder } from './Query'
import { Results } from './Results'
import { Library } from './Library'
import '@fontsource-variable/dm-sans'
import '@fontsource-variable/space-grotesk'
import './style.css'

type LibraryStatus = { recordings: number; revision: number }

function App() {
  const [library, setLibrary] = useState<LibraryStatus | null>(null)
  const count = library?.recordings ?? null
  const health = useRef<AbortController>()
  const revision = useRef<number>()
  const [recording, setRecording] = useState(false)
  const [clip, setClip] = useState<Clip | null>(null)
  const [loading, setLoading] = useState(false)
  const [searching, setSearching] = useState(false)
  const [error, setError] = useState('')
  const [results, setResults] = useState<ResultData | null>(null)
  const [dragging, setDragging] = useState(false)
  const file = useRef<HTMLInputElement>(null)
  const help = useRef<HTMLDialogElement>(null)
  const job = useRef<AbortController>()

  async function refresh() {
    health.current?.abort()
    const task = health.current = new AbortController()
    try {
      const status = await getJson<LibraryStatus>('/api/health', { signal: task.signal })
      if (task.signal.aborted) return
      if (revision.current !== status.revision) setResults(null)
      revision.current = status.revision
      setLibrary(old => old?.revision === status.revision && old.recordings === status.recordings ? old : status)
    } catch {
      if (!task.signal.aborted) setLibrary({ recordings: -1, revision: -1 })
    }
  }
  useEffect(() => {
    void refresh()
    window.addEventListener('focus', refresh)
    const timer = window.setInterval(() => {
      if (!document.hidden) void refresh()
    }, 5000)
    return () => {
      window.removeEventListener('focus', refresh)
      window.clearInterval(timer)
      health.current?.abort()
      job.current?.abort()
    }
  }, [])

  function reset() {
    job.current?.abort()
    setRecording(false)
    setLoading(false)
    setSearching(false)
    setClip(null)
    setResults(null)
    setError('')
    setDragging(false)
  }
  async function open(source: Blob | Track, name: string) {
    reset()
    const task = job.current = new AbortController()
    setLoading(true)
    try {
      let blob: Blob
      if (source instanceof Blob) blob = source
      else {
        const response = await fetch(source.audio_url, { signal: task.signal })
        if (!response.ok) throw new Error('This recording is unavailable.')
        blob = await response.blob()
      }
      const selection = await decode(blob, name)
      if (!task.signal.aborted) setClip(selection)
    } catch (e) {
      if (!task.signal.aborted) setError(e instanceof Error ? e.message : 'Cannot open this file.')
    } finally {
      if (!task.signal.aborted) setLoading(false)
    }
  }
  async function search(start: number) {
    if (!clip || searching || count === 0) return
    setError('')
    setSearching(true)
    setResults(null)
    const task = job.current = new AbortController()
    try {
      const searchedRevision = revision.current
      const response = await getJson<ResultData>('/api/search', {
        method: 'POST', body: sliceWav(clip, start), signal: task.signal,
      })
      if (task.signal.aborted || searchedRevision !== revision.current) return
      if (!response.results.length) void refresh()
      setResults(response)
    } catch (e) {
      if (!task.signal.aborted) setError(e instanceof Error ? e.message : 'Search failed. Please try again.')
    } finally {
      if (!task.signal.aborted) setSearching(false)
    }
  }
  const mic = useRecorder(recording, blob => void open(blob, 'Microphone recording'), message => {
    reset()
    setError(message)
  })
  return <>
    <header>
      <div className="wrap line">
        <button className="brand" onClick={reset}><img src="/waveform.svg" alt=""/>Music Search</button>
        <div className="nav">
          {library === null ? <span className="status">Connecting…</span>
            : library.recordings < 0 ? <button className="plain" onClick={refresh}>Offline · Retry</button>
            : <Library count={library.recordings} revision={library.revision} disabled={recording || loading || searching}
                onChoose={track => void open(track, track.title)}
                onRefresh={refresh}/>}
          <button className="plain" aria-label="How it works" onClick={() => help.current?.showModal()}>
            <CircleHelp size={18}/><span>How it works</span>
          </button>
        </div>
      </div>
    </header>
    <main className="wrap">
      <section className={'hero' + (dragging ? ' dragging' : '')}
        onDragOver={e => { e.preventDefault(); if (!recording) setDragging(true) }}
        onDragLeave={e => { if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false) }}
        onDrop={e => {
          e.preventDefault()
          setDragging(false)
          if (recording) return
          const audio = e.dataTransfer.files[0]
          if (audio) void open(audio, audio.name)
        }}>
        <div className="intro">
          <div className="tag"><AudioLines size={20}/> Cross-version retrieval</div>
          <h1>Find a song in<br/><em>five seconds.</em></h1>
          <p>Record or upload audio, then choose any five seconds to find matching performances.</p>
          <div className="actions">
            {recording ? <>
              <button className="primary" onClick={mic.stop} disabled={!mic.canStop}>
                <Square size={16} fill="currentColor"/>Stop recording
              </button>
              <button className="secondary" onClick={reset}><X size={19}/>Cancel</button>
            </> : <>
              <button className={clip ? 'secondary' : 'primary'} onClick={() => { reset(); setRecording(true) }}>
                <Mic size={20}/>Record audio
              </button>
              <button className="secondary" onClick={() => file.current?.click()}><Upload size={19}/>Upload audio</button>
            </>}
          </div>
          <input ref={file} type="file" accept={`audio/*,${audioExtensions}`} hidden onChange={e => {
            const audio = e.target.files?.[0]
            if (audio) void open(audio, audio.name)
            e.target.value = ''
          }}/>
          <small className="formats">{recording ? 'Only the five seconds you select will be sent for search.'
            : 'Drop a file here to open it in your browser'}</small>
        </div>
        {recording ? <section className="panel recording">
          <div className="tag"><span className="dot red"/> Microphone</div>
          <h2 className="timer">{mic.elapsed === null ? 'Waiting for microphone access…' : time(mic.elapsed)}</h2>
          <p role="status">{mic.canStop ? 'Keep recording or stop to choose a five-second clip.'
            : 'Record at least five seconds before stopping.'}</p>
          <div className="mic-wave" ref={mic.container}/>
        </section> : loading ? <div className="panel loading" role="status">
          <LoaderCircle size={32} className="spin"/>
          <h2>Preparing the waveform…</h2><button className="plain" onClick={reset}>Cancel</button>
        </div> : clip ? <Editor clip={clip} busy={searching} empty={count === 0} onClear={reset} onSearch={search}
          onChange={() => { setResults(null); setError('') }}/> : <Sleeve/>}
        {dragging && <div className="drop"><Upload size={30}/> Drop to choose a clip</div>}
      </section>
      {error && <div className="error line" role="alert">{error}
        <button aria-label="Dismiss" onClick={() => setError('')}><X size={18}/></button></div>}
      {count === 0 && <section className="lower"><h2>Your library is empty</h2>
        <p>Open Library to add music or restore the original recordings.</p></section>}
      {results && results.results.length > 0 && <Results data={results}/>}
    </main>
    <dialog ref={help} aria-labelledby="help-title" onClick={e => { if (e.target === e.currentTarget) help.current?.close() }}>
      <section>
        <div className="line"><h2 id="help-title">How it works</h2>
          <button aria-label="Close" className="round" onClick={() => help.current?.close()}><X size={18}/></button></div>
        <h3>1. Pick a sound</h3><p>Record at least five seconds, upload an audio file, or open Library and select Use as query on a recording.</p>
        <h3>2. Choose the phrase</h3><p>Drag the highlighted window to the phrase you want and preview it. Only the selected five seconds go to the search server.</p>
        <h3>3. Listen to the matches</h3><p>The system compares your clip with each recording in the library. Higher scores indicate greater similarity. Listen at the suggested time or play the whole track.</p>
        <h3>Manage your music</h3><p>Open Library to browse, listen, edit or delete recordings. Add music saves full recordings for future searches. Upload audio on the search page only sends your selected clip.</p>
      </section>
    </dialog>
  </>
}

createRoot(document.getElementById('root')!).render(<App/>)
