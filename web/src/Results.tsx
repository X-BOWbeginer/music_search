import { useRef, useState } from 'react'
import { Pause, Play, RotateCcw } from 'lucide-react'
import { type Match, type Results as SearchResults, time } from './audio'
import { Cover } from './Artwork'

function Player({ hit }: { hit: Match }) {
  const audio = useRef<HTMLAudioElement>(null)
  const [playing, setPlaying] = useState(false)
  const [error, setError] = useState(false)
  const [position, setPosition] = useState(hit.start)
  const [duration, setDuration] = useState(hit.duration)
  const clipOnly = useRef(true)

  function play(from: number, excerpt: boolean) {
    const player = audio.current!
    clipOnly.current = excerpt
    player.currentTime = from
    void player.play().catch(e => { if (e.name !== 'AbortError') setError(true) })
  }
  function toggle() {
    if (playing) audio.current?.pause()
    else play(position >= hit.end && clipOnly.current ? hit.start : position, clipOnly.current)
  }
  return <div className="player">
    <audio ref={audio} src={hit.audio_url} autoPlay preload="metadata"
      onLoadedMetadata={e => {
        if (Number.isFinite(e.currentTarget.duration)) setDuration(e.currentTarget.duration)
        e.currentTarget.currentTime = hit.start
      }}
      onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onError={() => setError(true)}
      onTimeUpdate={e => {
        const player = e.currentTarget
        if (clipOnly.current && player.currentTime >= hit.end) player.pause()
        setPosition(player.currentTime)
      }}/>
    {error ? <p role="alert">This recording could not be played in your browser.</p> : <>
      <div className="line playback">
        <button className="round" aria-label={playing ? 'Pause' : 'Play'} onClick={toggle}>
          {playing ? <Pause size={16} fill="currentColor"/> : <Play size={16} fill="currentColor"/>}
        </button>
        <span className="mono">{time(position)}</span>
        <div className="timeline">
          <span style={{left: hit.start / duration * 100 + '%', width: (hit.end - hit.start) / duration * 100 + '%'}}/>
          <input type="range" aria-label="Playback position" min={0} max={duration} step={0.05} value={position}
            onChange={e => {
              const at = Number(e.target.value)
              clipOnly.current = false
              audio.current!.currentTime = at
              setPosition(at)
            }}/>
        </div>
        <span className="mono">{time(duration)}</span>
      </div>
      <div className="player-actions">
        <button className="plain" onClick={() => play(hit.start, true)}><RotateCcw size={14}/>Replay match</button>
        <button className="plain" onClick={() => play(0, false)}><Play size={14}/>Play full song</button>
      </div>
    </>}
  </div>
}

export function Results({ data }: { data: SearchResults }) {
  const [selected, setSelected] = useState('')
  return <section className="lower">
    <div className="line"><h2>Top matches</h2><span className="mono">{data.results.length} results · {data.elapsed_ms} ms</span></div>
    <p>{data.results.some(hit => hit.playable)
      ? 'Higher scores indicate closer matches. Select a recording to hear the suggested passage.'
      : 'Matches and times are available. Connect the original audio folder to enable playback.'}</p>
    <div className="matches">
      {data.results.map((item, index) => <article className={item.id === selected ? 'chosen' : ''} key={item.id}>
        <button className="row" disabled={!item.playable} aria-expanded={selected === item.id}
          onClick={() => setSelected(selected === item.id ? '' : item.id)}>
          <span className="rank">{String(index + 1).padStart(2, '0')}</span>
          <Cover index={index}/>
          <span className="label"><strong>{item.title}</strong><small>{item.artist || 'Unknown artist'}</small></span>
          <span className="interval mono">{time(item.start)} – {time(item.end)}</span>
          <span className="score">Score {item.score.toFixed(3)}</span>
          {item.playable ? <span className="round">{selected === item.id ? '−' : <Play fill="currentColor" size={15}/>}</span> : <small>Unavailable</small>}
        </button>
        {selected === item.id && <Player hit={item}/>}
      </article>)}
    </div>
  </section>
}
