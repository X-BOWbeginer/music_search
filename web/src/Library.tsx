import { useEffect, useRef, useState } from 'react'
import { AudioLines, Check, ChevronLeft, ChevronRight, LibraryBig, LoaderCircle, Pause, Pencil, Play, Plus, RotateCcw, Search, Trash2, X } from 'lucide-react'
import { audioExtensions, audioFormats, getJson, type Track } from './audio'
import { Cover } from './Artwork'
import './library.css'

type Job = {
  id: string
  running: boolean
  total: number
  processed: number
  added: number
  duplicates: number
  errors: string[]
  error?: string
}
type Stats = { recordings: number; database_bytes: number; audio_bytes: number; vector_bytes: number; job: Job }
type Page = { recordings: Track[]; page: number; pages: number; total: number }
type Action = { kind: 'reset' } | { kind: 'edit' | 'delete'; track: Track }

const mib = 1024 * 1024
function size(bytes: number) {
  return bytes >= 1024 * mib ? (bytes / (1024 * mib)).toFixed(2) + ' GiB' : (bytes / mib).toFixed(1) + ' MiB'
}
function countLabel(count: number) {
  return count.toLocaleString() + (count === 1 ? ' recording' : ' recordings')
}
function duration(seconds: number) {
  return Math.floor(seconds / 60) + ':' + String(Math.floor(seconds % 60)).padStart(2, '0')
}
function failure(error: unknown) {
  return error instanceof Error ? error.message : 'Could not update the library.'
}
function write<T>(path: string, method: string, body?: FormData | object) {
  const headers: Record<string, string> = { 'X-Music-Search': 'library' }
  if (body && !(body instanceof FormData)) headers['Content-Type'] = 'application/json'
  return getJson<T>(path, { method, headers, body: body instanceof FormData ? body : JSON.stringify(body) })
}

function Confirm({ action, cancel, saved }: { action: Action; cancel: () => void; saved: (message: string) => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const edit = action.kind === 'edit'
  const reset = action.kind === 'reset'
  const label = edit ? 'Save changes' : reset ? 'Reset Library' : 'Delete recording'
  useEffect(() => { dialog.current?.showModal() }, [])
  async function submit(data: FormData) {
    setBusy(true)
    setError('')
    try {
      if (action.kind === 'reset') {
        await write('/api/library/reset', 'POST', { confirm: true })
        saved('Original library restored.')
      } else {
        const path = '/api/recordings/' + action.track.id
        if (edit) {
          await write(path, 'PATCH', Object.fromEntries(data))
          saved('Recording details updated.')
        } else {
          await write(path, 'DELETE')
          saved('Recording deleted.')
        }
      }
    } catch (err) {
      setBusy(false)
      setError(failure(err))
    }
  }
  return <dialog className="confirm" ref={dialog} onCancel={e => { e.preventDefault(); if (!busy) cancel() }}
    aria-labelledby="confirm-heading">
    <form onSubmit={e => { e.preventDefault(); void submit(new FormData(e.currentTarget)) }}>
      <h2 id="confirm-heading">{edit ? 'Edit recording' : label + '?'}</h2>
      {reset ? <p>Restore the original library and bring back deleted recordings. This permanently removes all added recordings and discards your edits. Your source files stay untouched.</p>
        : edit ? <>
          <label>Title<input name="title" defaultValue={action.track.title} required maxLength={160} autoFocus/></label>
          <label>Artist<input name="artist" defaultValue={action.track.artist} maxLength={160}/></label>
          <p>Changes apply only to this recording.</p>
        </> : <p>Remove <strong>{action.track.title}</strong> by {action.track.artist || 'Unknown artist'} from search and delete its library audio. Other recordings and source files stay untouched.</p>}
      {error && <p role="alert">{error}</p>}
      <div className="actions">
        <button className="secondary" disabled={busy} type="button" onClick={cancel}>Cancel</button>
        <button className="primary" disabled={busy} type="submit">
          {busy && <LoaderCircle className="spin" size={16}/>}{busy ? (reset ? 'Restoring…' : 'Saving…') : label}
        </button>
      </div>
    </form>
  </dialog>
}

type Props = { count: number; onChange: () => void; onChoose: (track: Track) => void; disabled: boolean }

export function Library({ count, onChange, onChoose, disabled }: Props) {
  const dialog = useRef<HTMLDialogElement>(null)
  const picker = useRef<HTMLInputElement>(null)
  const [visible, setVisible] = useState(false)
  const [stats, setStats] = useState<Stats>()
  const [query, setQuery] = useState('')
  const [sort, setSort] = useState('title')
  const [page, setPage] = useState(1)
  const [list, setList] = useState<Page>()
  const [playing, setPlaying] = useState('')
  const [action, setAction] = useState<Action>()
  const [job, setJob] = useState<Job>()
  const [uploading, setUploading] = useState(false)
  const [revision, setRevision] = useState(0)
  const [notice, setNotice] = useState('')
  const [errors, setErrors] = useState<string[]>([])
  const busy = uploading || !!job?.running

  function dismiss() { setErrors([]); setNotice('') }
  function refresh() {
    setRevision(v => v + 1)
    setPlaying('')
    onChange()
  }
  function close() {
    dialog.current?.close()
    setPlaying('')
    setVisible(false)
    setList(undefined)
  }
  function show() {
    document.querySelectorAll('audio').forEach(player => player.pause())
    setVisible(true)
    dialog.current?.showModal()
  }
  useEffect(() => {
    if (!visible) return
    const task = new AbortController()
    void getJson<Stats>('/api/library/stats', { signal: task.signal }).then(data => {
      setStats(data)
      if (data.job.running) setJob(data.job)
    }).catch(err => { if (!task.signal.aborted) setErrors([failure(err)]) })
    return () => task.abort()
  }, [visible, revision])
  useEffect(() => {
    if (!visible) return
    const task = new AbortController()
    const params = new URLSearchParams({ q: query, sort, page: String(page) })
    const timer = window.setTimeout(() => {
      void getJson<Page>('/api/recordings?' + params, { signal: task.signal }).then(data => {
        setList(data)
        setPage(data.page)
        setPlaying('')
        dialog.current?.querySelector('.catalog')?.scrollTo(0, 0)
      }).catch(err => { if (!task.signal.aborted) setErrors([failure(err)]) })
    }, query ? 130 : 0)
    return () => { window.clearTimeout(timer); task.abort() }
  }, [visible, query, sort, page, revision])

  useEffect(() => {
    if (!job?.running) return
    const timer = window.setTimeout(async () => {
      try {
        const update = await getJson<Job>('/api/jobs/' + job.id)
        setJob(update)
        if (!update.running) {
          setErrors(update.error ? [update.error] : update.errors)
          if (!update.error) {
            const skipped = update.duplicates === 1 ? '1 duplicate skipped' : update.duplicates + ' duplicates skipped'
            setNotice(update.added + ' added · ' + skipped)
          }
          if (update.added) {
            setQuery('')
            setPage(1)
          }
          refresh()
        }
      } catch (err) {
        setJob(undefined)
        setErrors([failure(err)])
        refresh()
      }
    }, 600)
    return () => window.clearTimeout(timer)
  }, [job])
  async function add(files: File[]) {
    if (!files.length || busy) return
    dismiss()
    if (files.length > 32 || files.reduce((sum, file) => sum + file.size, 0) > 80 * mib) {
      setErrors(['Choose up to 32 files and 80 MiB per batch.'])
      return
    }
    const data = new FormData()
    files.forEach(file => data.append('audio', file))
    setUploading(true)
    try {
      setJob(await write<Job>('/api/recordings', 'POST', data))
    } catch (err) { setErrors([failure(err)]) } finally { setUploading(false) }
  }

  return <>
    <button className="status library-open" onClick={show} disabled={disabled} aria-haspopup="dialog">
      {busy ? <LoaderCircle size={17} className="spin"/> : <LibraryBig size={18}/>}
      Library <span>{countLabel(count)}</span>
    </button>
    <dialog className="library" ref={dialog} aria-labelledby="library-heading"
      onCancel={e => { e.preventDefault(); close() }} onClick={e => { if (e.target === e.currentTarget) close() }}>
      {visible && <section>
        <div className="line library-heading">
          <div>
            <h2 id="library-heading">Music library</h2>
            <p>{countLabel(stats?.recordings ?? count)}
              {stats && <> · {size(stats.audio_bytes)} audio · {size(stats.database_bytes)} database · {size(stats.vector_bytes)} INT4 GPU vectors</>}</p>
          </div>
          <button className="primary" disabled={busy} onClick={() => picker.current?.click()}><Plus size={18}/>Add music</button>
          <input ref={picker} type="file" aria-label="Add recordings" accept={audioExtensions} multiple hidden
            onChange={e => { void add(Array.from(e.target.files ?? [])); e.target.value = '' }}/>
          <button className="round" aria-label="Close library" onClick={close}><X size={18}/></button>
        </div>
        <div className="line filters">
          <label><Search size={17}/><input type="search" placeholder="Filter by title or artist" aria-label="Filter by title or artist"
            value={query} onChange={e => { setQuery(e.target.value); setPage(1) }}/></label>
          <select aria-label="Sort recordings" value={sort} onChange={e => { setSort(e.target.value); setPage(1) }}>
            <option value="title">Title A–Z</option><option value="artist">Artist A–Z</option><option value="duration">Longest first</option>
          </select>
        </div>
        {busy && <div className="notice" role="status"><LoaderCircle className="spin" size={16}/>
          {uploading ? 'Uploading recordings…' : job?.processed === job?.total ? 'Updating search index…' :
            'Indexing ' + ((job?.processed ?? 0) + 1) + ' of ' + job?.total + '…'} You can close the library.</div>}
        {!busy && (notice || errors.length > 0) && <div className={'line notice' + (errors.length ? ' warning' : '')}>
          <div>{notice && <span role="status"><Check size={15}/>{notice}</span>}
            {errors.map((message, i) => <div role="alert" key={i}>{message}</div>)}</div>
          <button aria-label="Dismiss message" onClick={dismiss}><X size={16}/></button></div>}
        <div className="catalog">
          {!list ? <p className="blank">Loading recordings…</p> : !list.total ?
            <p className="blank">{query ? 'No titles or artists match your filter.' : 'Your library is empty. Add music or reset the library to get started.'}</p> :
            list.recordings.map((track, index) => <article key={track.id} className={playing === track.id ? 'active' : ''}>
              <div className="library-row">
                <button className="listen" aria-label={(playing === track.id ? 'Stop ' : 'Play ') + track.title} disabled={!track.playable}
                  onClick={() => setPlaying(playing === track.id ? '' : track.id)}>
                  <Cover index={index}/><span>{playing === track.id ? <Pause size={14} fill="currentColor"/> : <Play size={14} fill="currentColor"/>}</span>
                </button>
                <span className="label"><strong title={track.title}>{track.title}</strong>
                  <small>{track.artist || 'Unknown artist'}{!track.playable && ' · Audio unavailable'}</small></span>
                <span className="mono">{duration(track.duration)}</span>
                <button className="plain use-query" disabled={!track.playable} onClick={() => { close(); onChoose(track) }}><AudioLines size={16}/>Use as query</button>
                <button className="icon" aria-label={'Edit ' + track.title} title="Edit recording" disabled={busy}
                  onClick={() => setAction({ kind: 'edit', track })}><Pencil size={16}/></button>
                <button className="icon" aria-label={'Delete ' + track.title} title="Delete recording" disabled={busy}
                  onClick={() => setAction({ kind: 'delete', track })}><Trash2 size={16}/></button>
              </div>
              {playing === track.id && <audio src={track.audio_url} controls autoPlay onEnded={() => setPlaying('')}
                onError={() => { setPlaying(''); setErrors(['This recording could not be played.']) }}/>}
            </article>)}
        </div>
        <footer className="line">
          <button className="plain reset-library" disabled={busy} onClick={() => setAction({ kind: 'reset' })}>
            <RotateCcw size={15}/>Reset Library</button>
          <span className="formats">{audioFormats} · 5 sec–15 min · 32 files / 80 MiB</span>
          {list && <div className="pages"><button className="icon" aria-label="Previous page" disabled={list.page <= 1}
            onClick={() => setPage(list.page - 1)}><ChevronLeft size={16}/></button>
            <span>{list.page} / {list.pages}</span>
            <button className="icon" aria-label="Next page" disabled={list.page >= list.pages}
              onClick={() => setPage(list.page + 1)}><ChevronRight size={16}/></button></div>}
        </footer>
        {action && <Confirm action={action} cancel={() => setAction(undefined)} saved={message => {
          if (action.kind === 'reset') { setQuery(''); setPage(1); setSort('title') }
          setAction(undefined)
          setErrors([])
          setNotice(message)
          refresh()
        }}/>}
      </section>}
    </dialog>
  </>
}
