import encodeWav from 'audiobuffer-to-wav'

export const audioExtensions = '.mp3,.wav,.flac,.ogg,.oga,.opus,.m4a,.aac,.webm,.aif,.aiff'
export const audioFormats = 'MP3, WAV, FLAC, Ogg, Opus, M4A, AAC, WebM, AIFF'

export const clipSeconds = 5

export type Track = {
  id: string
  artist: string
  title: string
  playable: boolean
  audio_url: string
  start: number
  duration: number
}

export type Match = Track & { end: number; score: number }
export type Results = { results: Match[]; elapsed_ms: number }
export type Clip = { buffer: AudioBuffer; name: string; start: number }

export function time(seconds: number) {
  const tenth = Math.round(seconds * 10)
  return Math.floor(tenth / 600) + ':' + ((tenth % 600) / 10).toFixed(1).padStart(4, '0')
}

export async function decode(source: Blob, name: string, start = 0): Promise<Clip> {
  if (source.size > 80 * 1024 * 1024) throw new Error('Choose an audio file smaller than 80 MB.')
  const context = new AudioContext()
  try {
    const data = await context.decodeAudioData(await source.arrayBuffer()).catch(() => {
      throw new Error('This browser cannot open the audio locally. Try a WAV or MP3 file, or import the recording through Add music.')
    })
    // Web Audio can round an exact five-second recording down by one sample.
    const minimum = data.sampleRate * clipSeconds
    if (data.length < minimum - 1) throw new Error('The recording needs at least five seconds of audio.')
    let buffer = data
    if (data.numberOfChannels > 1 || data.length < minimum) {
      buffer = context.createBuffer(1, Math.max(minimum, data.length), data.sampleRate)
      const mono = buffer.getChannelData(0)
      for (let channel = 0; channel < data.numberOfChannels; channel++) {
        const values = data.getChannelData(channel)
        for (let i = 0; i < data.length; i++) mono[i] += values[i] / data.numberOfChannels
      }
    }
    return { buffer, name, start: Math.min(start, buffer.duration - clipSeconds) }
  } finally {
    await context.close()
  }
}

export function sliceWav(clip: Clip, start: number) {
  const { sampleRate, length } = clip.buffer
  const offset = Math.max(0, Math.min(length - clipSeconds * sampleRate, Math.round(start * sampleRate)))
  const five = new AudioBuffer({ length: sampleRate * clipSeconds, numberOfChannels: 1, sampleRate })
  five.getChannelData(0).set(clip.buffer.getChannelData(0).subarray(offset, offset + five.length))
  return new Blob([encodeWav(five)], { type: 'audio/wav' })
}

export async function getJson<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, options)
  const body = await response.json().catch(() => null)
  if (!response.ok || !body) throw new Error(body?.error || 'Could not reach the music library.')
  return body as T
}
