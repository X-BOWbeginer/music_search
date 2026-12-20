import { expect, test, type APIRequestContext, type Page } from '@playwright/test'
import type { Track } from '../src/audio'

export async function findPlayable(request: APIRequestContext, minSeconds = 5): Promise<Track> {
  let track: Track | undefined
  let pages = 1
  for (let page = 1; page <= pages; ++page) {
    const response = await request.get('/api/recordings?page=' + page)
    expect(response.ok()).toBeTruthy()
    const data = await response.json()
    track = data.recordings.find((item: Track) => item.playable && item.duration >= minSeconds)
    if (track) break
    pages = data.pages
  }
  test.skip(!track, 'No playable recording long enough for this test')
  return track!
}

export async function openRecording(page: Page, track: Track) {
  await page.goto('/')
  await page.getByRole('button', { name: /^Library/ }).click()
  const loaded = page.waitForResponse(response => {
    const url = new URL(response.url())
    return url.pathname === '/api/recordings' && url.searchParams.get('q') === track.title
  })
  await page.getByRole('searchbox').fill(track.title)
  await loaded
  return page.locator('.library-row').filter({ has: page.getByText(track.title, { exact: true }) })
    .filter({ has: page.locator('button.listen:enabled') }).first()
}
