import { expect, test } from '@playwright/test'
import { findPlayable, openRecording } from './recordings'

test('search with a library recording and listen at the returned time', async ({ page, request }) => {
  const library = await (await request.get('/api/health')).json()
  const track = await findPlayable(request)
  const row = await openRecording(page, track)
  await row.getByRole('button', { name: 'Use as query' }).click()
  await expect(page.getByRole('button', { name: 'Preview' })).toBeEnabled()
  const response = page.waitForResponse(r => r.url().endsWith('/api/search'))
  await page.getByRole('button', { name: 'Search library' }).click()
  const { results } = await (await response).json()
  expect(results).toHaveLength(Math.min(library.recordings, 10))
  expect(results[0].end).toBeGreaterThan(results[0].start)
  const first = page.getByRole('article').first()
  await expect(first).toContainText(results[0].title)
  await first.locator('.row').click()
  await expect(first.getByRole('button', { name: 'Replay match' })).toBeVisible()
  const partial = await request.get(results[0].audio_url, { headers: { Range: 'bytes=0-127' } })
  expect(partial.status()).toBe(206)
  expect((await partial.body()).length).toBe(128)
  await expect.poll(() => first.locator('audio').evaluate((a: HTMLAudioElement) => a.currentTime))
    .toBeGreaterThanOrEqual(Math.max(0, results[0].start - 0.1))
})

test('dragging past either end and back keeps the full five-second selection', async ({ page, request }) => {
  const track = await findPlayable(request, 10)
  const row = await openRecording(page, track)
  await row.getByRole('button', { name: 'Use as query' }).click()
  const slider = page.getByRole('slider', { name: 'Selection start' })
  const region = page.locator('.wave [part~="region"]')
  await expect(region).toBeVisible()
  const width = (await region.boundingBox())!.width
  const limit = Number(await slider.getAttribute('max'))

  for (const direction of [-1, 1]) {
    await slider.press(direction < 0 ? 'Home' : 'End')
    const edge = (await region.boundingBox())!
    const x = edge.x + edge.width / 2
    const y = edge.y + edge.height / 2
    await page.mouse.move(x, y)
    await page.mouse.down()
    await page.mouse.move(x + direction * width, y, { steps: 8 })
    expect((await region.boundingBox())!.width).toBeCloseTo(width, 1)
    expect(Math.abs(Number(await slider.inputValue()) - (direction < 0 ? 0 : limit))).toBeLessThan(0.051)

    await page.mouse.move(x - direction * width, y, { steps: 12 })
    await page.mouse.up()
    expect((await region.boundingBox())!.width).toBeCloseTo(width, 1)
    expect(Number(await slider.inputValue())).toBeGreaterThan(0)
    expect(Number(await slider.inputValue())).toBeLessThan(limit)
  }
})

test('cancel, record past five seconds and search a selected passage', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  await page.goto('/')
  const record = page.getByRole('button', { name: 'Record audio' })
  const stop = page.getByRole('button', { name: 'Stop recording' })
  await record.click()
  await expect(page.locator('.timer')).toHaveText(/^0:/)
  await expect(stop).toBeDisabled()
  await page.getByRole('button', { name: 'Cancel' }).click()
  await record.click()
  await expect(stop).toBeEnabled({ timeout: 15_000 })
  await expect.poll(async () => Number((await page.locator('.timer').innerText()).split(':')[1]))
    .toBeGreaterThanOrEqual(8)
  await stop.click()

  await expect(page.getByRole('heading', { name: 'Microphone recording' })).toBeVisible()
  const start = page.getByRole('slider', { name: 'Selection start' })
  expect(Number(await start.getAttribute('max'))).toBeGreaterThan(2)
  await expect(page.getByText('0:00.0 – 0:05.0')).toBeVisible()
  await start.fill('2')
  await expect(page.getByText('0:02.0 – 0:07.0')).toBeVisible()
  await page.getByRole('button', { name: 'Preview' }).click()
  await page.getByRole('button', { name: 'Pause', exact: true }).click()

  const response = page.waitForResponse(r => r.url().endsWith('/api/search'))
  await page.getByRole('button', { name: 'Search library' }).click()
  expect((await response).status()).toBe(200)
  await expect(page.locator('.row').first()).toBeVisible()

  await start.press('Home')
  await expect(page.getByText('0:00.0 – 0:05.0')).toBeVisible()
  await expect(page.locator('.row')).toHaveCount(0)
  await page.getByRole('button', { name: 'Clear' }).click()
  await expect(start).toHaveCount(0)
  await expect(record).toBeEnabled()
  expect(errors).toEqual([])
})

test('upload and search a library file', async ({ page, request }) => {
  const track = await findPlayable(request)
  const body = await (await request.get(track.audio_url)).body()
  await page.goto('/')
  await page.locator('input[type=file]').setInputFiles({ name: 'query.mp3', mimeType: 'audio/mpeg', buffer: body })
  await expect(page.getByText('query.mp3')).toBeVisible()
  await page.getByRole('button', { name: 'Search library' }).click()
  await expect(page.locator('.row').first()).toBeVisible()
})

test('reject malformed requests and unknown recordings', async ({ request }) => {
  const invalid = await request.post('/api/search', { data: 'short', headers: { 'Content-Type': 'audio/wav' } })
  expect(invalid.status()).toBe(400)
  const multipart = await request.post('/api/search', {
    multipart: { audio: { name: 'clip.wav', mimeType: 'audio/wav', buffer: Buffer.from('short') } },
  })
  expect(multipart.status()).toBe(415)
  expect((await request.get('/api/recordings/00_1')).status()).toBe(404)
  expect((await request.get('/api/recordings/not-a-real-id/audio')).status()).toBe(404)
})

test('refreshes a shared library and discards stale matches without editing the live library', async ({ page, request }) => {
  const track = await findPlayable(request)
  const status = await (await request.get('/api/health')).json()
  await page.route('**/api/health', route => route.fulfill({ json: status }))
  const row = await openRecording(page, track)
  await row.getByRole('button', { name: 'Use as query' }).click()
  await page.getByRole('button', { name: 'Search library' }).click()
  await expect(page.locator('.row').first()).toBeVisible()

  // A rename invalidates results even when the number of recordings stays the same.
  status.revision++
  await page.evaluate(() => window.dispatchEvent(new Event('focus')))
  await expect(page.locator('.row')).toHaveCount(0)

  status.revision++
  status.recordings = 0
  await page.evaluate(() => window.dispatchEvent(new Event('focus')))
  await expect(page.locator('.library-open')).toContainText('0 recordings')
  await expect(page.getByRole('button', { name: 'Search library' })).toBeDisabled()

  status.revision++
  status.recordings = 1
  await page.locator('.library-open').click()
  await expect(page.locator('.library-open')).toContainText('1 recording')
  await expect(page.locator('.library-heading p')).toContainText('1 recording')
  await page.getByRole('button', { name: 'Close library' }).click()
  await expect(page.getByRole('button', { name: 'Search library' })).toBeEnabled()
})

test('mobile layout fits a narrow screen', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 760 })
  await page.goto('/')
  await expect(page.getByRole('button', { name: 'Upload audio' })).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375)
})
