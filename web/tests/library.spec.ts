import { expect, test } from '@playwright/test'
import { findPlayable, openRecording } from './recordings'

test('browse the working library and cancel a reset without changing it', async ({ page, request }) => {
  const stats = await (await request.get('/api/library/stats')).json()
  const first = await (await request.get('/api/recordings')).json()
  expect(first.total).toBe(stats.recordings)
  for (const item of first.recordings) {
    expect(item).not.toHaveProperty('start')
    expect(item.audio_url).toBe('/api/recordings/' + item.id + '/audio')
  }
  await page.goto('/')
  await page.getByRole('button', { name: /^Library/ }).click()
  const dialog = page.getByRole('dialog', { name: 'Music library' })
  await expect(dialog).toBeVisible()
  await expect(dialog.getByRole('article')).toHaveCount(first.recordings.length)
  if (first.pages > 1) {
    await dialog.getByRole('button', { name: 'Next page' }).click()
    await expect(dialog.locator('.pages span')).toHaveText('2 / ' + first.pages)
  }
  const filter = dialog.getByRole('searchbox')
  await filter.fill('not-a-recording-3975f2d5')
  await expect(dialog.getByText('No titles or artists match your filter.')).toBeVisible()
  await filter.clear()
  if (!stats.job.running) {
    await dialog.getByRole('button', { name: 'Reset Library' }).click()
    const confirm = page.getByRole('dialog', { name: 'Reset Library?' })
    await expect(confirm).toContainText('permanently removes')
    await confirm.getByRole('button', { name: 'Cancel' }).click()
    await expect(confirm).toHaveCount(0)
  }
  await dialog.getByRole('button', { name: 'Close library' }).click()
  await expect(dialog).toBeHidden()
  expect((await (await request.get('/api/health')).json()).recordings).toBe(stats.recordings)
})

test('play a library recording and open the five-second editor', async ({ page, request }) => {
  const track = await findPlayable(request)
  const row = await openRecording(page, track)
  await row.locator('.listen').click()
  await expect.poll(() => page.locator('.library audio').evaluate((el: HTMLAudioElement) => el.currentTime))
    .toBeGreaterThan(0)
  await row.getByRole('button', { name: 'Use as query' }).click()
  await expect(page.locator('.clip-title')).toHaveText(track.title)
  await expect(page.getByRole('slider', { name: 'Selection start' })).toBeVisible()
})
