import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { formatSpan, gapLabel } from '../../src/xihevideo_causal_qa/app/static/model.js';

// Read-only verification against an existing local server and its ingested video.
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ? pathToFileURL(process.env.PLAYWRIGHT_MODULE).href : 'playwright');
const origin = process.env.FRONTEND_LIVE_URL || 'http://127.0.0.1:8765';
const artifacts = process.env.FRONTEND_ARTIFACTS || join(tmpdir(), 'xihe-application');
await mkdir(artifacts, { recursive: true });
const browser = await chromium.launch({ channel: 'msedge', headless: true });
const page = await browser.newPage({ viewport: { width: 1614, height: 725 } });
const errors = [];
page.on('pageerror', error => errors.push(error.message));
page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()); });
try {
  await page.goto(origin);
  await page.waitForFunction(() => document.querySelector('#player')?.readyState === 4);
  await page.locator('.evidence-time').first().waitFor();
  await page.waitForFunction(() => [...document.querySelectorAll('#evidence-list img')].every(image => image.complete && image.naturalWidth > 0));
  const videoId = await page.locator('.video-item[aria-current="true"]').getAttribute('data-id');
  const response = await page.request.get(`${origin}/api/videos/${videoId}/evidence`);
  assert.equal(response.ok(), true);
  const { items: evidence } = await response.json();
  const sorted = evidence.sort((a, b) => a.start_ms - b.start_ms);
  assert.deepEqual(await page.locator('.evidence-time').allTextContents(), sorted.map(item => formatSpan(item.start_ms, item.end_ms)));
  const history = await (await page.request.get(`${origin}/api/videos/${videoId}/queries`)).json();
  const gaps = history.items.flatMap(query => query.gaps?.length ? query.gaps : query.answer?.gaps || []);
  const renderedGaps = await page.locator('.gaps li').allTextContents();
  for (const gap of gaps) assert.ok(renderedGaps.includes(gapLabel(gap)));
  const framing = await page.evaluate(() => {
    const video = document.querySelector('#player');
    return { playerHeight: document.querySelector('#player-stage').getBoundingClientRect().height, evidenceTop: document.querySelector('#evidence-heading').getBoundingClientRect().top, width: video.videoWidth, height: video.videoHeight, fit: getComputedStyle(video).objectFit, scrollY, overflow: document.documentElement.scrollWidth > innerWidth, thumbnails: document.querySelectorAll('#evidence-list img').length };
  });
  assert.ok(framing.playerHeight <= 725 * 0.48 + 1);
  assert.ok(framing.evidenceTop < 725);
  assert.equal(framing.fit, 'contain');
  assert.equal(framing.scrollY, 0);
  assert.equal(framing.overflow, false);
  await page.screenshot({ path: join(artifacts, 'desktop-ui-fixed.png') });
  if (sorted.length > 1) {
    await page.locator('#evidence-list [data-seek]').nth(1).click();
    await page.waitForFunction(expected => {
      const video = document.querySelector('#player');
      return Math.abs(video.currentTime - expected) < 0.15 && video.readyState === 4 && !video.seeking;
    }, sorted[1].start_ms / 1000);
  }
  await page.setViewportSize({ width: 390, height: 844 });
  await page.evaluate(() => window.scrollTo(0, 0));
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
  await page.screenshot({ path: join(artifacts, 'mobile-ui-fixed.png') });
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ live: origin, evidenceLabels: sorted.map(item => formatSpan(item.start_ms, item.end_ms)), gaps: renderedGaps, framing, errors, artifacts }, null, 2));
} finally {
  await browser.close();
}
