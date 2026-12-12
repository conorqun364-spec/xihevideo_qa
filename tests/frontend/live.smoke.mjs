import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { formatElapsed, formatSpan, gapLabel, isCancelled, isPending, queryFailureMessage, queryPresentation, statusLabel } from '../../src/xihevideo_causal_qa/app/static/model.js';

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
  const videos = await (await page.request.get(`${origin}/api/videos`)).json();
  const selectedId = process.env.FRONTEND_VIDEO_ID || videos.items.find(video => video.status === 'ready')?.id;
  assert.ok(selectedId, 'A ready video is required for the live browser verification');
  await page.locator(`.video-item[data-id="${selectedId}"]`).click();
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
  const presentations = history.items.map(query => ({ query, ...queryPresentation(query) }));
  const renderedGaps = [];
  for (const { query, answer, status, retry, failureCode } of presentations) {
    const row = page.locator(`[data-query="${query.id}"]`);
    await row.waitFor({ state: 'attached' });
    assert.equal(await row.locator('.status-badge').textContent(), statusLabel(status));
    assert.equal(await row.locator('.query-retry').count(), retry ? 1 : 0);
    const showGaps = !['service_failed', 'index_not_ready'].includes(status) && !isCancelled(status) && !isPending(status);
    const expectedGaps = showGaps ? [...new Set(answer.gaps.map(gapLabel))] : [];
    assert.deepEqual(await row.locator('.gaps li').allTextContents(), expectedGaps);
    renderedGaps.push(...expectedGaps);
    if (['answered', 'answered_with_limitations'].includes(status)) {
      assert.equal(await row.locator('.status-badge.good').count(), 1);
      assert.equal(await row.locator('.error-text, .gaps.evidence-gaps').count(), 0);
      if (answer.gaps.length) assert.equal(await row.locator('.gaps.limitations strong').textContent(), '适用范围与精度');
      if (answer.text) assert.equal(await row.locator('.query-answer').textContent(), answer.text);
    } else if (status === 'service_failed') {
      assert.equal(await row.locator('.status-badge.bad').count(), 1);
      assert.equal(await row.locator('.error-text').textContent(), queryFailureMessage(failureCode));
      assert.equal(await row.locator('.query-answer').count(), 0);
    }
    if (!isPending(query.status) && formatElapsed(query.diagnostics?.elapsed_ms)) {
      assert.equal(await row.locator('.query-elapsed').textContent(), `耗时 ${formatElapsed(query.diagnostics.elapsed_ms)}`);
    }
  }
  await page.locator('#player').evaluate(async video => {
    video.muted = true;
    await video.play();
  });
  await page.waitForFunction(() => {
    const video = document.querySelector('#player');
    return video.currentTime >= 0.2 && video.readyState === 4 && !video.seeking && !video.error;
  });
  await page.locator('#player').evaluate(video => video.pause());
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
  const seekIndex = sorted.findIndex(item => item.start_ms > 0);
  if (seekIndex !== -1) {
    await page.locator('#evidence-list [data-seek]').nth(seekIndex).click();
    await page.waitForFunction(expected => {
      const video = document.querySelector('#player');
      return Math.abs(video.currentTime - expected) < 0.15 && video.readyState === 4 && !video.seeking;
    }, sorted[seekIndex].start_ms / 1000);
  }
  await page.setViewportSize({ width: 390, height: 844 });
  await page.evaluate(() => window.scrollTo(0, 0));
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
  await page.screenshot({ path: join(artifacts, 'mobile-ui-fixed.png') });
  await page.locator('.mobile-nav [data-view="questions"]').click();
  await page.locator('#questions').waitFor({ state: 'visible' });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
  await page.screenshot({ path: join(artifacts, 'mobile-questions-ui-fixed.png') });
  for (const status of new Set(presentations.map(presentation => presentation.status))) {
    const latest = presentations.filter(presentation => presentation.status === status).at(-1);
    await page.locator(`[data-query="${latest.query.id}"]`).screenshot({ path: join(artifacts, `mobile-answer-${status}.png`) });
  }
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ live: origin, evidenceLabels: sorted.map(item => formatSpan(item.start_ms, item.end_ms)),
    answers: presentations.map(({ query, status, failureCode }) => ({ id: query.id, status, failureCode: failureCode || null, elapsed_ms: query.diagnostics?.elapsed_ms })),
    gaps: renderedGaps, framing, errors, artifacts }, null, 2));
} finally {
  await browser.close();
}
