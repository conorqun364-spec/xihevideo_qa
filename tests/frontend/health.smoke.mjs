import assert from 'node:assert/strict';
import { mkdtemp } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { previewServer } from './preview-server.mjs';

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ? pathToFileURL(process.env.PLAYWRIGHT_MODULE).href : 'playwright');
const server = previewServer();
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const origin = `http://127.0.0.1:${server.address().port}`;
const browser = await chromium.launch({ channel: 'msedge', headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const errors = [];
page.on('pageerror', error => errors.push(error.message));
let checks = 0;
let reads = 0;
let failCheck = false;
let authenticated = true;
let release;
const pending = new Promise(resolve => { release = resolve; });
let releaseUnauthorizedStatus;
const unauthorizedStatus = new Promise(resolve => { releaseUnauthorizedStatus = resolve; });
const cached = { status: 'unchecked', live: false, checking: false, authentication_required: false,
  providers: [{ service: 'vlm', status: 'configured' }], storage: { status: 'unchecked' } };
const measured = { ...cached, live: true, storage: { status: 'available' },
  providers: [{ service: 'vlm', status: 'unchecked', catalog_status: 'available', inference_status: 'unchecked' }] };
let health = cached;
await page.route('**/api/**', async route => {
  const path = new URL(route.request().url()).pathname;
  const json = (value, status = 200) => route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(value) });
  if (!authenticated) {
    if (path === '/api/status') {
      await unauthorizedStatus;
      return json({ status: 'ok', authentication_required: true });
    }
    return json({ detail: 'Authentication is required.' }, 401);
  }
  if (path === '/api/status/check') {
    checks += 1;
    if (checks === 1) await pending;
    if (failCheck) return json({ detail: 'private-secret https://private.example' }, 503);
    health = measured;
    return json(health);
  }
  if (path === '/api/status') { reads += 1; return json(health); }
  if (path === '/api/videos' || path === '/api/jobs') return json({ items: [] });
  return json({ detail: 'Unexpected test request' }, 404);
});

try {
  await page.goto(origin);
  await page.waitForRequest(request => new URL(request.url()).pathname === '/api/status/check', { timeout: 4000 })
    .catch(error => { if (checks === 0) throw error; });
  assert.equal(checks, 1, 'Startup must request a real health check');
  await page.locator('#provider-open').click();
  assert.equal(await page.locator('#provider-dialog').evaluate(element => element.open), true);
  assert.match(await page.locator('#system-status').textContent(), /检测中/);
  await page.locator('#provider-close').click();
  const before = reads;
  await page.locator('#refresh').click();
  await page.waitForFunction(() => !document.querySelector('#refresh').disabled);
  assert.ok(reads > before, 'Workspace refresh must proceed while a health request is pending');
  assert.equal(checks, 1, 'Concurrent triggers must share the health request');
  release();
  await page.waitForFunction(() => document.querySelector('#provider-list').textContent.includes('模型目录：可用'));
  await page.locator('#provider-open').click();
  await page.waitForFunction(() => !document.querySelector('#system-status').textContent.includes('检测中'));
  assert.equal(checks, 2, 'Opening the panel must revalidate through the server TTL');
  assert.match(await page.locator('#provider-list').textContent(), /推理调用：未检测/);
  assert.equal(await page.locator('#provider-list .status-badge.good').count(), 0);
  assert.match(await page.locator('#system-status').textContent(), /不代表事件定位或回答准确性/);

  const artifacts = await mkdtemp(join(tmpdir(), 'xihe-health-'));
  for (const [width, height] of [[1440, 900], [390, 844]]) {
    await page.setViewportSize({ width, height });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
    assert.equal(await page.locator('#provider-dialog').evaluate(element => element.scrollWidth > element.clientWidth), false);
    await page.screenshot({ path: join(artifacts, `health-${width}.png`) });
  }
  await page.locator('#provider-close').click();
  failCheck = true;
  await page.locator('#provider-open').click();
  await page.waitForFunction(() => document.querySelector('#system-status').textContent.includes('检测失败'));
  assert.doesNotMatch(await page.locator('#provider-dialog').textContent(), /private-secret|private.example/);
  authenticated = false;
  await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
  await page.waitForFunction(() => document.querySelector('#login-dialog').open);
  assert.doesNotMatch(await page.locator('#provider-list').textContent(), /vlm|模型目录/);
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ checks, screenshots: artifacts, result: 'passed' }));
} finally {
  release();
  releaseUnauthorizedStatus();
  await browser.close();
  await new Promise(resolve => server.close(resolve));
}
