import assert from 'node:assert/strict';
import { mkdtemp, mkdir, readFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { previewServer } from './preview-server.mjs';

// Optional Playwright installation lives outside the repository; no app dependency is added.
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ? pathToFileURL(process.env.PLAYWRIGHT_MODULE).href : 'playwright');
const server = previewServer();
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const origin = `http://127.0.0.1:${server.address().port}`;
const artifacts = process.env.FRONTEND_ARTIFACTS || await mkdtemp(join(tmpdir(), 'xihe-browser-'));
await mkdir(artifacts, { recursive: true });
const browser = await chromium.launch({ channel: 'msedge', headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
const errors = [];
page.on('pageerror', error => errors.push(error.message));
let authenticated = false;
let videos = [];
let jobs = [];
let queries = [];
let calls = [];
let queryPolls = 0;
let breakEvidence = false;
const hostile = '<img src=x onerror="window.injected=true">现场视频';
const sample = { id: 'v1', name: hostile, status: 'uploaded', duration_ms: 12000, metadata: { width: 640, height: 360 } };
const evidence = [{ id: 'e1', start_ms: 2000, end_ms: 2100, description: '物体开始移动', modality: 'visual', thumbnail_url: '/api/artifacts/e1' }];
const media = process.env.FRONTEND_VIDEO_FILE ? await readFile(process.env.FRONTEND_VIDEO_FILE) : null;
const thumbnail = process.env.FRONTEND_THUMBNAIL_FILE ? await readFile(process.env.FRONTEND_THUMBNAIL_FILE) : null;

await page.route('**/api/**', async route => {
  const request = route.request();
  const path = new URL(request.url()).pathname;
  const method = request.method();
  calls.push({ path, method, body: request.postData(), headers: request.headers() });
  const json = (value, status = 200, headers = {}) => route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(value), headers });
  if (path === '/api/status' || path === '/api/status/check') return json({ status: 'degraded', version: 'test', authentication_required: !authenticated, providers: [{ service: 'vlm', status: 'available' }, { service: 'asr', status: 'not_configured', detail: '未配置' }], active_jobs: jobs.filter(j => j.status === 'running').length, storage: { status: 'healthy' } });
  if (path === '/api/session') {
    if (method === 'DELETE') { authenticated = false; return route.fulfill({ status: 204 }); }
    if (request.postDataJSON().token !== 'test-token') return json({ detail: '访问令牌无效' }, 401);
    authenticated = true;
    return json({ authenticated: true }, 200, { 'set-cookie': 'session=valid; HttpOnly; SameSite=Strict; Path=/' });
  }
  if (!authenticated) return json({ detail: '需要登录', code: 'unauthorized' }, 401);
  if (path === '/api/videos' && method === 'GET') return json({ items: videos });
  if (path === '/api/videos' && method === 'POST') { videos = [sample]; return json({ items: videos }, 201); }
  if (path === '/api/jobs') return json({ items: jobs });
  if (path === '/api/videos/v1') return json(sample);
  if (path === '/api/videos/v1/evidence') return json(breakEvidence ? { detail: '证据读取失败' } : { items: evidence }, breakEvidence ? 503 : 200);
  if (path === '/api/videos/v2') return json(videos.find(video => video.id === 'v2'));
  if (path === '/api/videos/v2/evidence' || path === '/api/videos/v2/queries') return json({ items: [] });
  if (path === '/api/videos/v1/analyze') { jobs = [{ id: 'j1', video_id: 'v1', kind: 'analysis', status: 'running', stage: 'starting', progress: 0.4 }]; return json(jobs[0], 202); }
  if (path === '/api/jobs/j1/cancel') { jobs[0].status = 'cancelled'; return json(jobs[0]); }
  if (path === '/api/videos/v1/queries' && method === 'GET') return json({ items: queries });
  if (path === '/api/videos/v1/queries' && method === 'POST') { const query = { id: 'q1', video_id: 'v1', question: request.postDataJSON().question, status: 'queued', answer: null }; queries = [query]; return json(query, 202); }
  if (path === '/api/queries/q1') {
    queryPolls += 1;
    queries[0] = { ...queries[0], status: 'completed', answer: { answer_text: '可见物体移动，原因尚不明确。', status: 'answered_with_limitations', citations: [{ evidence_id: 'e1', start_ms: 2000, end_ms: 2100, claim: '观察到移动' }], gaps: ['缺少施力前的画面', 'coarse_boundary'] } };
    return json(queries[0]);
  }
  if (path === '/api/videos/v1/media' && media) {
    const range = /bytes=(\d+)-(\d*)/.exec(request.headers().range || '');
    if (range) {
      const start = Number(range[1]);
      const end = range[2] ? Math.min(Number(range[2]), media.length - 1) : media.length - 1;
      return route.fulfill({ status: 206, contentType: 'video/mp4', body: media.subarray(start, end + 1), headers: { 'accept-ranges': 'bytes', 'content-range': `bytes ${start}-${end}/${media.length}`, 'content-length': String(end - start + 1) } });
    }
    return route.fulfill({ status: 200, contentType: 'video/mp4', body: media, headers: { 'accept-ranges': 'bytes' } });
  }
  if (path === '/api/artifacts/e1' && thumbnail) return route.fulfill({ status: 200, contentType: 'image/jpeg', body: thumbnail });
  return route.fulfill({ status: 404 });
});

try {
  await page.goto(origin);
  await page.getByRole('dialog', { name: '登录工作区' }).waitFor();
  await page.getByLabel('访问令牌', { exact: true }).fill('bad');
  await page.getByRole('button', { name: '登录', exact: true }).click();
  await page.getByText('访问令牌无效', { exact: true }).waitFor();
  await page.getByLabel('访问令牌', { exact: true }).fill('test-token');
  await page.getByRole('button', { name: '登录', exact: true }).click();
  await page.getByText('视频库为空', { exact: true }).waitFor();
  assert.equal(await page.locator('#player').getAttribute('src'), null);
  assert.equal(await page.locator('#question').isDisabled(), true);
  await page.screenshot({ path: join(artifacts, 'desktop-empty.png'), fullPage: true });
  await page.locator('#upload-open').click();
  await page.locator('#upload-files').setInputFiles({ name: 'sample.mp4', mimeType: 'video/mp4', buffer: media || Buffer.from('frontend-test') });
  await page.getByRole('button', { name: '开始上传', exact: true }).click();
  await page.locator('#video-title').filter({ hasText: hostile }).waitFor();
  assert.equal(await page.evaluate(() => window.injected), undefined);
  assert.equal(calls.find(c => c.path === '/api/videos' && c.method === 'POST').headers['content-type'].startsWith('multipart/form-data; boundary='), true);
  assert.match(calls.find(c => c.path === '/api/videos' && c.method === 'POST').body, /name="files"/);
  await page.locator('#video-search').fill('unmatched');
  await page.getByText('没有匹配的视频', { exact: true }).waitFor();
  await page.locator('#video-search').fill('');
  await page.locator('#evidence-filter').selectOption('audio');
  await page.getByText('暂无证据', { exact: true }).waitFor();
  await page.locator('#evidence-filter').selectOption('all');
  assert.equal(await page.locator('.evidence-time').first().textContent(), '00:02.000 – 00:02.100');
  await page.locator('#analyze').click();
  await page.getByText('正在启动', { exact: true }).waitFor();
  await page.getByRole('button', { name: '取消任务', exact: true }).click();
  await page.getByRole('button', { name: '重试分析', exact: true }).click();
  assert.equal(calls.filter(c => c.path.endsWith('/analyze')).length, 2);
  assert.ok(calls.filter(c => c.path.endsWith('/analyze')).every(c => c.body === null));
  jobs[0].status = 'completed';
  jobs.push({ id: 'query-job', video_id: 'v1', kind: 'query', status: 'running', stage: 'starting', progress: 0.1 });
  sample.status = 'ready';
  await page.locator('#refresh').click();
  await page.waitForFunction(() => !document.querySelector('#refresh').disabled);
  await page.getByText('正在启动', { exact: true }).waitFor();
  assert.equal(await page.locator('#analyze').isEnabled(), true);
  assert.equal(await page.locator('#analyze').innerText(), '开始分析');
  jobs[1].status = 'failed';
  await page.locator('#refresh').click();
  await page.waitForFunction(() => !document.querySelector('#refresh').disabled);
  assert.equal(await page.getByRole('button', { name: '重试分析', exact: true }).count(), 0);
  await page.locator('#question').fill('为什么移动？');
  await page.locator('#ask-submit').click();
  await page.getByText('可见物体移动，原因尚不明确。', { exact: true }).waitFor({ timeout: 15000 });
  await page.getByText('缺少施力前的画面', { exact: true }).waitFor();
  await page.getByText('时间边界为近似值，无法精确定位', { exact: true }).waitFor();
  assert.ok(queryPolls > 0);
  assert.deepEqual(JSON.parse(calls.find(c => c.path.endsWith('/queries') && c.method === 'POST').body), { question: '为什么移动？' });
  await page.getByRole('button', { name: /定位证据.*00:02/ }).first().click();
  if (media) {
    await page.waitForFunction(() => Math.abs(document.querySelector('#player').currentTime - 2) < 0.3);
    assert.equal(await page.locator('#player').evaluate(el => el.videoWidth > 0), true);
  }
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.setViewportSize({ width: 1614, height: 725 });
  const framing = await page.evaluate(() => ({ height: document.querySelector('#player-stage').getBoundingClientRect().height, evidenceTop: document.querySelector('#evidence-heading').getBoundingClientRect().top, fit: getComputedStyle(document.querySelector('#player')).objectFit }));
  assert.ok(framing.height <= 725 * 0.48 + 1);
  assert.ok(framing.evidenceTop < 725);
  assert.equal(framing.fit, 'contain');
  await page.screenshot({ path: join(artifacts, 'desktop-workspace.png'), fullPage: true });
  await page.locator('#provider-open').click();
  await page.getByRole('dialog', { name: '服务状态' }).waitFor();
  await page.getByText('asr', { exact: true }).waitFor();
  await page.locator('#provider-close').click();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole('button', { name: '问答', exact: true }).click();
  assert.equal(await page.locator('#question').isVisible(), true);
  await page.screenshot({ path: join(artifacts, 'mobile-question.png'), fullPage: true });
  await page.getByRole('button', { name: '工作区', exact: true }).click();
  await page.screenshot({ path: join(artifacts, 'mobile-player.png'), fullPage: true });
  for (const width of [320, 390, 768, 1024, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, `overflow at ${width}`);
  }
  breakEvidence = true;
  await page.locator('#refresh').click();
  await page.getByText('证据读取失败', { exact: true }).waitFor();
  assert.ok(calls.some(call => call.path === '/api/status/check' && call.method === 'POST'));
  breakEvidence = false;
  await page.locator('#refresh').click();
  await page.locator('#evidence-list button').first().waitFor();
  authenticated = false;
  await page.locator('#refresh').click();
  await page.getByRole('dialog', { name: '登录工作区' }).waitFor();
  await page.getByLabel('访问令牌', { exact: true }).fill('test-token');
  await page.getByRole('button', { name: '登录', exact: true }).click();
  await page.getByText('可见物体移动，原因尚不明确。', { exact: true }).waitFor();
  await page.reload();
  await page.getByText('可见物体移动，原因尚不明确。', { exact: true }).waitFor();
  videos.push({ id: 'v2', name: '第二个视频', status: 'uploaded', duration_ms: null });
  await page.locator('#refresh').click();
  await page.getByRole('button', { name: '第二个视频', exact: true }).waitFor();
  await page.locator('#question').fill('尚未提交的草稿');
  await page.getByRole('button', { name: '第二个视频', exact: true }).click();
  await page.getByText('暂无问答记录', { exact: true }).waitFor();
  assert.equal(await page.locator('#question').inputValue(), '');
  await page.getByRole('button', { name: hostile, exact: true }).click();
  await page.getByText('可见物体移动，原因尚不明确。', { exact: true }).waitFor();
  assert.equal(await page.locator('#question').inputValue(), '尚未提交的草稿');
  await page.locator('#upload-open').click();
  await page.locator('#upload-files').setInputFiles({ name: 'not-video.txt', mimeType: 'text/plain', buffer: Buffer.from('text') });
  await page.getByText('无法上传：not-video.txt', { exact: true }).waitFor();
  assert.equal(await page.locator('#upload-submit').isDisabled(), true);
  await page.locator('#dropzone').evaluate(element => {
    const transfer = new DataTransfer();
    transfer.items.add(new File(['test'], 'dropped.mp4', { type: 'video/mp4' }));
    element.dispatchEvent(new DragEvent('drop', { dataTransfer: transfer, bubbles: true, cancelable: true }));
  });
  await page.getByText('dropped.mp4', { exact: true }).waitFor();
  await page.getByRole('button', { name: '移除 dropped.mp4', exact: true }).click();
  assert.equal(await page.locator('#upload-submit').isDisabled(), true);
  await page.locator('#upload-close').click();
  await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent('pagehide')));
  const callsAfterUnload = calls.length;
  await page.waitForTimeout(2200);
  assert.equal(calls.length, callsAfterUnload, 'requests continued after unload');
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ checks: 'auth, empty state, multipart upload, analyze/cancel/retry, query polling/history, answer envelope/gaps/citations, XSS, providers, seeking, responsive overflow, failure recovery, reload', mediaChecked: Boolean(media), artifacts, pageErrors: errors }, null, 2));
} catch (error) {
  console.error(JSON.stringify(await page.evaluate(() => {
    const video = document.querySelector('#player');
    return { time: video?.currentTime, duration: video?.duration, readyState: video?.readyState, error: video?.error?.message, src: video?.currentSrc, text: document.body.innerText.slice(-4500) };
  })), null, 2);
  await page.screenshot({ path: join(artifacts, 'failure.png'), fullPage: true });
  throw error;
} finally {
  await browser.close();
  await new Promise(resolve => server.close(resolve));
}
