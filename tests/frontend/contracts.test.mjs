import test from 'node:test';
import assert from 'node:assert/strict';

const base = '../../src/xihevideo_causal_qa/app/static/';

test('short evidence spans retain millisecond boundaries without zero-length labels', async () => {
  const { formatSpan } = await import(`${base}model.js`);
  assert.equal(typeof formatSpan, 'function');
  assert.equal(formatSpan(4000, 4100), '00:04.000 – 00:04.100');
  assert.equal(formatSpan(0, 100), '00:00.000 – 00:00.100');
  assert.equal(formatSpan(950, 1050), '00:00.950 – 00:01.050');
  assert.equal(formatSpan(4000, 4000), '00:04');
  assert.equal(formatSpan(4125, null), '00:04.125');
  assert.equal(formatSpan(2000, 4000), '00:02 – 00:04');
  assert.equal(formatSpan(null, null), '--:--');
});

test('query jobs never block analysis controls for a video', async () => {
  const { hasPendingAnalysis } = await import(`${base}model.js`);
  assert.equal(typeof hasPendingAnalysis, 'function');
  const jobs = [{ kind: 'query', status: 'running', video_id: 'v1' }, { kind: 'analysis', status: 'completed', video_id: 'v1' }];
  assert.equal(hasPendingAnalysis(jobs, 'v1'), false);
  jobs.push({ kind: 'analysis', status: 'queued', video_id: 'v2' });
  assert.equal(hasPendingAnalysis(jobs, 'v1'), false);
  assert.equal(hasPendingAnalysis(jobs, 'v2'), true);
});

test('stages and evidence gaps use Chinese labels while answer prose stays verbatim', async () => {
  const { stageLabel, gapLabel, answerContent } = await import(`${base}model.js`);
  assert.equal(typeof stageLabel, 'function');
  assert.equal(typeof gapLabel, 'function');
  assert.equal(stageLabel('starting'), '正在启动');
  assert.equal(stageLabel('captions'), '识别画面内容');
  assert.equal(stageLabel('提取画面'), '提取画面');
  assert.equal(stageLabel('future_stage'), '处理中');
  assert.equal(gapLabel('coarse_boundary'), '时间边界为近似值，无法精确定位');
  assert.equal(gapLabel({ code: 'index_not_ready' }), '视频索引尚未就绪');
  assert.equal(gapLabel('causal_capability_unavailable'), '因果推理服务尚未就绪，无法完成证据核验');
  assert.equal(gapLabel('缺少施力前的画面'), '缺少施力前的画面');
  assert.equal(answerContent({ answer: 'Approximately 4-5s' }).text, 'Approximately 4-5s');
});

test('API client implements same-origin cookie, multipart and asynchronous query contracts', async () => {
  const { ApiClient } = await import(`${base}api.js`);
  const requests = [];
  const api = new ApiClient({ fetch: async (url, init) => {
    requests.push({ url, ...init });
    return new Response(JSON.stringify({ items: [], id: 'q1' }));
  }});
  await api.login('secret');
  await api.upload([new File(['bytes'], 'clip.mp4', { type: 'video/mp4' })]);
  await api.analyze('a/b');
  await api.ask('v1', '发生了什么？');
  await api.query('q1');
  await api.cancel('j1');
  await api.checkStatus();
  assert.equal(requests[0].url, '/api/session');
  assert.equal(requests[0].body, JSON.stringify({ token: 'secret' }));
  assert.ok(requests.every(request => request.credentials === 'same-origin'));
  assert.equal(requests[1].body.getAll('files')[0].name, 'clip.mp4');
  assert.equal(requests[1].headers.has('Content-Type'), false);
  assert.equal(requests[2].url, '/api/videos/a%2Fb/analyze');
  assert.equal(requests[2].body, undefined);
  assert.equal(requests[3].body, JSON.stringify({ question: '发生了什么？' }));
  assert.equal(requests[4].url, '/api/queries/q1');
  assert.equal(requests[4].method, 'GET');
  assert.equal(requests[5].url, '/api/jobs/j1/cancel');
  assert.equal(requests[6].url, '/api/status/check');
  assert.equal(requests[6].method, 'POST');
  assert.equal(requests[6].body, undefined);
  api.abortAll();
});

test('protected 401 raises a readable API error and requests login once', async () => {
  const { ApiClient } = await import(`${base}api.js`);
  let unauthorized = 0;
  const api = new ApiClient({
    fetch: async () => new Response(JSON.stringify({ detail: '登录已过期', code: 'unauthorized' }), { status: 401 }),
    onUnauthorized: () => { unauthorized += 1; },
  });
  await assert.rejects(api.videos(), { message: '登录已过期', status: 401 });
  assert.equal(unauthorized, 1);
  await assert.rejects(api.login('bad'), { status: 401 });
  assert.equal(unauthorized, 1);
});

test('unload cancellation aborts in-flight requests', async () => {
  const { ApiClient } = await import(`${base}api.js`);
  const api = new ApiClient({ fetch: (_url, { signal }) => new Promise((_resolve, reject) => {
    signal.addEventListener('abort', () => reject(signal.reason), { once: true });
  }) });
  const pending = api.videos();
  api.abortAll();
  await assert.rejects(pending, { name: 'AbortError' });
});

test('transport timeout is bounded and empty/malformed responses fail clearly', async () => {
  const { ApiClient } = await import(`${base}api.js`);
  const timeout = new ApiClient({ timeout: 10, fetch: (_url, { signal }) => new Promise((_r, reject) => {
    signal.addEventListener('abort', () => reject(signal.reason), { once: true });
  }) });
  await assert.rejects(timeout.videos(), /超时/);
  const malformed = new ApiClient({ fetch: async () => new Response('<html>failure</html>', { status: 502 }) });
  await assert.rejects(malformed.videos(), /502/);
});

test('answer envelopes retain gaps, citations and truthful missing values', async () => {
  const { answerContent, normalizeVideo, normalizeEvidence, formatTime, progressValue, isPending, safeMediaUrl, providerRows } = await import(`${base}model.js`);
  assert.deepEqual(providerRows([{ service: 'vlm', status: 'available' }]), [{ name: 'vlm', status: 'available', detail: '' }]);
  assert.deepEqual(answerContent({ answer: '结果', citations: [{ start_ms: 1000 }], gaps: ['缺少音频'] }), {
    text: '结果', citations: [{ start_ms: 1000 }], gaps: ['缺少音频'], status: '',
  });
  const envelope = answerContent({ answer: { answer_text: '保守结论', citations: [{ evidence_id: 'e1' }], gaps: ['未覆盖'], status: 'insufficient_evidence' } });
  assert.equal(envelope.text, '保守结论');
  assert.equal(envelope.citations[0].evidence_id, 'e1');
  assert.equal(answerContent({ answer: null }).text, '');
  assert.equal(normalizeVideo({ id: 3, metadata: { duration_ms: 12500 } }).duration_ms, 12500);
  assert.equal(normalizeVideo({ id: 'v' }).name, '未命名视频');
  assert.equal(normalizeVideo({ id: 'v' }).thumbnail_url, '');
  assert.equal(normalizeEvidence({ id: 'e', start_ms: 1000 }).end_ms, null);
  assert.equal(formatTime(null), '--:--');
  assert.equal(formatTime(12500), '00:12');
  assert.equal(progressValue(0.5), 50);
  assert.equal(progressValue(56), 56);
  assert.equal(progressValue(null), null);
  assert.equal(isPending('processing'), true);
  assert.equal(isPending('failed'), false);
  assert.equal(safeMediaUrl('javascript:alert(1)'), '');
  assert.equal(safeMediaUrl('//evil.example/track'), '');
  assert.equal(safeMediaUrl('/api/artifacts/e1'), '/api/artifacts/e1');
});
