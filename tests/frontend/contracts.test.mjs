import test from 'node:test';
import assert from 'node:assert/strict';
import { Element, document, descendants } from './dom-fixture.mjs';

const base = '../../src/xihevideo_causal_qa/app/static/';

async function queryView(query, options = {}) {
  const { renderQueries } = await import(`${base}views.js`);
  globalThis.document = document;
  const container = new Element('div');
  renderQueries(container, [query], [], 'v1', { loading: false, error: '', pollErrors: {}, busy: false, ...options });
  return container;
}

test('successful limited answers retain prose and citations with an informational limitation label', async () => {
  const view = await queryView({ id: 'q1', status: 'succeeded', answer_status: 'answered_with_limitations',
    answer: 'Approximately 4-5s', gaps: ['bounded_frame_sampling', 'coarse_boundary'],
    citations: [{ start_ms: 4000, end_ms: 4100 }] });
  assert.match(view.textContent, /已回答.*适用范围与精度/);
  assert.match(view.textContent, /Approximately 4-5s/);
  assert.doesNotMatch(view.textContent, /证据缺口|服务异常/);
  const elements = descendants(view);
  assert.ok(elements.some(node => node.className.includes('limitations')));
  assert.ok(elements.some(node => node.className === 'citation' && node.dataset.seek === 4000));
  assert.ok(!elements.some(node => node.dataset.action === 'retry-query'));
});

for (const code of ['provider_unavailable', 'deadline_exceeded', 'budget_exhausted', 'verification_budget_exhausted',
  'causal_capability_unavailable', 'agent_model_unavailable', 'query_provider_failed', 'invalid_response',
  'timeout', 'replay_incomplete', 'query_source_invalid', 'timeline_mismatch', 'manifest_invalid',
  'retrieval_contract_mismatch', 'invalid_phase_transition', 'definition_invalid']) {
  test(`historical unresolved ${code} is a retryable service failure without false evidence absence`, async () => {
    const view = await queryView({ id: 'q1', status: 'unresolved', answer: '现有证据不足以得出结论',
      gaps: ['bounded_frame_sampling', code], error: { message: 'private-secret' } });
    assert.match(view.textContent, /服务异常/);
    assert.doesNotMatch(view.textContent, /现有证据不足|证据缺口|private-secret/);
    assert.ok(descendants(view).some(node => node.className === 'status-badge bad'));
    assert.ok(descendants(view).some(node => node.dataset.action === 'retry-query' && !node.disabled));
  });
}

test('evidence insufficiency stays distinct from service failure and does not offer blind retry', async () => {
  const view = await queryView({ id: 'q1', status: 'unresolved', answer_status: 'unresolved',
    answer: '无法确认变色原因', gaps: ['causal_evidence_incomplete'] });
  assert.match(view.textContent, /证据不足.*无法确认变色原因.*待补充的证据/);
  assert.doesNotMatch(view.textContent, /服务异常|causal_evidence_incomplete/);
  assert.ok(descendants(view).some(node => node.className === 'status-badge warning'));
  assert.ok(!descendants(view).some(node => node.dataset.action === 'retry-query'));
});

test('explicit API failure classification wins over transient historical gaps', async () => {
  const query = { status: 'unresolved', answer_status: 'unresolved', failure_code: null,
    answer: '无法唯一确认所问事件。', gaps: ['observation_invalid', 'anchor_ambiguous'] };
  const view = await queryView(query);
  assert.match(view.textContent, /证据不足.*无法唯一确认所问事件.*待补充的证据/);
  assert.doesNotMatch(view.textContent, /服务异常/);
  assert.ok(descendants(view).some(node => node.className === 'status-badge warning'));
  assert.ok(!descendants(view).some(node => node.dataset.action === 'retry-query'));
  const { failure_code, ...legacy } = query;
  const historical = await queryView(legacy);
  assert.match(historical.textContent, /服务异常/);
  assert.ok(descendants(historical).some(node => node.dataset.action === 'retry-query'));
});

test('retained Chinese causal history with no localization match stays evidence insufficient', async () => {
  const view = await queryView({ status: 'unresolved', question: '为什么画面由蓝色变成黄色？',
    answer: '已有证据尚不能建立所问事件与原因的联系，无法确定其原因。',
    gaps: ['no_observations', 'localization_unavailable', 'candidate_unverified'] });
  assert.match(view.textContent, /证据不足.*无法确定其原因.*待补充的证据/);
  assert.doesNotMatch(view.textContent, /服务异常|服务暂不可用|no_observations|localization_unavailable|candidate_unverified/);
  assert.ok(descendants(view).some(node => node.className === 'status-badge warning'));
  assert.ok(!descendants(view).some(node => node.className === 'status-badge bad' || node.dataset.action === 'retry-query'));
});

test('refinement and audio limitations have specific Chinese labels without failure styling', async () => {
  const labels = {
    bounded_query_frame_sampling: '补充画面采样有限，部分细节可能未被覆盖',
    query_refinement_window_limited: '补充分析仅覆盖所选时间范围',
    query_refinement_mapping_missing: '补充画面缺少可靠的时间对应信息',
    source_audio_verification_missing: '原始音频尚未完成独立核验',
    source_audio_speech_missing: '原始音频中未获得可核验的语音',
    query_transcript_segments_truncated: '本次仅核验了部分转写片段',
  };
  const view = await queryView({ status: 'succeeded', answer_status: 'answered_with_limitations',
    answer: '约 4 秒出现红色方块', gaps: Object.keys(labels) });
  assert.match(view.textContent, /已回答.*约 4 秒出现红色方块.*适用范围与精度/);
  for (const [code, label] of Object.entries(labels)) {
    assert.ok(view.textContent.includes(label));
    assert.ok(!view.textContent.includes(code));
  }
  assert.doesNotMatch(view.textContent, /证据缺口|服务异常/);
  assert.ok(descendants(view).some(node => node.className === 'gaps limitations'));
  assert.ok(!descendants(view).some(node => /(?:^|\s)(?:bad|warning|error-text|evidence-gaps)(?:\s|$)/.test(node.className) || node.dataset.action === 'retry-query'));
});

test('refinement and sufficiency stages render translated progress', async () => {
  for (const [stage, label] of Object.entries({ refining_evidence: '补充核验证据', sufficiency_decision: '评估证据充分性' })) {
    const view = await queryView({ status: 'running', diagnostics: { stage, elapsed_ms: 12000, complete: false } });
    assert.ok(view.textContent.includes(label));
    assert.ok(!view.textContent.includes(stage));
    assert.match(view.textContent, /已用时 12 秒/);
  }
});

test('legacy completed jobs respect unresolved answer envelopes', async () => {
  for (const status of ['unresolved', 'insufficient_evidence']) {
    const view = await queryView({ status: 'completed', answer: { status,
      answer_text: '无法确认原因', gaps: ['causal_evidence_incomplete'] } });
    assert.match(view.textContent, /证据不足.*无法确认原因.*待补充的证据/);
    assert.doesNotMatch(view.textContent, /已回答|适用范围与精度/);
  }
});

test('legacy failed answer envelopes use safe failure text and retry', async () => {
  const view = await queryView({ status: 'completed', answer: { status: 'failed', answer_text: 'private-secret' } });
  assert.match(view.textContent, /服务异常/);
  assert.doesNotMatch(view.textContent, /private-secret|已回答/);
  assert.ok(descendants(view).some(node => node.dataset.action === 'retry-query'));
});

test('pending diagnostics show a translated stage and elapsed time, completed results keep final elapsed', async () => {
  const query = { id: 'q1', status: 'running', diagnostics: { stage: 'evidence_loading', elapsed_ms: 12500,
    complete: false, stages: [{ name: 'private-secret', total_ms: 500, count: 1 }], details: 'private-secret' } };
  let view = await queryView(query);
  assert.match(view.textContent, /加载视频证据/);
  assert.match(view.textContent, /已用时 12.5 秒/);
  assert.doesNotMatch(view.textContent, /private-secret|evidence_loading/);
  view = await queryView({ ...query, status: 'succeeded', answer: '结果',
    diagnostics: { ...query.diagnostics, stage: 'completed', complete: true, elapsed_ms: 33594 } });
  assert.match(view.textContent, /耗时 33.6 秒/);
  assert.doesNotMatch(view.textContent, /加载视频证据|已用时/);
});

test('live query stages preserve preparation, verification and cause analysis semantics', async () => {
  const { stageLabel } = await import(`${base}model.js`);
  const labels = { preparing: '准备问答', loading_evidence: '加载视频证据', connecting_index: '连接检索服务',
    preparing_evidence: '准备视频证据', localization_planning: '规划事件定位', anchor_confirm: '核验目标事件',
    anchor_rank: '筛选候选事件', embedding_decision: '选择检索方式', expand_similar_occurrences: '检索相关事件',
    selected_anchor: '确认目标事件', boundary_refine: '细化事件时间', temporal_expand: '检索前后证据',
    evidence_assemble: '核验因果证据', media_context: '补充视频证据', media_analyze: '核验补充证据' };
  for (const [stage, label] of Object.entries(labels)) assert.equal(stageLabel(stage, 'running'), label);
});

test('retry respects readiness and cancelled/index-not-ready history does not masquerade as evidence absence', async () => {
  const failed = await queryView({ status: 'failed', failure_code: 'provider_unavailable', answer_status: 'failed' }, { ready: false });
  assert.ok(descendants(failed).find(node => node.dataset.action === 'retry-query').disabled);
  for (const code of ['index_not_ready', 'cancelled']) {
    const view = await queryView({ status: 'unresolved', answer: '现有证据不足', gaps: [code] });
    assert.doesNotMatch(view.textContent, /证据不足|服务异常|证据缺口/);
    assert.match(view.textContent, code === 'cancelled' ? /已取消/ : /等待分析/);
  }
});

test('usable success remains readable when a recoverable service warning was retained', async () => {
  const view = await queryView({ status: 'succeeded', answer_status: 'answered_with_limitations',
    answer: '可确认事件发生在约 4 秒', gaps: ['coarse_boundary', 'provider_unavailable'] });
  assert.match(view.textContent, /已回答.*可确认事件.*适用范围与精度/);
  assert.doesNotMatch(view.textContent, /服务异常|证据缺口/);
  assert.ok(!descendants(view).some(node => node.dataset.action === 'retry-query'));
});

test('question controls require ready analysis and use translated admission errors', async () => {
  const { renderQuestionControls } = await import(`${base}views.js`);
  const { canAskQuestion, readableError } = await import(`${base}model.js`);
  assert.equal(typeof renderQuestionControls, 'function');
  assert.equal(typeof canAskQuestion, 'function');
  for (const status of ['uploaded', 'pending', 'running', 'failed', 'interrupted', 'cancelled', 'ready']) {
    const input = new Element('textarea'), submit = new Element('button'), hint = new Element('span');
    input.value = 'Why?';
    renderQuestionControls(input, submit, hint, { status }, { locked: false, busy: false });
    assert.equal(input.disabled, status !== 'ready');
    assert.equal(submit.disabled, status !== 'ready');
    assert.equal(canAskQuestion({ status }), status === 'ready');
    if (status !== 'ready') assert.match(hint.textContent, /分析/);
  }
  assert.match(readableError({ code: 'index_not_ready', message: '/private/path' }), /分析/);
  assert.doesNotMatch(readableError({ code: 'index_not_ready', message: '/private/path' }), /private/);
  for (const [video, locked, busy, draft, enabled] of [
    [null, false, false, 'Why?', false], [{ status: 'ready' }, true, false, 'Why?', false],
    [{ status: 'ready' }, false, true, 'Why?', false], [{ status: 'ready' }, false, false, ' ', false],
    [{ status: 'ready' }, false, false, 'Why?', true],
  ]) {
    const input = new Element('textarea'), submit = new Element('button'), hint = new Element('span');
    input.value = draft;
    renderQuestionControls(input, submit, hint, video, { locked, busy });
    assert.equal(!submit.disabled, enabled);
  }
});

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
