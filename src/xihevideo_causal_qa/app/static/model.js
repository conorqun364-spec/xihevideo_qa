export const text = value => typeof value === 'string' || typeof value === 'number' ? String(value) : '';
export const items = value => Array.isArray(value?.items) ? value.items : Array.isArray(value) ? value : [];
export const milliseconds = value => value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value)) && Number(value) >= 0 ? Number(value) : null;
export const isPending = status => ['queued', 'pending', 'running', 'processing', 'analyzing', 'cancelling', 'cancel_requested', 'submitted', 'uploading'].includes(status);
export const isFailure = status => ['failed', 'error', 'interrupted'].includes(status);
export const isCancelled = status => ['cancelled', 'canceled'].includes(status);
export const hasPendingAnalysis = (jobs, videoId) => jobs.some(job => job.kind === 'analysis' && text(job.video_id) === text(videoId) && isPending(job.status));
export const canAskQuestion = (video, locked = false) => video?.status === 'ready' && !locked;
export const canDeleteVideo = (video, jobs = [], queries = []) => Boolean(video?.id &&
  video.status !== 'deleted' && !isPending(video.status) &&
  !jobs.some(job => text(job.video_id) === text(video.id) && isPending(job.status)) &&
  !queries.some(query => isPending(query.status)));

export function stageLabel(stage, status = 'processing') {
  const labels = { starting: '正在启动', queued: '等待处理', preprocessing: '预处理视频', frames: '提取画面', captions: '识别画面内容', transcription: '转写音频', embedding: '生成向量', indexing: '建立索引', publishing: '发布分析结果', querying: '处理问题', retrieval: '检索证据', verification: '核验证据', answering: '生成回答', completed: '已完成', failed: '失败', cancelled: '已取消', interrupted: '已中断' };
  Object.assign(labels, { waiting_resources: '等待处理资源',
    admission: '接收问题', pending: '等待处理', preparation: '准备问答', evidence_loading: '加载视频证据',
    index_connection: '连接检索服务', manifest_loading: '读取视频证据', manifest: '准备视频证据', intent_ready: '理解问题',
    anchor_localize: '定位目标事件', localization: '定位目标事件', locate_video_candidates: '定位目标事件',
    candidate_verification: '核验目标事件', verify_video_candidate: '核验目标事件', anchor_verify: '核验目标事件',
    search_temporal_evidence: '检索前后证据', temporal_retrieval: '检索前后证据', retrieve_causal_evidence: '核验因果证据',
    causal_reasoning: '分析因果关系', sufficiency: '评估证据', answer_rendering: '生成回答', persistence: '保存回答', workflow: '分析问题',
    preparing: '准备问答', loading_evidence: '加载视频证据', connecting_index: '连接检索服务', preparing_evidence: '准备视频证据',
    localization_planning: '规划事件定位', anchor_rank: '筛选候选事件', embedding_decision: '选择检索方式',
    expand_similar_occurrences: '检索相关事件', anchor_confirm: '核验目标事件', selected_anchor: '确认目标事件',
    boundary_refine: '细化事件时间', temporal_expand: '检索前后证据', evidence_assemble: '核验因果证据',
    refining_evidence: '补充核验证据', sufficiency_decision: '评估证据充分性',
    media_enrich: '补充视频证据', media_verify: '核验补充证据', media_context: '补充视频证据', media_analyze: '核验补充证据' });
  return labels[stage] || (/[\u3400-\u9fff]/.test(text(stage)) ? text(stage) : statusLabel(status));
}

export function gapLabel(gap) {
  const value = text(gap) || text(gap?.description ?? gap?.message ?? gap?.code);
  const labels = {
    coarse_boundary: '时间边界为近似值，无法精确定位',
    coverage_incomplete: '证据尚未覆盖完整视频',
    bounded_frame_sampling: '画面采样有限，部分细节可能未被覆盖',
    bounded_video_summary: '结论仅涵盖已采样的视频片段',
    bounded_query_frame_sampling: '补充画面采样有限，部分细节可能未被覆盖',
    query_refinement_window_limited: '补充分析仅覆盖所选时间范围',
    first_occurrence_unverified: '尚未核实更早画面，首次出现边界仍不确定',
    temporal_source_sampling: '原始视频仅完成有限采样，时间边界仍有不确定性',
    temporal_decode_limit: '原始视频解码已达本次限额，时间边界核验未完成',
    temporal_source_window_limited: '原始视频核验仅覆盖所选时间范围',
    query_refinement_mapping_missing: '补充画面缺少可靠的时间对应信息',
    source_audio_verification_missing: '原始音频尚未完成独立核验',
    source_audio_speech_missing: '原始音频中未获得可核验的语音',
    query_transcript_segments_truncated: '本次仅核验了部分转写片段',
    occurrence_verification_pending: '事件证据尚待核验',
    no_observations: '未获得可用于核验的观测证据',
    localization_unavailable: '事件定位未能完成',
    candidate_unverified: '候选事件尚未通过证据核验',
    index_not_ready: '视频索引尚未就绪',
    no_occurrences: '未找到可核验的事件',
    no_evidence: '未找到相关证据',
    insufficient_evidence: '现有证据不足以得出结论',
    causal_evidence_incomplete: '现有证据无法确认事件原因',
    sufficiency_failed: '现有证据尚不足以支持结论',
    claim_evidence_missing: '结论缺少对应证据',
    directional_evidence_missing: '缺少事件前后的关联证据',
    missing_before_evidence: '缺少事件发生前的证据',
    missing_after_evidence: '缺少事件发生后的证据',
    before_missing: '缺少事件发生前的证据',
    target_missing: '缺少事件本身的证据',
    after_missing: '缺少事件发生后的证据',
    minimum_evidence_missing: '尚未满足得出结论所需的最低证据要求',
    selected_anchor_missing_or_stale: '所选事件证据缺失或已过期',
    critical_evidence_conflict: '关键证据存在冲突',
    causal_packet_missing: '缺少因果关系证据',
    stale_packet: '证据已过期，需要重新核验',
    replay_incomplete: '历史记录不完整，无法还原核验结果',
    revision_mismatch: '证据版本与当前视频不一致',
    cancelled: '处理已取消，证据核验未完成',
    interrupted: '处理已中断，证据核验未完成',
    provider_unavailable: '模型服务不可用，证据核验未完成',
    causal_capability_unavailable: '因果推理服务尚未就绪，无法完成证据核验',
    query_failed: '问题处理失败，未能完成证据核验',
    budget_exhausted: '已达到处理限额，证据核验未完成',
    timeout: '处理超时，证据核验未完成',
  };
  if (/^candidate:[^:]+:coverage_incomplete$/.test(value)) return '候选事件的证据覆盖不完整';
  if (/^provider_[0-9]+:status_partial$/.test(value)) return '模型仅返回部分证据';
  if (value === 'verification_status:partial') return '证据核验仅部分完成';
  if (/^(candidate:|provider_[0-9]+:|verification_status:)/.test(value)) return '存在尚未解决的证据缺口';
  return labels[value] || (/^[a-z][a-z0-9_]*_[a-z0-9_]+$/.test(value) ? '存在尚未解决的证据缺口' : value) || '未说明的证据缺口';
}

export function statusLabel(status) {
  const answerStates = { unresolved: '证据不足', answered: '已回答', answered_with_limitations: '已回答（有局限）', service_failed: '服务异常', index_not_ready: '等待分析', cached: '已缓存', configured: '已配置', unchecked: '未检测', checking: '检测中' };
  if (answerStates[status]) return answerStates[status];
  return ({ ready: '就绪', uploaded: '待分析', queued: '排队中', pending: '等待中', submitted: '已提交', running: '处理中', processing: '处理中', analyzing: '分析中', completed: '已完成', complete: '已完成', succeeded: '已完成', success: '已完成', failed: '失败', error: '异常', interrupted: '已中断', cancelled: '已取消', canceled: '已取消', cancelling: '取消中', cancel_requested: '取消中', healthy: '正常', ok: '正常', available: '可用', degraded: '受限', unavailable: '不可用', disabled: '未启用', not_configured: '未配置', insufficient_evidence: '证据不足', abstained: '证据不足', unknown: '未知' })[status] || text(status) || '未知';
}

export function safeMediaUrl(value) {
  if (typeof value !== 'string' || !value.trim() || /[\u0000-\u0020\\]/.test(value)) return '';
  if (value.startsWith('/') && !value.startsWith('//')) return value;
  try {
    const url = new URL(value);
    return ['http:', 'https:'].includes(url.protocol) && !url.username && !url.password ? url.href : '';
  } catch { return ''; }
}

export function normalizeVideo(value = {}) {
  const metadata = value.metadata && typeof value.metadata === 'object' ? value.metadata : {};
  return { ...value, id: text(value.id), name: text(value.name) || '未命名视频', status: text(value.status), metadata,
    duration_ms: milliseconds(value.duration_ms ?? metadata.duration_ms), thumbnail_url: safeMediaUrl(value.thumbnail_url ?? metadata.thumbnail_url) };
}

export function normalizeEvidence(value = {}) {
  return { ...value, id: text(value.id), start_ms: milliseconds(value.start_ms), end_ms: milliseconds(value.end_ms),
    description: text(value.description), modality: text(value.modality), thumbnail_url: safeMediaUrl(value.thumbnail_url) };
}

export function answerContent(query = {}) {
  const envelope = query.answer && typeof query.answer === 'object' ? query.answer : {};
  return {
    text: typeof query.answer === 'string' ? query.answer : text(envelope.answer_text ?? envelope.text ?? envelope.answer),
    citations: Array.isArray(query.citations) && query.citations.length ? query.citations : Array.isArray(envelope.citations) ? envelope.citations : [],
    gaps: Array.isArray(query.gaps) && query.gaps.length ? query.gaps : Array.isArray(envelope.gaps) ? envelope.gaps : [],
    status: text(query.answer_status ?? envelope.answer_status ?? envelope.status),
  };
}

const queryFailures = {
  provider_unavailable: '模型服务暂不可用，请稍后重试',
  agent_model_unavailable: '问答模型暂不可用，请稍后重试',
  causal_capability_unavailable: '因果分析服务暂不可用，请稍后重试',
  query_provider_failed: '模型服务处理失败，请稍后重试',
  query_source_invalid: '视频分析数据暂不可用，请重新分析视频',
  query_failed: '问题处理失败，请重试',
  deadline_exceeded: '问题处理超时，请稍后重试',
  timeout: '问题处理超时，请稍后重试',
  budget_exhausted: '本次处理已达到限额，未能完成回答，可重试',
  verification_budget_exhausted: '本次核验已达到限额，未能完成回答，可重试',
  invalid_response: '模型服务返回异常，请稍后重试',
  invalid_configuration: '问答服务配置异常，暂时无法回答',
  not_configured: '问答服务尚未配置，暂时无法回答',
  http_error: '模型服务请求失败，请稍后重试',
  transport_error: '模型服务连接失败，请稍后重试',
  response_too_large: '模型服务返回异常，请稍后重试',
  replay_incomplete: '历史处理记录不完整，无法恢复回答，可重试',
  revision_mismatch: '视频分析版本已变化，请重新分析视频',
  timeline_mismatch: '视频时间信息不一致，请重新分析视频',
  manifest_invalid: '视频分析数据暂不可用，请重新分析视频',
  retrieval_contract_mismatch: '视频检索服务异常，请稍后重试',
  invalid_phase_transition: '问答服务处理异常，请重试',
  definition_invalid: '问答服务配置异常，暂时无法回答',
  contract_invalid: '问答服务处理异常，请重试',
  observation_invalid: '模型服务返回异常，请稍后重试',
  database_unavailable: '问答记录暂不可用，请稍后重试',
  interrupted: '问题处理已中断，可重试',
  orphaned: '问题处理已中断，可重试',
};
export const queryFailureMessage = code => queryFailures[code] || queryFailures.query_failed;
const resultCode = value => text(value?.code) || text(value);

export function queryPresentation(query) {
  const answer = answerContent(query);
  const explicitFailureCode = Object.hasOwn(query, 'failure_code');
  const codes = (explicitFailureCode ? [query.failure_code] : [query.failure_code, query.error, ...answer.gaps]).map(resultCode);
  const successfulStatus = ['succeeded', 'success', 'completed', 'complete', 'answered', 'answered_with_limitations'];
  const success = successfulStatus.includes(query.status) && (!answer.status || successfulStatus.includes(answer.status));
  if (isPending(query.status)) return { answer, status: query.status, retry: false };
  if (isCancelled(query.status) || isCancelled(answer.status) || (!success && codes.includes('cancelled'))) return { answer, status: 'cancelled', retry: true };
  if (!success && codes.includes('index_not_ready')) return { answer, status: 'index_not_ready', retry: false };
  const failureCode = codes.find(code => Object.hasOwn(queryFailures, code));
  if ((!success && failureCode) || isFailure(query.status) || isFailure(answer.status)) return { answer, status: 'service_failed', failureCode: failureCode || 'query_failed', retry: true };
  const status = success ? (answer.status === 'answered_with_limitations' || answer.gaps.length ? 'answered_with_limitations' : 'answered') : answer.status || query.status;
  return { answer, status, retry: false };
}

export function formatElapsed(value) {
  const ms = milliseconds(value);
  if (ms === null) return '';
  if (ms < 60000) return `${(ms / 1000).toFixed(1).replace(/\.0$/, '')} 秒`;
  return `${Math.floor(ms / 60000)} 分 ${Math.floor(ms % 60000 / 1000)} 秒`;
}

export function formatTime(ms) {
  if (milliseconds(ms) === null) return '--:--';
  const seconds = Math.floor(Number(ms) / 1000);
  const parts = [Math.floor(seconds / 60) % 60, seconds % 60];
  if (seconds >= 3600) parts.unshift(Math.floor(seconds / 3600));
  return parts.map(part => String(part).padStart(2, '0')).join(':');
}

export function formatSpan(start, end) {
  const startMs = milliseconds(start);
  const endMs = milliseconds(end);
  if (startMs === null) return '--:--';
  const interval = endMs !== null && endMs > startMs;
  const precise = interval ? endMs - startMs < 1000 : startMs % 1000 !== 0;
  const label = value => formatTime(value) + (precise ? `.${String(Math.floor(value % 1000)).padStart(3, '0')}` : '');
  return interval ? `${label(startMs)} – ${label(endMs)}` : label(startMs);
}

export function progressValue(value) {
  if (milliseconds(value) === null) return null;
  const number = Number(value);
  return Math.min(100, Math.max(0, number <= 1 ? number * 100 : number));
}

export function readableError(value) {
  const code = resultCode(value);
  if (code === 'video_busy') return '视频正在分析或回答问题，请等待任务结束或取消任务后再删除。';
  if (code === 'video_not_found') return '视频已删除或不存在，请刷新视频库。';
  if (code === 'index_not_ready') return '视频分析尚未完成，请等待分析就绪后提问';
  if (Object.hasOwn(queryFailures, code)) return queryFailureMessage(code);
  return text(value) || text(value?.message ?? value?.detail ?? value?.code) || '处理失败，请重试';
}

export function providerRows(providers) {
  const rows = Array.isArray(providers) ? providers.map((value, index) => [text(value.service) || text(value.name) || text(value.id) || `服务 ${index + 1}`, value]) : Object.entries(providers || {});
  return rows.map(([name, value]) => {
    const status = typeof value === 'boolean' ? (value ? 'healthy' : 'unavailable') : typeof value === 'string' ? value : text(value?.status) || (value?.healthy === true || value?.ok === true ? 'healthy' : value?.healthy === false || value?.ok === false ? 'unavailable' : 'unknown');
    const details = [];
    if (status === 'configured') details.push('已配置，尚未检测可用性');
    for (const [key, label] of [['catalog_status', '模型目录'], ['handshake_status', '协议握手'], ['inference_status', '推理调用']]) {
      if (value?.[key]) {
        const checked = ['available', 'unavailable', 'unchecked', 'not_configured'].includes(value[key]) ? value[key] : 'unknown';
        details.push(`${label}：${statusLabel(checked)}`);
      }
    }
    if (value?.error_code) details.push(({ model_not_found: '未找到配置的模型', timeout: '连接超时', http_error: '服务请求失败', transport_error: '连接失败', invalid_configuration: '配置异常', invalid_response: '服务响应异常', milvus_connection_failed: '检索服务连接失败', local_vector_database_unavailable: '本地向量数据库不可用' })[value.error_code] || '检测失败');
    return { name: name === 'sqlite_vec' ? '本地向量数据库' : name, status, detail: details.join('；') };
  });
}
