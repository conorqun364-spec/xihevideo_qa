export const text = value => typeof value === 'string' || typeof value === 'number' ? String(value) : '';
export const items = value => Array.isArray(value?.items) ? value.items : Array.isArray(value) ? value : [];
export const milliseconds = value => value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value)) && Number(value) >= 0 ? Number(value) : null;
export const isPending = status => ['queued', 'pending', 'running', 'processing', 'analyzing', 'cancelling', 'cancel_requested', 'submitted', 'uploading'].includes(status);
export const isFailure = status => ['failed', 'error', 'interrupted'].includes(status);
export const isCancelled = status => ['cancelled', 'canceled'].includes(status);
export const hasPendingAnalysis = (jobs, videoId) => jobs.some(job => job.kind === 'analysis' && text(job.video_id) === text(videoId) && isPending(job.status));

export function stageLabel(stage, status = 'processing') {
  const labels = { starting: '正在启动', queued: '等待处理', preprocessing: '预处理视频', frames: '提取画面', captions: '识别画面内容', transcription: '转写音频', embedding: '生成向量', indexing: '建立索引', publishing: '发布分析结果', querying: '处理问题', retrieval: '检索证据', verification: '核验证据', answering: '生成回答', completed: '已完成', failed: '失败', cancelled: '已取消', interrupted: '已中断' };
  return labels[stage] || (/[\u3400-\u9fff]/.test(text(stage)) ? text(stage) : statusLabel(status));
}

export function gapLabel(gap) {
  const value = text(gap) || text(gap?.description ?? gap?.message ?? gap?.code);
  const labels = {
    coarse_boundary: '时间边界为近似值，无法精确定位',
    coverage_incomplete: '证据尚未覆盖完整视频',
    bounded_frame_sampling: '画面采样有限，部分细节可能未被覆盖',
    bounded_video_summary: '结论仅涵盖已采样的视频片段',
    occurrence_verification_pending: '事件证据尚待核验',
    no_observations: '未获得可用于核验的观测证据',
    localization_unavailable: '事件定位未能完成',
    candidate_unverified: '候选事件尚未通过证据核验',
    index_not_ready: '视频索引尚未就绪',
    no_occurrences: '未找到可核验的事件',
    no_evidence: '未找到相关证据',
    insufficient_evidence: '现有证据不足以得出结论',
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
  const answerStates = { unresolved: '证据不足', answered: '已回答', answered_with_limitations: '有限结论', cached: '已缓存', unchecked: '未检查' };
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
    status: text(envelope.status),
  };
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
  return text(value) || text(value?.message ?? value?.detail ?? value?.code) || '处理失败，请重试';
}

export function providerRows(providers) {
  const rows = Array.isArray(providers) ? providers.map((value, index) => [text(value.service) || text(value.name) || text(value.id) || `服务 ${index + 1}`, value]) : Object.entries(providers || {});
  return rows.map(([name, value]) => ({ name, status: typeof value === 'boolean' ? (value ? 'healthy' : 'unavailable') : typeof value === 'string' ? value : text(value?.status) || (value?.healthy === true || value?.ok === true ? 'healthy' : value?.healthy === false || value?.ok === false ? 'unavailable' : 'unknown'), detail: text(value?.detail ?? value?.error ?? value?.message ?? value?.error_code) }));
}
