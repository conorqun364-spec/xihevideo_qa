import { text, formatTime, formatSpan, formatElapsed, isPending, isFailure, isCancelled, hasPendingAnalysis, canAskQuestion, stageLabel, gapLabel, statusLabel, progressValue, readableError, queryPresentation, queryFailureMessage, milliseconds, providerRows } from './model.js';

export function node(tag, className = '', content) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (content !== undefined) element.textContent = text(content);
  return element;
}

export function icon(name) {
  const element = node('i', 'icon');
  element.setAttribute('aria-hidden', 'true');
  if (/^[a-z0-9-]+$/.test(name)) element.style.setProperty('--icon', `url("/static/vendor/${name}.svg")`);
  return element;
}

export function initIcons() {
  for (const element of document.querySelectorAll('[data-icon]')) element.replaceWith(icon(element.dataset.icon));
}

export function tone(status) {
  if (isFailure(status) || ['service_failed', 'unavailable', 'degraded', 'not_configured'].includes(status)) return 'bad';
  if (['unresolved', 'insufficient_evidence', 'abstained', 'index_not_ready'].includes(status)) return 'warning';
  if (isPending(status) || status === 'checking') return 'pending';
  if (['ready', 'healthy', 'ok', 'available', 'success', 'succeeded', 'completed', 'complete', 'answered', 'answered_with_limitations'].includes(status)) return 'good';
  return '';
}

export function badge(status) { return node('span', `status-badge ${tone(status)}`, statusLabel(status)); }

export function empty(container, message, iconName = '') {
  const state = node('div', 'empty-state');
  if (iconName) state.append(icon(iconName));
  state.append(node('p', '', message));
  container.replaceChildren(state);
}

export function iconButton(name, label, action, id) {
  const button = node('button', 'icon-button');
  button.type = 'button';
  button.title = label;
  button.setAttribute('aria-label', label);
  button.dataset.action = action;
  if (id !== undefined) button.dataset.id = id;
  button.append(icon(name));
  return button;
}

function thumbnail(url, className, fallback) {
  const frame = node('span', className);
  if (url) {
    const image = node('img');
    image.alt = '';
    image.loading = 'lazy';
    image.referrerPolicy = 'no-referrer';
    image.src = url;
    image.addEventListener('error', () => {
      frame.replaceChildren(icon(fallback));
      frame.title = '缩略图不可用';
    }, { once: true });
    frame.append(image);
  } else {
    frame.append(icon(fallback));
    frame.title = '暂无缩略图';
  }
  return frame;
}

export function renderVideos(container, videos, selected, { loading, error, total }) {
  container.setAttribute('aria-busy', String(loading));
  if (loading && !videos.length) return empty(container, '正在加载视频…', 'loader-circle');
  if (error) return empty(container, error, 'circle-alert');
  if (!videos.length) return empty(container, total ? '没有匹配的视频' : '视频库为空', 'folder-open');
  container.replaceChildren(...videos.map(video => {
    const button = node('button', 'video-item');
    button.type = 'button';
    button.dataset.id = video.id;
    button.setAttribute('aria-current', String(video.id === selected));
    button.setAttribute('aria-label', video.name);
    button.title = video.name;
    const content = node('span', 'video-item-content');
    const meta = node('span', 'video-item-meta');
    meta.append(node('span', 'mono', formatTime(video.duration_ms)), node('span', `status-dot ${tone(video.status)}`), node('span', '', statusLabel(video.status)));
    content.append(node('span', 'video-item-name', video.name), meta);
    button.append(thumbnail(video.thumbnail_url, 'video-thumb', 'file-video'), content);
    return button;
  }));
}

export function renderEvidence(container, track, evidence, duration, { error, loading, selected }) {
  const cursor = track.querySelector('#timeline-cursor');
  track.replaceChildren(cursor);
  container.setAttribute('aria-busy', String(loading));
  if (loading && !evidence.length) return empty(container, '正在加载证据…', 'loader-circle');
  if (error) return empty(container, error, 'circle-alert');
  if (!evidence.length) return empty(container, selected ? '暂无证据' : '尚未选择视频', 'image');
  container.replaceChildren(...evidence.map(item => {
    const button = node('button', 'evidence-item');
    button.type = 'button';
    button.dataset.evidence = item.id;
    if (item.start_ms !== null) button.dataset.seek = item.start_ms;
    button.disabled = item.start_ms === null;
    const interval = formatSpan(item.start_ms, item.end_ms);
    button.setAttribute('aria-label', `定位证据 ${interval} ${item.description}`);
    button.title = item.description || interval;
    button.append(thumbnail(item.thumbnail_url, 'evidence-image', ['audio', 'asr'].includes(item.modality) ? 'volume-2' : 'image'), node('span', 'evidence-time', interval), node('span', 'evidence-description', item.description || '无描述'), node('span', 'evidence-modality', ({ visual: '画面', video: '画面', frame: '画面', vlm: '画面', audio: '音频', speech: '语音', asr: '语音', text: '文本', ocr: '文本' })[item.modality] || item.modality));
    if (duration > 0 && item.start_ms !== null && item.start_ms <= duration) {
      const marker = node('button', 'timeline-marker');
      marker.type = 'button';
      marker.dataset.evidence = item.id;
      marker.dataset.seek = item.start_ms;
      marker.title = interval;
      marker.setAttribute('aria-label', `跳转到 ${interval}`);
      marker.style.left = `${Math.min(99, item.start_ms / duration * 100)}%`;
      marker.style.width = `${Math.min(100 - item.start_ms / duration * 100, Math.max(0.4, ((item.end_ms ?? item.start_ms) - item.start_ms) / duration * 100))}%`;
      track.append(marker);
    }
    return button;
  }));
}

export function renderJobs(container, jobs, videos, busy, error) {
  if (error) return empty(container, error, 'circle-alert');
  if (!jobs.length) return empty(container, '暂无处理任务');
  container.replaceChildren(...jobs.map(job => {
    const row = node('div', 'job-row');
    const main = node('div');
    const heading = node('div', 'job-heading');
    heading.append(node('span', '', videos.find(video => video.id === text(job.video_id))?.name || '视频'), node('span', 'muted', job.kind === 'query' ? '问答' : job.kind === 'analysis' ? '分析' : '任务'), badge(job.status));
    main.append(heading);
    if (isPending(job.status)) {
      const progress = node('progress');
      progress.max = 100;
      const value = progressValue(job.progress);
      if (value !== null) progress.value = value;
      progress.setAttribute('aria-label', '任务进度');
      const detail = node('div', 'job-detail');
      detail.append(node('span', '', stageLabel(job.stage, job.status)), node('span', 'mono', value === null ? '' : `${Math.round(value)}%`));
      main.append(progress, detail);
    }
    if (job.error) main.append(node('p', 'error-text', readableError(job.error)));
    if (job.kind === 'analysis' && milliseconds(job.diagnostics?.elapsed_ms) !== null) {
      main.append(node('p', 'muted', `耗时 ${formatElapsed(job.diagnostics.elapsed_ms)}`));
      const labels = { 'ingestion.preparation': '准备视频', 'ingestion.waiting_resources': '等待资源',
        'ingestion.preprocessing': '预处理', 'ingestion.captions': '画面描述',
        'ingestion.transcription': '音频转写', 'ingestion.indexing': '向量索引' };
      const stages = Array.isArray(job.diagnostics.stages) ? job.diagnostics.stages : [];
      const parts = stages.filter(stage => Object.hasOwn(labels, stage.name) && milliseconds(stage.total_ms) !== null)
        .map(stage => `${labels[stage.name]} ${formatElapsed(stage.total_ms)}`);
      if (parts.length) main.append(node('p', 'muted', parts.join(' · ')));
    }
    const actions = node('div', 'job-actions');
    if (isPending(job.status)) {
      const cancel = iconButton('x', '取消任务', 'cancel', text(job.id));
      cancel.disabled = busy.has(`cancel:${job.id}`) || ['cancelling', 'cancel_requested'].includes(job.status);
      actions.append(cancel);
    } else if (job.kind === 'analysis' && (isFailure(job.status) || isCancelled(job.status))) {
      const retry = iconButton('refresh-cw', '重试分析', 'analyze', text(job.video_id));
      retry.disabled = busy.has(`analyze:${job.video_id}`) || hasPendingAnalysis(jobs, job.video_id);
      actions.append(retry);
    }
    row.append(main, actions);
    return row;
  }));
}

export function renderQuestionControls(input, submit, hint, video, { locked, busy }) {
  const available = canAskQuestion(video, locked);
  input.disabled = !available;
  submit.disabled = !available || busy || !input.value.trim();
  hint.textContent = locked ? '需要登录' : !video ? '尚未选择视频'
    : !available ? (isFailure(video.status) || isCancelled(video.status) ? '视频分析未完成' : '等待视频分析就绪')
    : busy ? '正在提交…' : '当前视频';
}

export function renderQueries(container, queries, evidence, selected, { loading, error, pollErrors, busy, ready = true }) {
  container.setAttribute('aria-busy', String(loading));
  if (loading && !queries.length) return empty(container, '正在加载问答…', 'loader-circle');
  if (error) return empty(container, error, 'circle-alert');
  if (!queries.length) return empty(container, selected ? '暂无问答记录' : '尚未选择视频', 'message-square');
  container.replaceChildren(...queries.map(query => {
    const article = node('article', 'query-item');
    article.dataset.query = text(query.id);
    const heading = node('div', 'query-heading');
    const date = new Date(query.created_at);
    const presentation = queryPresentation(query);
    const { answer, status } = presentation;
    const failed = status === 'service_failed';
    const notReady = status === 'index_not_ready';
    heading.append(node('span', '', Number.isNaN(date.valueOf()) ? '问题' : date.toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' })), badge(status));
    article.append(heading, node('h3', 'query-question', query.question));
    if (failed) article.append(node('p', 'error-text', queryFailureMessage(presentation.failureCode)));
    else if (notReady) article.append(node('p', 'query-answer muted', readableError('index_not_ready')));
    else if (isPending(query.status)) {
      const pending = node('div', 'query-pending');
      pending.append(icon('clock'), node('span', '', stageLabel(query.diagnostics?.stage ?? query.stage, query.status)));
      article.append(pending);
    } else if (answer.text && !isCancelled(status)) article.append(node('p', 'query-answer', answer.text));
    else if (!isCancelled(status)) article.append(node('p', 'query-answer muted', '暂无可用答案'));
    const elapsed = formatElapsed(query.diagnostics?.elapsed_ms);
    if (elapsed) article.append(node('p', 'query-elapsed mono', `${isPending(query.status) ? '已用时' : '耗时'} ${elapsed}`));
    if (pollErrors[text(query.id)]) article.append(node('p', 'error-text', pollErrors[text(query.id)]));
    if (answer.citations.length) {
      const citations = node('div', 'citations');
      for (const [index, value] of answer.citations.entries()) {
        const citation = typeof value === 'object' && value !== null ? value : { evidence_id: value };
        const evidenceId = text(citation.evidence_id ?? citation.evidence_ref ?? citation.id ?? citation.evidence_refs?.[0]);
        const match = evidence.find(item => item.id === evidenceId);
        const start = milliseconds(citation.start_ms ?? citation.span?.start_ms ?? match?.start_ms);
        const interval = formatSpan(start, citation.end_ms ?? citation.span?.end_ms ?? match?.end_ms);
        const button = node('button', 'citation');
        button.type = 'button';
        button.disabled = start === null || Boolean(citation.video_id && text(citation.video_id) !== selected);
        if (!button.disabled) button.dataset.seek = start;
        button.dataset.evidence = evidenceId;
        button.title = text(citation.claim ?? citation.description) || `证据 ${index + 1}`;
        button.setAttribute('aria-label', `定位证据 ${index + 1} ${interval}`);
        button.append(icon('play'), node('span', '', `${index + 1} · ${interval}`));
        citations.append(button);
      }
      article.append(citations);
    }
    if (answer.gaps.length && !failed && !notReady && !isCancelled(status) && !isPending(status)) {
      const limited = ['answered', 'answered_with_limitations'].includes(status);
      const gaps = node('div', `gaps ${limited ? 'limitations' : 'evidence-gaps'}`);
      const list = node('ul');
      for (const label of new Set(answer.gaps.map(gapLabel))) list.append(node('li', '', label));
      gaps.append(node('strong', '', limited ? '适用范围与精度' : '待补充的证据'), list);
      article.append(gaps);
    }
    if (presentation.retry) {
      const retry = iconButton('refresh-cw', '重试问题', 'retry-query', text(query.id));
      retry.classList.add('query-retry');
      retry.disabled = busy || !ready;
      article.append(retry);
    }
    return article;
  }));
}

export function renderProviders(container, details, status) {
  const providers = providerRows(status?.providers);
  if (!providers.length) empty(container, '暂无服务状态', 'activity');
  else container.replaceChildren(...providers.map(provider => {
    const row = node('div', 'provider-row');
    const info = node('div', 'provider-info');
    info.append(node('span', '', provider.name));
    if (provider.detail) info.append(node('p', 'muted', provider.detail));
    row.append(node('span', `status-dot ${tone(provider.status)}`), info, badge(provider.status));
    return row;
  }));
  details.replaceChildren();
  const checkState = status?.checking ? '检测中' : status?.check_error ? '检测失败，请稍后刷新重试' : status?.live ? '已检测' : '未检测';
  details.append(node('dt', '', '可用性检测'), node('dd', '', checkState));
  for (const [label, value] of [['服务', statusLabel(status?.status)], ['版本', text(status?.version) || '未知'], ['活动任务', status?.active_jobs ?? '未知'], ['存储', statusLabel(typeof status?.storage === 'string' ? status.storage : status?.storage?.status)], ['访问认证', status?.authentication_required === true ? '需要认证' : status?.authentication_required === false ? '无需认证' : '未知']]) {
    details.append(node('dt', '', label), node('dd', '', value));
  }
  details.append(node('dt', '', '检测范围'), node('dd', '', '服务可用性，不代表事件定位或回答准确性。推理调用反映最近一次实际调用结果。'));
}
