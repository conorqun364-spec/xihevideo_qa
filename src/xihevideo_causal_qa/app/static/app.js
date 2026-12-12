import { ApiClient } from './api.js?v=20261108-delete';
import { text, items, normalizeVideo, normalizeEvidence, formatTime, milliseconds, isPending, isFailure, isCancelled, hasPendingAnalysis, canAskQuestion, canDeleteVideo, statusLabel, readableError } from './model.js?v=20261108-delete';
import { node, icon, initIcons, tone, renderVideos, renderEvidence, renderJobs, renderQueries, renderQuestionControls, renderProviders, iconButton } from './views.js';

const $ = id => document.getElementById(id);
const state = {
  videos: [], jobs: [], evidence: [], queries: [], selected: '', video: null, status: null,
  loading: true, detailLoading: false, libraryError: '', jobsError: '', evidenceError: '', historyError: '',
  locked: false, sessionKnown: false, disposed: false, busy: new Set(), drafts: new Map(),
  queryBusy: false, pollErrors: {}, files: [], uploading: false, uploadController: null,
  selectionController: null, refreshPromise: null, timer: null, toastTimer: null, failures: 0,
  mediaId: '', pendingSeek: null, viewVersion: 0, lastEvidence: '', lastQueries: '', mutationVersion: 0,
  healthPromise: null, healthRequested: false, healthError: '', healthVersion: 0,
  deleteTarget: null, deleting: false,
};

const api = new ApiClient({ onUnauthorized: requireLogin });
initIcons();

function showError(id, message) {
  $(id).textContent = message;
  $(id).hidden = !message;
}

function toast(message) {
  clearTimeout(state.toastTimer);
  $('toast').textContent = message;
  $('toast').hidden = false;
  state.toastTimer = setTimeout(() => { $('toast').hidden = true; }, 5000);
}

function showDialog(id) { if (!$(id).open && !state.disposed) $(id).showModal(); }
function hideDialog(id) { if ($(id).open) $(id).close(); }
function message(error) { return readableError(error); }
function ignored(error) { return error?.name === 'AbortError' || error?.status === 401 || state.disposed; }

function requireLogin() {
  if (state.disposed) return;
  state.locked = true;
  state.healthRequested = false;
  state.healthVersion += 1;
  state.healthError = '';
  state.status = null;
  renderHealth();
  clearTimeout(state.timer);
  $('player').pause();
  $('player').removeAttribute('src');
  $('player').load();
  state.mediaId = '';
  showError('connection-banner', '需要登录后继续');
  hideDialog('provider-dialog');
  hideDialog('upload-dialog');
  hideDialog('delete-dialog');
  showDialog('login-dialog');
  updateControls();
}

function switchView(view) {
  document.querySelector('.shell').dataset.view = view;
  for (const button of document.querySelectorAll('.mobile-nav button')) button.setAttribute('aria-pressed', String(button.dataset.view === view));
}

function updateControls() {
  const available = Boolean(state.video && !state.locked && !state.deleting);
  const pending = hasPendingAnalysis(state.jobs, state.selected);
  const retry = isFailure(state.video?.status) || isCancelled(state.video?.status);
  $('analyze').disabled = !available || pending || state.busy.has(`analyze:${state.selected}`);
  $('analyze').querySelector('span').textContent = pending ? '分析中' : retry ? '重试分析' : '开始分析';
  renderQuestionControls($('question'), $('ask-submit'), $('question-hint'), state.video, { locked: state.locked, busy: state.queryBusy || state.deleting });
  const removable = canDeleteVideo(state.video, state.jobs, state.queries);
  $('delete-video').disabled = !available || !removable || state.queryBusy || state.busy.has('analyze:' + state.selected);
  $('delete-video').title = !state.video ? '请先选择视频' : removable ? '删除当前视频' : '请等待分析或问答任务结束后再删除';
  $('delete-confirm').disabled = state.deleting || state.locked;
  $('delete-confirm').textContent = state.deleting ? '正在删除…' : '确认删除';
  $('delete-cancel').disabled = $('delete-close').disabled = state.deleting;
  $('session-button').setAttribute('aria-label', state.sessionKnown && !state.locked ? '退出登录' : '登录工作区');
  $('session-button').title = state.sessionKnown && !state.locked ? '退出登录' : '登录工作区';
  $('session-button').replaceChildren(icon(state.sessionKnown && !state.locked ? 'log-out' : 'log-in'));
}

function renderLibrary() {
  const search = $('video-search').value.toLocaleLowerCase().trim();
  const filter = $('video-filter').value;
  const videos = state.videos.filter(video => video.name.toLocaleLowerCase().includes(search) && (filter === 'all' || (filter === 'ready' && ['ready', 'completed', 'succeeded'].includes(video.status)) || (filter === 'pending' && isPending(video.status)) || (filter === 'failed' && (isFailure(video.status) || isCancelled(video.status)))));
  $('video-count').textContent = state.videos.length;
  $('filtered-count').textContent = search || filter !== 'all' ? `${videos.length} 项` : '';
  renderVideos($('video-list'), videos, state.selected, { loading: state.loading, error: state.libraryError, total: state.videos.length });
}

function renderHealth() {
  const status = state.status && { ...state.status, checking: Boolean(state.healthPromise || state.status.checking), check_error: state.healthError || state.status.check_error };
  const summary = status?.checking ? 'checking' : status?.status;
  $('health-label').textContent = status ? statusLabel(summary) : '未连接';
  $('health-dot').className = `status-dot ${status ? tone(summary) : 'bad'}`;
  const storage = typeof status?.storage === 'string' ? status.storage : status?.storage?.status;
  $('storage-label').textContent = storage ? `存储 · ${statusLabel(storage)}` : '存储状态未知';
  $('storage-dot').className = `status-dot ${tone(storage)}`;
  renderProviders($('provider-list'), $('system-status'), status);
}

function checkHealth() {
  if (state.disposed || state.locked) return Promise.resolve();
  if (state.healthPromise) return state.healthPromise;
  state.healthRequested = true;
  state.healthError = '';
  state.healthVersion += 1;
  state.healthPromise = api.checkStatus().then(status => {
    if (!state.disposed && !state.locked) state.status = status;
  }).catch(error => {
    if (!ignored(error) && ![404, 405].includes(error.status)) state.healthError = 'health_check_failed';
  }).finally(() => {
    state.healthVersion += 1;
    state.healthPromise = null;
    if (!state.disposed) { renderHealth(); schedule(); }
  });
  renderHealth();
  return state.healthPromise;
}

function mediaDuration() {
  return Number.isFinite($('player').duration) && $('player').duration > 0 ? $('player').duration * 1000 : state.video?.duration_ms;
}

function renderEvidenceView(force = false) {
  const filter = $('evidence-filter').value;
  const modalities = { visual: ['visual', 'video', 'frame', 'image', 'vlm'], audio: ['audio', 'speech', 'asr'], text: ['text', 'ocr'] };
  const evidence = state.evidence.filter(item => filter === 'all' || modalities[filter]?.includes(item.modality));
  const duration = mediaDuration();
  const key = JSON.stringify([evidence, duration, state.evidenceError, state.detailLoading, state.selected]);
  if (!force && key === state.lastEvidence) return;
  state.lastEvidence = key;
  $('evidence-count').textContent = state.evidence.length;
  $('timeline-duration').textContent = formatTime(duration);
  renderEvidence($('evidence-list'), $('timeline-track'), evidence, duration, { error: state.evidenceError, loading: state.detailLoading, selected: state.selected });
  updatePlayback();
}

function renderQuestionView(force = false) {
  const ready = canAskQuestion(state.video, state.locked);
  const key = JSON.stringify([state.queries, state.evidence, state.selected, state.detailLoading, state.historyError, state.pollErrors, state.queryBusy, ready]);
  if (!force && key === state.lastQueries) return;
  state.lastQueries = key;
  const list = $('query-list');
  const atEnd = list.scrollHeight - list.scrollTop - list.clientHeight < 50;
  const position = list.scrollTop;
  $('query-count').textContent = state.queries.length;
  renderQueries(list, state.queries, state.evidence, state.selected, { loading: state.detailLoading, error: state.historyError, pollErrors: state.pollErrors, busy: state.queryBusy, ready });
  list.scrollTop = atEnd ? list.scrollHeight : position;
}

function renderJobView() {
  const jobs = state.selected ? state.jobs.filter(job => text(job.video_id) === state.selected) : state.jobs;
  $('job-count').textContent = jobs.length;
  const active = state.jobs.filter(job => isPending(job.status)).length;
  $('active-jobs').textContent = active ? `${active} 项进行中` : '';
  renderJobs($('job-list'), jobs, state.videos, state.busy, state.jobsError);
  updateControls();
}

function renderVideo() {
  const video = state.video;
  $('video-title').textContent = video?.name || '尚未选择视频';
  const metadata = video?.metadata || {};
  $('video-metadata').textContent = [formatTime(video?.duration_ms), metadata.width && metadata.height ? `${metadata.width} × ${metadata.height}` : '', text(metadata.format ?? metadata.codec)].filter(Boolean).join(' · ');
  $('video-state').textContent = video ? statusLabel(video.status) : '未选择';
  $('video-state').className = `status-badge ${tone(video?.status)}`;
  $('player').hidden = !video;
  $('player-empty').hidden = Boolean(video);
  $('player-stage').classList.toggle('empty-stage', !video);
  if (video && !state.locked && state.mediaId !== video.id) {
    state.mediaId = video.id;
    $('player').src = `/api/videos/${encodeURIComponent(video.id)}/media`;
    if (video.thumbnail_url) $('player').poster = video.thumbnail_url;
    else $('player').removeAttribute('poster');
    $('media-error').textContent = '';
    $('player').load();
  } else if (!video && state.mediaId) {
    $('player').pause();
    $('player').removeAttribute('src');
    $('player').removeAttribute('poster');
    $('player').load();
    state.mediaId = '';
  }
  updatePlayback();
  updateControls();
}

function updatePlayback() {
  const time = $('player').currentTime * 1000;
  const duration = mediaDuration();
  $('playback-time').textContent = `${formatTime(time)} / ${formatTime(duration)}`;
  const cursor = $('timeline-cursor');
  cursor.hidden = !(duration > 0 && state.video);
  if (!cursor.hidden) cursor.style.left = `${Math.max(0, Math.min(99.8, time / duration * 100))}%`;
  for (const element of document.querySelectorAll('#evidence-list [data-evidence], #timeline-track [data-evidence]')) {
    const evidence = state.evidence.find(item => item.id === element.dataset.evidence);
    const active = evidence?.start_ms !== null && time >= evidence?.start_ms && time <= (evidence?.end_ms ?? evidence?.start_ms + 1000);
    element.classList.toggle('active', Boolean(active));
    element.setAttribute('aria-pressed', String(Boolean(active)));
  }
}

function seek(start) {
  const value = milliseconds(start);
  if (value === null || !state.video || state.locked) return;
  switchView('workspace');
  const duration = mediaDuration();
  state.pendingSeek = Math.max(0, Math.min(value, duration > 0 ? duration : value)) / 1000;
  applySeek();
}

function applySeek() {
  if (state.pendingSeek === null || $('player').readyState < 1) return;
  try {
    $('player').currentTime = state.pendingSeek;
    state.pendingSeek = null;
    updatePlayback();
  } catch { $('media-error').textContent = '暂时无法定位视频'; }
}

function sortQueries(queries) {
  return [...queries].sort((a, b) => (new Date(a.created_at).valueOf() || 0) - (new Date(b.created_at).valueOf() || 0));
}

async function loadVideo(id, reset = false) {
  state.selectionController?.abort();
  const controller = new AbortController();
  state.selectionController = controller;
  const version = ++state.viewVersion;
  if (reset) {
    state.drafts.set(state.selected, $('question').value);
    state.selected = id;
    state.video = state.videos.find(video => video.id === id) || null;
    state.evidence = [];
    state.queries = [];
    state.evidenceError = '';
    state.historyError = '';
    state.pollErrors = {};
    state.pendingSeek = null;
    $('question').value = state.drafts.get(id) || '';
    showError('question-error', '');
    showError('detail-error', '');
    $('evidence-filter').value = 'all';
    renderLibrary();
    renderVideo();
    renderJobView();
  }
  if (!id || state.locked) return;
  state.detailLoading = true;
  renderEvidenceView();
  renderQuestionView();
  const knownQueries = new Set(state.queries.map(query => text(query.id)));
  const results = await Promise.allSettled([api.video(id, { signal: controller.signal }), api.evidence(id, { signal: controller.signal }), api.history(id, { signal: controller.signal })]);
  if (controller.signal.aborted || state.disposed || state.locked || version !== state.viewVersion) return;
  state.detailLoading = false;
  const [detail, evidence, history] = results;
  if (detail.status === 'fulfilled') {
    state.video = normalizeVideo(detail.value);
    showError('detail-error', '');
  } else if (!ignored(detail.reason)) showError('detail-error', message(detail.reason));
  if (evidence.status === 'fulfilled') {
    state.evidence = items(evidence.value).map(normalizeEvidence).sort((a, b) => (a.start_ms ?? Infinity) - (b.start_ms ?? Infinity));
    state.evidenceError = '';
  } else if (!ignored(evidence.reason)) state.evidenceError = message(evidence.reason);
  if (history.status === 'fulfilled') {
    const incoming = items(history.value);
    const createdMeanwhile = state.queries.filter(query => !knownQueries.has(text(query.id)) && !incoming.some(item => text(item.id) === text(query.id)));
    state.queries = sortQueries([...incoming, ...createdMeanwhile]);
    state.historyError = '';
  } else if (!ignored(history.reason)) state.historyError = message(history.reason);
  renderVideo();
  renderEvidenceView();
  renderQuestionView();
}

async function pollQueries() {
  const selected = state.selected;
  const version = state.viewVersion;
  const pending = state.queries.filter(query => isPending(query.status));
  const results = await Promise.allSettled(pending.map(query => api.query(text(query.id))));
  if (selected !== state.selected || version !== state.viewVersion || state.locked || state.disposed) return;
  results.forEach((result, index) => {
    const id = text(pending[index].id);
    if (result.status === 'fulfilled') {
      state.queries = state.queries.map(query => text(query.id) === id ? result.value : query);
      delete state.pollErrors[id];
    } else if (!ignored(result.reason)) state.pollErrors[id] = `${message(result.reason)}，稍后重新连接`;
  });
  renderQuestionView();
}

function schedule() {
  clearTimeout(state.timer);
  if (state.disposed || state.locked || document.hidden) return;
  const active = state.healthPromise || state.status?.checking || state.jobs.some(job => isPending(job.status)) || state.queries.some(query => isPending(query.status));
  const delay = state.failures ? Math.min(30000, 4000 * 2 ** Math.min(state.failures - 1, 3)) : active ? 2000 : 8000;
  state.timer = setTimeout(() => refresh(), delay);
}

function refresh() {
  if (state.disposed) return Promise.resolve();
  if (state.refreshPromise) return state.refreshPromise;
  clearTimeout(state.timer);
  state.refreshPromise = (async () => {
    const selection = state.selected;
    const mutationVersion = state.mutationVersion;
    const healthVersion = state.healthVersion;
    const results = await Promise.allSettled([api.status(), api.videos(), api.jobs()]);
    if (state.disposed) return;
    const [status, videos, jobs] = results;
    if (healthVersion === state.healthVersion && !state.healthPromise) {
      if (status.status === 'fulfilled') state.status = status.value;
      else state.status = null;
    }
    renderHealth();
    state.loading = false;
    if (state.locked) { renderLibrary(); return; }
    if (!state.healthRequested && status.status === 'fulfilled' && !status.value.authentication_required) checkHealth();
    if (mutationVersion !== state.mutationVersion) return;
    if (videos.status === 'fulfilled') {
      state.videos = items(videos.value).map(normalizeVideo).filter(video => video.id);
      state.libraryError = '';
    } else if (!ignored(videos.reason)) state.libraryError = message(videos.reason);
    if (jobs.status === 'fulfilled') { state.jobs = items(jobs.value); state.jobsError = ''; }
    else if (!ignored(jobs.reason)) state.jobsError = message(jobs.reason);
    const failed = results.find(result => result.status === 'rejected' && !ignored(result.reason));
    state.failures = failed ? state.failures + 1 : 0;
    showError('connection-banner', failed ? `${message(failed.reason)} · 正在尝试重新连接` : '');
    renderLibrary();
    renderJobView();
    if (videos.status === 'fulfilled' && selection === state.selected) {
      if (!state.selected || !state.videos.some(video => video.id === state.selected)) {
        if (state.videos.length) await loadVideo(state.videos[0].id, true);
        else {
          state.selectionController?.abort();
          state.viewVersion += 1;
          state.selected = ''; state.video = null; state.evidence = []; state.queries = [];
          state.detailLoading = false; state.evidenceError = ''; state.historyError = '';
          renderVideo(); renderEvidenceView(); renderQuestionView();
        }
      } else await loadVideo(state.selected);
    }
    if (!state.locked) await pollQueries();
  })().catch(error => {
    if (!ignored(error)) showError('connection-banner', message(error));
  }).finally(() => {
    state.refreshPromise = null;
    updateControls();
    schedule();
  });
  return state.refreshPromise;
}

function openDelete() {
  if (state.locked || state.deleting || state.queryBusy || !canDeleteVideo(state.video, state.jobs, state.queries)) return;
  state.deleteTarget = { id: state.video.id, name: state.video.name };
  $('delete-video-name').textContent = state.deleteTarget.name;
  showError('delete-error', '');
  updateControls();
  showDialog('delete-dialog');
}

async function deleteVideo(event) {
  event.preventDefault();
  const target = state.deleteTarget;
  if (!target || state.deleting || state.locked) return;
  state.deleting = true;
  state.mutationVersion += 1;
  updateControls();
  showError('delete-error', '');
  try {
    await api.deleteVideo(target.id);
    state.mutationVersion += 1;
    state.videos = state.videos.filter(video => video.id !== target.id);
    state.jobs = state.jobs.filter(job => text(job.video_id) !== target.id);
    state.drafts.delete(target.id);
    hideDialog('delete-dialog');
    if (state.selected === target.id) {
      state.selectionController?.abort();
      state.viewVersion += 1;
      state.selected = ''; state.video = null; state.evidence = []; state.queries = [];
      state.detailLoading = false; state.evidenceError = ''; state.historyError = '';
      state.pendingSeek = null; state.pollErrors = {};
      $('question').value = '';
      showError('question-error', ''); showError('detail-error', '');
      renderVideo(); renderEvidenceView(true); renderQuestionView(true);
      if (state.videos.length) await loadVideo(state.videos[0].id, true);
    }
    renderLibrary(); renderJobView();
    toast('已从工作区删除视频');
  } catch (error) {
    if (!ignored(error)) showError('delete-error', error?.code === 'video_busy'
      ? '视频正在分析或回答问题，请等待任务结束或取消任务后再删除。' : message(error));
  } finally {
    state.deleting = false;
    if (!$('delete-dialog').open) state.deleteTarget = null;
    updateControls(); schedule();
  }
}

async function analyze(id) {
  if (state.deleting) return;
  if (!id || state.locked || state.busy.has(`analyze:${id}`)) return;
  state.busy.add(`analyze:${id}`);
  renderJobView();
  try {
    const job = await api.analyze(id);
    state.mutationVersion += 1;
    state.jobs = [job, ...state.jobs.filter(item => text(item.id) !== text(job.id))];
    renderJobView();
    schedule();
  } catch (error) { if (!ignored(error)) toast(message(error)); }
  finally { state.busy.delete(`analyze:${id}`); renderJobView(); }
}

async function cancel(id) {
  if (state.busy.has(`cancel:${id}`)) return;
  state.busy.add(`cancel:${id}`);
  renderJobView();
  try {
    const job = await api.cancel(id);
    state.mutationVersion += 1;
    if (job?.id) state.jobs = state.jobs.map(item => text(item.id) === id ? job : item);
    else await refresh();
    renderJobView();
    schedule();
  } catch (error) { if (!ignored(error)) toast(message(error)); }
  finally { state.busy.delete(`cancel:${id}`); renderJobView(); }
}

async function ask(question, clearDraft = true) {
  if (state.deleting) return;
  if (!question.trim() || !state.selected || !canAskQuestion(state.video, state.locked) || state.queryBusy) return;
  const id = state.selected;
  state.queryBusy = true;
  showError('question-error', '');
  updateControls();
  try {
    const query = await api.ask(id, question.trim());
    if (clearDraft && state.drafts.get(id)?.trim() === question.trim()) state.drafts.delete(id);
    if (id === state.selected) {
      state.queries = [...state.queries.filter(item => text(item.id) !== text(query.id)), query];
      state.historyError = '';
      if (clearDraft && $('question').value.trim() === question.trim()) $('question').value = '';
      renderQuestionView();
      $('query-list').scrollTop = $('query-list').scrollHeight;
    }
    schedule();
  } catch (error) {
    if (!ignored(error)) {
      if (id === state.selected) showError('question-error', message(error));
      else toast(message(error));
    }
  } finally { state.queryBusy = false; updateControls(); renderQuestionView(); }
}

function renderUpload() {
  $('upload-file-list').replaceChildren(...state.files.map((file, index) => {
    const row = node('div', 'upload-file');
    const remove = iconButton('x', `移除 ${file.name}`, 'remove-file', String(index));
    remove.disabled = state.uploading;
    row.append(icon('file-video'), node('span', 'upload-file-name', file.name), node('span', 'muted', `${(file.size / 1024 / 1024).toFixed(1)} MB`), remove);
    return row;
  }));
  $('upload-progress').hidden = !state.uploading;
  $('upload-files').disabled = state.uploading;
  $('upload-submit').disabled = state.uploading || !state.files.length;
  $('upload-submit').querySelector('span').textContent = state.uploading ? '上传中…' : '开始上传';
  $('upload-cancel').textContent = state.uploading ? '取消上传' : '取消';
}

function addFiles(files) {
  if (state.uploading) return;
  const valid = [];
  const rejected = [];
  for (const file of files) {
    if ((!file.type.startsWith('video/') && !/\.(mp4|m4v|mov|mkv|avi|webm|mpeg|mpg|ts|mts|m2ts|ogg|ogv)$/i.test(file.name)) || !file.size) rejected.push(file.name);
    else if (!state.files.some(item => item.name === file.name && item.size === file.size && item.lastModified === file.lastModified)) valid.push(file);
  }
  state.files.push(...valid);
  showError('upload-error', rejected.length ? `无法上传：${rejected.join('、')}` : '');
  renderUpload();
}

function openUpload() {
  if (state.locked) { showDialog('login-dialog'); return; }
  showError('upload-error', '');
  renderUpload();
  showDialog('upload-dialog');
}

function closeUpload() {
  state.uploadController?.abort();
  hideDialog('upload-dialog');
}

async function upload(event) {
  event.preventDefault();
  if (state.uploading || !state.files.length) return;
  state.uploading = true;
  state.uploadController = new AbortController();
  renderUpload();
  showError('upload-error', '');
  try {
    const response = await api.upload(state.files, { signal: state.uploadController.signal });
    const uploaded = items(response).map(normalizeVideo).filter(video => video.id);
    if (!uploaded.length) throw new Error('服务未返回视频记录，请刷新视频库后核对');
    state.mutationVersion += 1;
    state.files = [];
    $('upload-files').value = '';
    hideDialog('upload-dialog');
    state.videos = [...uploaded, ...state.videos.filter(video => !uploaded.some(item => item.id === video.id))];
    state.loading = false;
    state.libraryError = '';
    switchView('workspace');
    await loadVideo(uploaded[0].id, true);
    renderLibrary();
    toast(`已上传 ${uploaded.length} 个视频`);
    await refresh();
  } catch (error) {
    if (error?.name === 'AbortError' && !state.disposed) toast('上传已中止，请刷新视频库核对已接收的文件');
    else if (!ignored(error)) showError('upload-error', message(error));
  } finally {
    state.uploading = false;
    state.uploadController = null;
    renderUpload();
  }
}

async function login(event) {
  event.preventDefault();
  const token = $('token').value.trim();
  if (!token || $('login-submit').disabled) return;
  $('login-submit').disabled = true;
  showError('login-error', '');
  try {
    await api.login(token);
    $('token').value = '';
    state.locked = false;
    state.sessionKnown = true;
    hideDialog('login-dialog');
    showError('connection-banner', '');
    // Let the unauthorized refresh settle before starting authenticated requests.
    if (state.refreshPromise) await state.refreshPromise;
    await refresh();
  } catch (error) { if (error?.name !== 'AbortError') showError('login-error', message(error)); }
  finally { $('login-submit').disabled = false; updateControls(); }
}

async function sessionAction() {
  if (!state.sessionKnown || state.locked) { showDialog('login-dialog'); return; }
  try {
    await api.logout();
    api.abortAll();
    state.sessionKnown = false;
    state.videos = []; state.jobs = []; state.video = null; state.evidence = []; state.queries = [];
    state.drafts.clear(); state.selected = ''; $('question').value = '';
    requireLogin();
    renderLibrary(); renderVideo(); renderEvidenceView(); renderQuestionView(); renderJobView();
  } catch (error) { if (!ignored(error)) toast(message(error)); }
}

$('video-search').addEventListener('input', renderLibrary);
$('video-filter').addEventListener('change', renderLibrary);
$('evidence-filter').addEventListener('change', () => renderEvidenceView(true));
$('video-list').addEventListener('click', event => {
  const button = event.target.closest('button[data-id]');
  if (!button) return;
  switchView('workspace');
  if (button.dataset.id !== state.selected) loadVideo(button.dataset.id, true).catch(error => { if (!ignored(error)) toast(message(error)); });
});
document.querySelector('.mobile-nav').addEventListener('click', event => {
  const button = event.target.closest('button[data-view]');
  if (button) switchView(button.dataset.view);
});
document.addEventListener('click', event => {
  const target = event.target.closest('button[data-seek]');
  if (target && !target.disabled) seek(target.dataset.seek);
});
$('job-list').addEventListener('click', event => {
  const target = event.target.closest('button[data-action]');
  if (!target || target.disabled) return;
  if (target.dataset.action === 'cancel') cancel(target.dataset.id);
  if (target.dataset.action === 'analyze') analyze(target.dataset.id);
});
$('query-list').addEventListener('click', event => {
  const target = event.target.closest('button[data-action="retry-query"]');
  const query = state.queries.find(query => text(query.id) === target?.dataset.id);
  if (query) ask(text(query.question), false);
});
$('analyze').addEventListener('click', () => analyze(state.selected));
$('delete-video').addEventListener('click', openDelete);
$('delete-form').addEventListener('submit', deleteVideo);
for (const id of ['delete-close', 'delete-cancel']) $(id).addEventListener('click', () => {
  if (!state.deleting) hideDialog('delete-dialog');
});
$('delete-dialog').addEventListener('cancel', event => { if (state.deleting) event.preventDefault(); });
$('delete-dialog').addEventListener('close', () => { if (!state.deleting) state.deleteTarget = null; });
$('question').addEventListener('input', () => { state.drafts.set(state.selected, $('question').value); updateControls(); });
$('question-form').addEventListener('submit', event => { event.preventDefault(); ask($('question').value); });
$('refresh').addEventListener('click', async () => {
  if (state.locked) { showDialog('login-dialog'); return; }
  $('refresh').disabled = true;
  if ($('player').error) state.mediaId = '';
  try {
    checkHealth();
    if (!state.locked) {
      if (state.refreshPromise) await state.refreshPromise;
      await refresh();
    }
  } finally {
    $('refresh').disabled = false;
  }
});
$('provider-open').addEventListener('click', () => { showDialog('provider-dialog'); checkHealth(); });
$('provider-close').addEventListener('click', () => hideDialog('provider-dialog'));
$('session-button').addEventListener('click', sessionAction);
$('login-form').addEventListener('submit', login);
$('login-close').addEventListener('click', () => hideDialog('login-dialog'));
$('login-dialog').addEventListener('close', () => { $('token').value = ''; });
$('upload-open').addEventListener('click', openUpload);
$('empty-upload').addEventListener('click', openUpload);
$('upload-close').addEventListener('click', closeUpload);
$('upload-cancel').addEventListener('click', closeUpload);
$('upload-dialog').addEventListener('cancel', () => state.uploadController?.abort());
$('upload-form').addEventListener('submit', upload);
$('upload-files').addEventListener('change', event => addFiles(event.target.files));
$('upload-file-list').addEventListener('click', event => {
  const target = event.target.closest('button[data-action="remove-file"]');
  if (target && !state.uploading) { state.files.splice(Number(target.dataset.id), 1); $('upload-files').value = ''; renderUpload(); }
});
for (const name of ['dragenter', 'dragover']) $('dropzone').addEventListener(name, event => { event.preventDefault(); if (!state.uploading) $('dropzone').classList.add('dragging'); });
$('dropzone').addEventListener('dragleave', event => { if (!$('dropzone').contains(event.relatedTarget)) $('dropzone').classList.remove('dragging'); });
$('dropzone').addEventListener('drop', event => { event.preventDefault(); $('dropzone').classList.remove('dragging'); addFiles(event.dataTransfer.files); });
$('player').addEventListener('timeupdate', updatePlayback);
$('player').addEventListener('loadedmetadata', () => { renderEvidenceView(true); applySeek(); updatePlayback(); });
$('player').addEventListener('durationchange', updatePlayback);
$('player').addEventListener('error', () => {
  if (state.video && state.mediaId && !state.locked) {
    $('media-error').textContent = '视频无法播放，请检查文件或刷新重试';
    api.video(state.selected).catch(error => { if (!ignored(error)) $('media-error').textContent = message(error); });
  }
});
document.addEventListener('visibilitychange', () => {
  clearTimeout(state.timer);
  if (!document.hidden && !state.disposed && !state.locked) refresh();
});
window.addEventListener('pagehide', () => {
  state.disposed = true;
  clearTimeout(state.timer);
  clearTimeout(state.toastTimer);
  state.selectionController?.abort();
  state.uploadController?.abort();
  api.abortAll();
});
window.addEventListener('pageshow', event => {
  if (event.persisted) { state.disposed = false; refresh(); }
});
renderLibrary(); renderVideo(); renderEvidenceView(); renderQuestionView(); renderJobView();
refresh();
