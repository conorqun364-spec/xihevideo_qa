export class ApiError extends Error {
  constructor(message, status = 0, code = '') {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
  }
}

export class ApiClient {
  constructor({ fetch: transport = globalThis.fetch.bind(globalThis), onUnauthorized = () => {}, timeout = 30000 } = {}) {
    this.fetch = transport;
    this.onUnauthorized = onUnauthorized;
    this.timeout = timeout;
    this.controllers = new Set();
  }

  async request(path, { method = 'GET', json, body, signal, timeout = this.timeout } = {}) {
    const controller = new AbortController();
    this.controllers.add(controller);
    const abort = () => controller.abort(signal.reason);
    if (signal?.aborted) abort();
    else signal?.addEventListener('abort', abort, { once: true });
    const timer = setTimeout(() => controller.abort(new DOMException('请求超时，请重试', 'TimeoutError')), timeout);
    const headers = new Headers({ Accept: 'application/json' });
    if (json !== undefined) {
      headers.set('Content-Type', 'application/json');
      body = JSON.stringify(json);
    }
    try {
      const response = await this.fetch(`/api${path}`, { method, body, headers, credentials: 'same-origin', signal: controller.signal, cache: 'no-store' });
      let data;
      const raw = await response.text();
      try { data = raw ? JSON.parse(raw) : null; } catch { data = null; }
      if (!response.ok) {
        if (response.status === 401 && path !== '/session') this.onUnauthorized();
        throw new ApiError(typeof data?.detail === 'string' ? data.detail : `请求失败 (${response.status})`, response.status, data?.code);
      }
      if (response.status !== 204 && data === null) throw new ApiError('服务返回了无效响应', response.status);
      return data;
    } catch (error) {
      if (controller.signal.aborted) throw controller.signal.reason;
      if (error instanceof ApiError) throw error;
      throw new ApiError('无法连接服务，请检查连接后重试');
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener('abort', abort);
      this.controllers.delete(controller);
    }
  }

  status(options) { return this.request('/status', options); }
  checkStatus() { return this.request('/status/check', { method: 'POST', timeout: 60000 }); }
  videos(options) { return this.request('/videos', options); }
  deleteVideo(id) { return this.request('/videos/' + encodeURIComponent(id), { method: 'DELETE' }); }
  video(id, options) { return this.request(`/videos/${encodeURIComponent(id)}`, options); }
  evidence(id, options) { return this.request(`/videos/${encodeURIComponent(id)}/evidence`, options); }
  jobs(options) { return this.request('/jobs', options); }
  history(id, options) { return this.request(`/videos/${encodeURIComponent(id)}/queries`, options); }
  query(id, options) { return this.request(`/queries/${encodeURIComponent(id)}`, options); }
  analyze(id) { return this.request(`/videos/${encodeURIComponent(id)}/analyze`, { method: 'POST' }); }
  cancel(id) { return this.request(`/jobs/${encodeURIComponent(id)}/cancel`, { method: 'POST' }); }
  ask(id, question) { return this.request(`/videos/${encodeURIComponent(id)}/queries`, { method: 'POST', json: { question } }); }
  login(token) { return this.request('/session', { method: 'POST', json: { token } }); }
  logout() { return this.request('/session', { method: 'DELETE' }); }
  upload(files, options = {}) {
    const body = new FormData();
    for (const file of files) body.append('files', file, file.name);
    return this.request('/videos', { ...options, method: 'POST', body, timeout: 600000 });
  }
  abortAll() {
    for (const controller of this.controllers) controller.abort(new DOMException('请求已取消', 'AbortError'));
    this.controllers.clear();
  }
}
