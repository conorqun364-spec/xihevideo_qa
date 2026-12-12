import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import * as model from '../../src/xihevideo_causal_qa/app/static/model.js';

function deferred() {
  let resolve;
  const promise = new Promise(done => { resolve = done; });
  return { promise, resolve };
}

test('late detail responses cannot restore the last video after refresh observes its deletion', async () => {
  const video = { id: 'v1', name: 'removed.mp4', status: 'ready' };
  const detail = deferred(), evidence = deferred(), history = deferred(), removal = deferred();
  const state = {
    selected: video.id, video, videos: [video], jobs: [], queries: [], evidence: [],
    drafts: new Map(), deleteTarget: { id: video.id }, viewVersion: 0, mutationVersion: 0,
    healthVersion: 0, healthRequested: true, failures: 0, busy: new Set(),
  };
  const elements = new Map();
  const $ = id => {
    if (!elements.has(id)) elements.set(id, { value: '', open: id === 'delete-dialog' });
    return elements.get(id);
  };
  const noop = () => {};
  const context = vm.createContext({
    ...model, state, $, AbortController, clearTimeout, setTimeout, Promise,
    document: { hidden: true },
    api: {
      video: () => detail.promise, evidence: () => evidence.promise, history: () => history.promise,
      deleteVideo: () => removal.promise, status: async () => ({}),
      videos: async () => ({ items: [] }), jobs: async () => ({ items: [] }),
    },
    sortQueries: values => values, ignored: () => false, message: String,
    renderEvidenceView: noop, renderQuestionView: noop, renderVideo: noop, renderLibrary: noop,
    renderJobView: noop, renderHealth: noop, updateControls: noop, showError: noop, toast: noop,
    hideDialog: id => { $(id).open = false; },
  });
  // Execute the real asynchronous state handlers; stub only transport and rendering.
  const source = readFileSync(new URL('../../src/xihevideo_causal_qa/app/static/app.js', import.meta.url), 'utf8');
  const start = source.indexOf('async function loadVideo(');
  const end = source.indexOf('async function analyze(');
  assert.ok(start >= 0 && end > start, 'application state handlers must be present');
  vm.runInContext(source.slice(start, end), context);

  const loading = context.loadVideo(video.id);
  const deleting = context.deleteVideo({ preventDefault() {} });
  // The server has committed deletion, but its DELETE response is still delayed.
  await context.refresh();
  assert.equal(state.selected, '');
  assert.equal(state.video, null);
  removal.resolve(null);
  await deleting;

  // These GET responses were captured before deletion and must now be discarded.
  detail.resolve(video);
  evidence.resolve({ items: [{ id: 'removed-frame', start_ms: 0, end_ms: 100 }] });
  history.resolve({ items: [{ id: 'removed-query', status: 'succeeded' }] });
  await loading;

  assert.equal(state.video, null, 'stale detail must not restore deleted video');
  assert.equal(state.selected, '');
  assert.equal(state.videos.length, 0);
  assert.equal(state.evidence.length, 0, 'stale evidence must remain hidden');
  assert.equal(state.queries.length, 0, 'stale questions must remain hidden');
});
