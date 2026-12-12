import test from 'node:test';
import assert from 'node:assert/strict';
import { Element, document } from './dom-fixture.mjs';
import { renderJobs } from '../../src/xihevideo_causal_qa/app/static/views.js';
import { stageLabel } from '../../src/xihevideo_causal_qa/app/static/model.js';

test('analysis jobs distinguish resource waiting and expose measured durations', () => {
  globalThis.document = document;
  const container = new Element('div');
  renderJobs(container, [{ id: 'j', video_id: 'v', kind: 'analysis', status: 'running',
    stage: 'waiting_resources', progress: .05, diagnostics: { elapsed_ms: 2200,
      stages: [{ name: 'ingestion.captions', total_ms: 1200, count: 1 }] } }], [], new Set(), '');
  assert.equal(stageLabel('waiting_resources'), '等待处理资源');
  assert.match(container.textContent, /等待处理资源/);
  assert.match(container.textContent, /耗时/);
  assert.match(container.textContent, /画面描述/);
});
