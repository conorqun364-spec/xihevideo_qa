import test from 'node:test';
import assert from 'node:assert/strict';
import { Element, document, descendants } from './dom-fixture.mjs';
import { gapLabel, statusLabel } from '../../src/xihevideo_causal_qa/app/static/model.js';
import { renderProviders } from '../../src/xihevideo_causal_qa/app/static/views.js';

test('health labels distinguish configured, unchecked and checking', () => {
  assert.equal(statusLabel('configured'), '已配置');
  assert.equal(statusLabel('unchecked'), '未检测');
  assert.equal(statusLabel('checking'), '检测中');
});

test('temporal source gaps state boundary uncertainty in Chinese', () => {
  assert.equal(gapLabel('first_occurrence_unverified'), '尚未核实更早画面，首次出现边界仍不确定');
  assert.equal(gapLabel('temporal_source_sampling'), '原始视频仅完成有限采样，时间边界仍有不确定性');
  assert.equal(gapLabel('temporal_decode_limit'), '原始视频解码已达本次限额，时间边界核验未完成');
  assert.equal(gapLabel('temporal_source_window_limited'), '原始视频核验仅覆盖所选时间范围');
});

test('provider health separates catalog reachability from observed inference', () => {
  globalThis.document = document;
  const list = new Element('div');
  const details = new Element('dl');
  renderProviders(list, details, { status: 'unchecked', live: true, providers: [
    { service: 'vlm', status: 'unchecked', catalog_status: 'available', inference_status: 'unchecked' },
    { service: 'asr', status: 'unchecked', handshake_status: 'available', inference_status: 'unchecked' },
  ] });
  assert.match(list.textContent, /模型目录：可用/);
  assert.match(list.textContent, /推理调用：未检测/);
  assert.match(list.textContent, /协议握手：可用/);
  assert.match(details.textContent, /不代表事件定位或回答准确性/);
  assert.equal(descendants(list).filter(node => node.className === 'status-badge good').length, 0);
});

test('configured and pending states remain neutral and errors reveal no raw diagnostics', () => {
  globalThis.document = document;
  const list = new Element('div');
  const details = new Element('dl');
  renderProviders(list, details, { status: 'unchecked', checking: true, providers: [
    { service: 'vlm', status: 'configured', error_code: 'private-secret', detail: 'https://private.example' },
  ] });
  assert.match(list.textContent, /已配置/);
  assert.match(list.textContent, /未检测/);
  assert.match(details.textContent, /检测中/);
  assert.doesNotMatch(list.textContent, /private-secret|private.example/);
  assert.equal(descendants(list).filter(node => /status-badge (good|bad)$/.test(node.className)).length, 0);
});

test('local vector health uses its Chinese name and sanitizes failure details', () => {
  globalThis.document = document;
  const list = new Element('div');
  const details = new Element('dl');
  for (const status of ['unchecked', 'available', 'unavailable']) {
    renderProviders(list, details, { status: 'unchecked', providers: [
      { service: 'sqlite_vec', status, path: 'C:/private/vectors.sqlite3',
        detail: 'private-key', ...(status === 'unavailable' ? { error_code: 'local_vector_database_unavailable' } : {}) },
    ] });
    assert.match(list.textContent, /本地向量数据库/);
    assert.match(list.textContent, new RegExp(statusLabel(status)));
    assert.doesNotMatch(list.textContent, /sqlite_vec|Milvus|private|vectors\.sqlite3/);
    if (status === 'unavailable') assert.match(list.textContent, /本地向量数据库不可用/);
  }
});
