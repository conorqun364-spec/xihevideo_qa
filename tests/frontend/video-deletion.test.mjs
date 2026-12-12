import test from 'node:test';
import assert from 'node:assert/strict';
import { ApiClient } from '../../src/xihevideo_causal_qa/app/static/api.js';
import * as model from '../../src/xihevideo_causal_qa/app/static/model.js';

test('video removal uses encoded scoped DELETE and accepts 204', async()=>{
  let seen;
  const api=new ApiClient({fetch:async(url,options)=>{seen={url,options};return new Response(null,{status:204});}});
  assert.equal(await api.deleteVideo('video / one'),null);
  assert.equal(seen.url,'/api/videos/video%20%2F%20one');
  assert.equal(seen.options.method,'DELETE');
});

test('delete control blocks active analysis and questions, but allows failed or uploaded videos',()=>{
  const video={id:'v1',status:'ready'};
  assert.equal(model.canDeleteVideo(video,[],[]),true);
  for(const kind of ['analysis','query']) for(const status of ['pending','running'])
    assert.equal(model.canDeleteVideo(video,[{video_id:'v1',kind,status}],[]),false);
  assert.equal(model.canDeleteVideo(video,[],[{status:'pending'}]),false);
  assert.equal(model.canDeleteVideo({...video,status:'failed'},[],[]),true);
  assert.equal(model.canDeleteVideo({...video,status:'uploaded'},[],[]),true);
  assert.equal(model.canDeleteVideo(video,[{video_id:'other',status:'running'}],[]),true);
  assert.equal(model.canDeleteVideo(null,[],[]),false);
});
