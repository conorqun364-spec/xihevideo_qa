import assert from 'node:assert/strict';
import { pathToFileURL } from 'node:url';
import { previewServer } from './preview-server.mjs';
const {chromium}=await import(pathToFileURL(process.env.PLAYWRIGHT_MODULE).href);
const server=previewServer();
await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
const origin='http://127.0.0.1:'+server.address().port;
const browser=await chromium.launch({channel:'msedge',headless:true});
const page=await browser.newPage({viewport:{width:1440,height:900}});
const errors=[];page.on('pageerror',e=>errors.push(e.message));
let videos=[{id:'v1',name:'删除测试.mp4',status:'ready',duration_ms:1000,metadata:{}},{id:'v2',name:'保留测试.mp4',status:'uploaded',duration_ms:1000,metadata:{}}];
let jobs=[],fail=false,deleteCalls=0;
await page.route('**/api/**',async route=>{
  const req=route.request(),path=new URL(req.url()).pathname;
  const json=(value,status=200)=>route.fulfill({status,contentType:'application/json',body:JSON.stringify(value)});
  if(path.startsWith('/api/status'))return json({status:'unchecked',authentication_required:false,storage:{status:'available'}});
  if(path==='/api/jobs')return json({items:jobs});
  if(path==='/api/videos')return json({items:videos});
  const id=path.split('/')[3],video=videos.find(v=>v.id===id);
  if(req.method()==='DELETE'){
    deleteCalls++;
    if(fail)return json({code:'video_busy',detail:'Busy'},409);
    videos=videos.filter(v=>v.id!==id);jobs=jobs.filter(j=>j.video_id!==id);
    return route.fulfill({status:204});
  }
  if(path.endsWith('/evidence')||path.endsWith('/queries'))return json({items:[]});
  if(video&&path==='/api/videos/'+id)return json(video);
  return route.fulfill({status:404});
});
try{
  await page.goto(origin);await page.waitForFunction(()=>!document.querySelector('#delete-video').disabled);
  await page.locator('#delete-video').click();await page.locator('#delete-dialog').waitFor({state:'visible'});
  assert.equal(await page.locator('#delete-video-name').innerText(),'删除测试.mp4');
  assert.match(await page.locator('#delete-description').innerText(),/不会释放磁盘空间/);
  await page.locator('#delete-cancel').click();assert.equal(deleteCalls,0);
  fail=true;
  await page.locator('#delete-video').click();await page.locator('#delete-confirm').click();
  await page.locator('#delete-error').filter({hasText:'视频正在分析'}).waitFor();
  assert.equal(videos.length,2);assert.equal(await page.locator('#delete-dialog').isVisible(),true);
  fail=false;await page.locator('#delete-confirm').click();
  await page.locator('#video-title').filter({hasText:'保留测试.mp4'}).waitFor();
  assert.equal(await page.locator('#delete-dialog').isVisible(),false);
  assert.equal(await page.locator('.video-item').count(),1);
  jobs=[{id:'j',video_id:'v2',status:'running',kind:'analysis'}];
  await page.locator('#refresh').click();await page.waitForFunction(()=>!document.querySelector('#refresh').disabled);
  assert.equal(await page.locator('#delete-video').isDisabled(),true);
  jobs=[];await page.locator('#refresh').click();await page.waitForFunction(()=>!document.querySelector('#delete-video').disabled);
  for(const width of [320,390,768,1440]){
    await page.setViewportSize({width,height:900});
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false,'overflow at '+width);
  }
  await page.locator('#delete-video').click();await page.locator('#delete-confirm').click();
  await page.locator('#video-title').filter({hasText:'尚未选择视频'}).waitFor();
  assert.equal(await page.locator('#player').getAttribute('src'),null);
  assert.equal(await page.locator('#question').isDisabled(),true);
  assert.equal(await page.locator('#delete-video').isDisabled(),true);
  assert.equal(await page.locator('#evidence-count').innerText(),'0');
  assert.equal(await page.locator('#query-count').innerText(),'0');
  await page.reload();await page.waitForFunction(()=>document.querySelector('#video-count').textContent==='0');
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({cancel:true,busyError:true,success:true,selectRemaining:true,deleteLast:true,reload:true,widths:[320,390,768,1440],errors,deleteCalls}));
}finally{await browser.close();await new Promise(resolve=>server.close(resolve));}
