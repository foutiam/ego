/* Show the real-exposure projection closest to a source-bound 30 Hz sample.
 * This is a review view, not a newly measured target-time pose. */
(function(global){
  'use strict';
  const bundles = new Map(), images = new Map();
  const finite = x => typeof x === 'number' && Number.isFinite(x);
  const point = p => Array.isArray(p) && p.length === 2 && p.every(finite);
  function safeClip(clip){return typeof clip==='string' && /^[a-z][a-z0-9_-]{0,47}$/.test(clip);}
  function bundlePath(index,clip,kind){
    const path=kind==='object'?index.objectBundleUrl:index.handBundleUrl;
    if(!safeClip(clip)||typeof path!=='string'||!path.startsWith('viewer/computed/'+clip+'/versions/')||path.includes('..')||!path.endsWith('.js'))throw Error('高频画面来源路径无效');
    return path;
  }
  function parseBundle(text){
    const start=text.indexOf(']=');
    if(start<0)throw Error('高频画面数据格式无效');
    const tail=text.slice(start+2),end=/;\s*window\.REVIEW_COMPUTED_CLIPS/.exec(tail);
    if(!end)throw Error('高频画面数据不完整');
    return JSON.parse(tail.slice(0,end.index));
  }
  async function verifiedText(path,expected){
    if(typeof expected!=='string'||!/^[0-9a-f]{64}$/i.test(expected)||!global.crypto?.subtle)throw Error('高频来源无法校验');
    const response=await fetch(new URL(path,document.baseURI),{cache:'no-store'});
    if(!response.ok)throw Error('读取高频画面失败');
    const bytes=await response.arrayBuffer(), digest=await global.crypto.subtle.digest('SHA-256',bytes);
    const actual=Array.from(new Uint8Array(digest),b=>b.toString(16).padStart(2,'0')).join('');
    if(actual!==expected.toLowerCase())throw Error('高频文件校验失败');
    return new TextDecoder().decode(bytes);
  }
  async function getBundle(index,clip,kind){
    const path=bundlePath(index,clip,kind),expected=kind==='object'?index.objectBundleSha256:index.handBundleSha256,key=path+'|'+expected;
    if(!bundles.has(key)){
      const promise=verifiedText(path,expected).then(parseBundle);
      bundles.set(key,promise);promise.catch(()=>bundles.delete(key));
    }
    const data=await bundles.get(key);
    if(data.clip!==clip||data.samplingIdentitySha256!==index.samplingIdentitySha256||!Array.isArray(data.frames))throw Error('高频画面和结果来源不一致');
    return data;
  }
  async function getVerifiedSidecar(index,clip,kind){
    const path=kind==='object'?index.objectSidecarUrl:index.handSidecarUrl;
    const expected=kind==='object'?index.objectSidecarSha256:index.handSidecarSha256;
    if(typeof path!=='string'||!path.startsWith('viewer/computed/'+clip+'/versions/')||path.includes('..')||!path.endsWith('.json'))throw Error('高频结果路径无效');
    const data=JSON.parse(await verifiedText(path,expected));
    if(data.clip!==clip||data.sourceKind!==kind||data.outputHz!==30||data.samplingIdentitySha256!==index.samplingIdentitySha256||!Array.isArray(data.frames))throw Error('高频结果来源不一致');
    return data;
  }
  function imageUrl(frame,clip){
    const path=frame?.cameras?.[0]?.virtualUrl;
    if(typeof path!=='string'||path.includes('..')||path.startsWith('/')||!(path.startsWith('prepared/'+clip+'/')||path.startsWith('images/'+clip+'/')))throw Error('同曝光去鱼眼画面不可用');
    return new URL(path,new URL('viewer/',document.baseURI)).href;
  }
  function getImage(url){
    if(images.has(url))return images.get(url);
    const p=new Promise((resolve,reject)=>{const image=new Image();image.onload=()=>resolve(image);image.onerror=()=>reject(Error('同曝光去鱼眼画面无法读取'));image.src=url;});
    images.set(url,p);p.catch(()=>images.delete(url));
    if(images.size>40)images.delete(images.keys().next().value);
    return p;
  }
  function line(ctx,pts,color){
    if(!Array.isArray(pts))return;
    ctx.beginPath();let active=false;
    for(const p of pts){if(!point(p)){active=false;continue;}if(active)ctx.lineTo(p[0],p[1]);else{ctx.moveTo(p[0],p[1]);active=true;}}
    ctx.strokeStyle=color;ctx.lineWidth=3;ctx.stroke();
  }
  function overlay(ctx,frame,kind){
    const o=frame?.overlays?.[kind==='object'?'object_contact_v6_fused':'human_emf'];
    if(!o?.valid)return false;
    const color=kind==='object'?'#75edc2':'#d7a3ff';
    if(kind==='object'){
      if(!Array.isArray(o.cupLines2d)||!o.cupLines2d.length)return false;
      for(const points of o.cupLines2d)line(ctx,points,color);
    }else{
      if(!Array.isArray(o.handPoints2d)||!Array.isArray(o.handEdges))return false;
      for(const e of o.handEdges)if(Array.isArray(e)&&e.length===2)line(ctx,[o.handPoints2d[e[0]],o.handPoints2d[e[1]]],color);
    }
    return true;
  }
  function selection(sidecar,sample,bundle){
    const left=sample.source_left_index,right=sample.source_right_index;
    if(!Number.isInteger(left)||!Number.isInteger(right)||left<0||right<left||right>=bundle.frames.length)throw Error('帧锚点无效');
    if(Math.abs(Number(bundle.frames[left].time_s)-sample.source_left_time_s)>1e-6||Math.abs(Number(bundle.frames[right].time_s)-sample.source_right_time_s)>1e-6)throw Error('曝光时间与高频来源不一致');
    let i=Math.abs(sample.time_s-sample.source_left_time_s)<=Math.abs(sample.source_right_time_s-sample.time_s)?left:right;
    if(sidecar.sourceKind==='hand'&&sample.nearest_source_candidate){
      const candidate=sample.nearest_source_candidate;
      if(candidate.source_index!==i||Math.abs(Number(candidate.time_s)-Number(bundle.frames[i].time_s))>1e-6)throw Error('手型候选与曝光不一致');
    }
    return i;
  }
  function mount(container,{clip,kind,index,sidecar,getTime}={}){
    if(!container||!safeClip(clip)||!['object','hand'].includes(kind))throw Error('无效的高频预览配置');
    if(sidecar?.clip!==clip||sidecar?.sourceKind!==kind||sidecar?.samplingIdentitySha256!==index?.samplingIdentitySha256)throw Error('高频预览结果来源不一致');
    const canvas=document.createElement('canvas'),caption=document.createElement('p');canvas.width=960;canvas.height=540;
    canvas.style.cssText='display:block;width:100%;max-width:700px;height:auto;border-radius:6px;background:#0b121b';
    canvas.setAttribute('aria-label',kind==='object'?'物体真实曝光投影预览':'手型真实曝光投影预览');
    caption.className='pipeline-settings-note';caption.textContent='正在读取同曝光画面…';container.append(canvas,caption);
    let serial=0,destroyed=false,current=-1;const ctx=canvas.getContext('2d');
    const ready=Promise.all([getBundle(index,clip,kind),getVerifiedSidecar(index,clip,kind)]).then(([data,verified])=>{sidecar=verified;return data;});
    async function setFrame(i){
      i=Number(i);if(!Number.isInteger(i)||i<0||i>=sidecar.frames.length||destroyed)return;
      current=i;const stamp=++serial;
      try{
        const bundle=await ready;if(destroyed||stamp!==serial)return;
        const sample=sidecar.frames[i];if(!sample)throw Error('高频结果帧不可用');
        const j=selection(sidecar,sample,bundle),frame=bundle.frames[j],url=imageUrl(frame,clip),image=await getImage(url);
        if(destroyed||stamp!==serial)return;
        ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(image,0,0,canvas.width,canvas.height);
        const candidateAvailable=kind==='object'?sample.valid:!!sample.nearest_source_candidate;
        const drawn=candidateAvailable&&overlay(ctx,frame,kind);
        const offset=(Number(frame.time_s)-Number(sample.time_s))*1000;
        const label=drawn?(kind==='hand'&&!sample.source_sample_exact?'最近曝光手型候选':'最近曝光节点候选'):'该时刻或最近曝光无可用模型';
        caption.textContent=`${label} · 30 Hz 时间 ${sample.time_s.toFixed(3)} s · 真实曝光 ${Number(frame.time_s).toFixed(3)} s · 曝光−栅格 ${offset.toFixed(1)} ms。画面为同曝光去鱼眼投影；不将最近曝光当作目标时刻实测。`;
      }catch(e){if(!destroyed&&stamp===serial){ctx.clearRect(0,0,canvas.width,canvas.height);caption.textContent=e.message;}}
    }
    void setFrame(0);
    async function seekSourceFrame(i,player){
      const sample=sidecar.frames[Number(i)],bundle=await ready;
      if(!sample||destroyed||typeof player?.seekDevicePair!=='function')return null;
      const frame=bundle.frames[selection(sidecar,sample,bundle)],eyes=frame.cameras;
      if(!Array.isArray(eyes)||eyes.length<2)return null;
      return player.seekDevicePair(eyes[0].deviceNs,eyes[1].deviceNs);
    }
    return {ready,setFrame,seekSourceFrame,destroy(){destroyed=true;serial++;},getFrame(){return current;}};
  }
  async function loadVerified(index,clip,kind){
    const [bundle,sidecar]=await Promise.all([getBundle(index,clip,kind),getVerifiedSidecar(index,clip,kind)]);
    return {bundle:{...bundle,assetBaseUrl:new URL('viewer/',document.baseURI).href},sidecar};
  }
  global.Source30Preview={mount,parseBundle,selection,loadVerified};
})(window);