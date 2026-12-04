/* 02 node detail: the tracking node's methods grouped by layer (registry fields layer / layerOrder / consumes /
   produces, display only), each with its status from the shared freshness rule. Method IDs and pointer names are
   stable; dispatch still follows segRunner / segDependsOn. Backup before the layer view:
   upstream-perception-methods.js.bak-20261128-layers. Owner: 02. */
(function(global){
  'use strict';
  // Groups: prerequisite layers (always computed, not a choice), selectable trackers, old helpers (folded).
  const LAYERS=[
    ['perception','必算前置 · 第一层 共享感知','每段算一次，所有 02 方法共用（分割、深度、接触）；不可选'],
    ['support','必算前置 · 第二层 桌面支撑','只读第一层，输出 04 读取的支撑面；不可选'],
    ['tracking','可选方法 · 第三层 物体追踪','在上方“物体追踪方法”中选一个；04 读所选方法的轨迹'],
    ['legacy','旧方法对照','不在分层流程里，仅作对照'],
  ];
  // Role from the registry (role field, else derived from layer / mode): prerequisite | selectable | legacy.
  const roleOf=row=>row.role||(row.layer==='perception'||row.layer==='support'?'prerequisite':row.layer==='tracking'||row.mode==='compute'?'selectable':'legacy');
  // Layer of a registry row: the declared layer, else compute -> tracking, auxiliary -> legacy (old helpers).
  const layerOf=row=>row.layer||(row.mode==='auxiliary'?'legacy':row.mode==='compute'?'tracking':null);
  function registered(){
    return (global.EgoWorkflowMethods?.methods('tracking')||[])
      .filter(([,row])=>!row.hidden&&!row.legacy&&layerOf(row))
      .map(([id,row])=>({id,node:'tracking',pointer:row.segPointer||row.pointer,label:row.label,note:row.note||'',
        layer:layerOf(row),role:roleOf(row),order:row.layerOrder??99,channel:row.channel,mode:row.mode,
        consumes:row.consumes||row.inputs||[],produces:row.produces||row.outputs||[],
        depends:row.segDependsOn||[],auxiliary:row.mode==='auxiliary'&&!row.layer&&Boolean(row.pointer)}));
  }
  const definitions=()=>Object.fromEntries(registered().map(m=>[m.id,m]));
  async function request(path,body){
    // The compute service (8796) serves /api/source30, /api/jobs and /api/upstream/status; the separate 30 Hz
    // service (REVIEW_SOURCE30_API, 6806) has no /api/upstream/status (404 on every 02 node view), 2026-11-30.
    const config=global.REVIEW_COMPUTE_API||global.REVIEW_SOURCE30_API;
    if(!config?.baseUrl||!config?.token)throw Error('本机计算服务尚未启动或页面需要刷新');
    const options={headers:{Authorization:'Bearer '+config.token},cache:'no-store'};
    if(body){options.method='POST';options.headers['Content-Type']='application/json';options.body=JSON.stringify(body);}
    const response=await fetch(config.baseUrl+path,options);const value=await response.json();
    if(!response.ok)throw Error(value.error||value.message||'请求失败');return value;
  }
  async function pointer(clip,name){
    if(!name)return null;
    // 2026-12-01 (load time): shared per-clip pointer cache (review.js), refreshed with segment-results after a run
    if(global.EgoSegmentFile)return global.EgoSegmentFile(clip,name);
    try{const r=await fetch(new URL('viewer/computed/'+clip+'/'+name,document.baseURI),{cache:'no-store'});return r.ok?await r.json():null;}catch{return null;}
  }
  function summary(method,row){
    if(!row)return '待计算';
    if(method.id==='scene_camera_smoothing_s3'&&row.stats)return '已保存 · 抖动 '+row.stats.jitterBeforeMmPerExposure2.toFixed(1)+'→'+row.stats.jitterAfterMmPerExposure2.toFixed(1)+' mm';
    return '已保存'+(row.jobId?' · 作业 '+row.jobId:'');
  }
  // The shared freshness verdict (workflow_freshness via /api/workflow/segment-results) for registered segments.
  function freshness(seg){
    if(!seg)return null;
    if(seg.status==='complete')return '当前交付有效';
    if(seg.status==='missing')return '未计算';
    if(seg.status==='rebindable')return '可重新绑定（读到的输入未变，下次运行时直接绑定）';
    return seg.reason||seg.status;
  }
  const listText=(label,items)=>items.length?label+'：'+items.join('、'):'';
  function methodRow(method,clip,revision,statusRequest,segmentRequest){
    const row=document.createElement('div');row.className='upstream-method-row';row.dataset.method=method.id;row.dataset.layer=method.layer;
    row.style.cssText='margin:6px 0;padding:4px 6px;border-radius:6px;background:rgba(127,160,220,.06)';
    const head=document.createElement('div');head.style.cssText='display:flex;align-items:baseline;gap:8px;min-width:0';
    const name=document.createElement('strong');name.textContent=method.label;name.title=method.label+' ('+method.id+')';
    name.style.cssText='flex:1 1 auto;min-width:7em;overflow:hidden;text-overflow:ellipsis;white-space:nowrap';
    const tag=document.createElement('small');tag.textContent=method.channel==='testing'?'测试中':'已发布';tag.style.cssText='opacity:.7;white-space:nowrap';
    const status=document.createElement('span');status.className='upstream-method-status';status.textContent='读取中…';
    status.style.cssText='white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:38%;font-size:.85em;padding:1px 6px;border-radius:8px;background:rgba(127,127,127,.18)';
    head.append(name,tag,status);row.appendChild(head);
    if(method.auxiliary){
      // Old helpers keep their single-method compute button (recording-side source30 job).
      const button=document.createElement('button');button.type='button';button.textContent='计算';
      button.onclick=async()=>{
        button.disabled=true;status.textContent='正在提交';
        try{
          let job=await request('/api/source30',{clip,tracking:method.id,targetRevision:revision||'default'});
          while(['queued','running'].includes(job.status)){
            status.textContent=(job.message||job.status);
            await new Promise(r=>setTimeout(r,2000));
            job=await request('/api/jobs/'+encodeURIComponent(job.id));
          }
          status.textContent=(job.status==='complete'?summary(method,job.result):(job.message||job.status));
        }catch(error){status.textContent=error.message;}
        finally{button.disabled=false;}
      };
      button.style.cssText='margin-left:8px';head.appendChild(button);
    }
    const flow=document.createElement('small');flow.className='upstream-method-flow';flow.style.cssText='display:block;opacity:.8;margin:2px 0';
    flow.textContent=[listText('读',method.consumes),listText('产出',method.produces),listText('先算',method.depends)].filter(Boolean).join(' ｜ ');
    row.appendChild(flow);
    if(method.note){
      const more=document.createElement('details');const sum=document.createElement('summary');sum.textContent='说明';sum.style.cssText='cursor:pointer;opacity:.7;font-size:.85em';
      const note=document.createElement('p');note.textContent=method.note;note.style.cssText='margin:4px 0;font-size:.85em;opacity:.85';
      more.append(sum,note);row.appendChild(more);
    }
    pointer(clip,method.pointer).then(async p=>{
      const current=p&&p.status==='complete'&&p.clip===clip&&(p.targetRevision||'default')===(revision||'default');
      let text=summary(method,current?p:null);
      const seg=(await segmentRequest)?.methods?.find(m=>m.method===method.id);
      if(seg)text=freshness(seg);
      try{const st=await statusRequest;const m=st?.methods?.[method.id];if(m?.stale)text+=' · 上游已变化，需重算（'+m.changed.join('、')+'）';}catch{}
      status.textContent=text;status.title=text;row.dataset.status=seg?.status||(current?'complete':'missing');
      const ok=(seg?.status||(current?'complete':'missing'))==='complete';
      status.style.background=ok?'rgba(107,189,139,.25)':seg?.status==='missing'||!seg&&!current?'rgba(127,127,127,.18)':'rgba(240,180,90,.25)';
      if(seg&&seg.status!=='complete'&&seg.status!=='missing')status.textContent=seg.status==='rebindable'?'可重新绑定':'需重算';
    });
    return row;
  }
  function render(host,node,clip,revision){
    if(!host||!clip||node!=='tracking')return;
    const panel=document.createElement('article');panel.className='pipeline-output-card upstream-perception-methods';
    panel.appendChild(Object.assign(document.createElement('h4'),{textContent:'02 节点内分层'}));
    // Old canonical clips only: a registered seg- segment reads its layers from /api/workflow/segment-results below.
    const statusRequest=/^seg-/.test(clip)?Promise.resolve(null):request('/api/upstream/status?clip='+encodeURIComponent(clip)).catch(()=>null);
    const segmentRequest=/^seg-[0-9a-f]{32}$/.test(clip)
      ?(global.EgoSegmentResults?global.EgoSegmentResults(clip):fetch(new URL('/api/workflow/segment-results?clip='+encodeURIComponent(clip),location.href),{cache:'no-store'}).then(r=>r.ok?r.json():null).catch(()=>null))
      :Promise.resolve(null);
    const methods=registered();
    for(const [key,title,caption] of LAYERS){
      const rows=methods.filter(m=>m.layer===key).sort((a,b)=>a.order-b.order||a.label.localeCompare(b.label));
      if(!rows.length)continue;
      const folded=key==='legacy';
      const section=document.createElement(folded?'details':'section');section.className='upstream-layer';section.dataset.layer=key;
      const head=document.createElement(folded?'summary':'h5');head.textContent=title+(folded?'（'+rows.length+'）':'');
      if(folded)head.style.cssText='cursor:pointer;font-weight:600';
      const sub=document.createElement('small');sub.textContent=caption;sub.style.cssText='display:block;opacity:.75;margin-bottom:6px';
      const accent=key==='tracking'?'rgba(117,237,194,.55)':key==='legacy'?'rgba(127,127,127,.4)':'rgba(127,160,220,.55)';
      section.style.cssText='margin:10px 0 14px;padding-left:8px;border-left:3px solid '+accent;
      section.append(head,sub);
      for(const method of rows)section.appendChild(methodRow(method,clip,revision,statusRequest,segmentRequest));
      panel.appendChild(section);
    }
    host.appendChild(panel);
  }
  global.EgoUpstreamMethods={get methods(){return registered();},definitions,render,layers:LAYERS};
})(window);
