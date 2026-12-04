/* Batch selection is separate from the current playback and never submits on selection. */
(function(){
  'use strict';
  const sidebar=document.querySelector('.library');if(!sidebar)return;
  const preparedSourceOnly=document.body?.hasAttribute?.('data-ego-workbench')===true;
  const make=(tag,cls,text)=>{const x=document.createElement(tag);if(cls)x.className=cls;if(text!==undefined)x.textContent=text;return x;};
  const BATCH_PREVIEW_LIMIT=10;
  const storageKey='human-pilot.batch-selection.v1',activeKey='human-pilot.active-batch.v1',lastKey='human-pilot.last-batch.v1';let chosen=new Set(),batchId=null,poll=null,submitting=false,workflowSummary=null,workflowStatus=null,workflowProgress=null,workflowStart=null,workflowRefresh=null,workflowCancel=null,workflowUpdate=null;
  let acrossRecordings=false;
  let downloadViews=[],downloadBusy=false;const downloadResults=new Map(),downloadMessages=new Map();
  try{const saved=JSON.parse(localStorage.getItem(storageKey)||'[]');if(Array.isArray(saved))chosen=new Set(saved.filter(x=>typeof x==='string'&&x.length<=128&&!/^ace0[1-8]-/.test(x)).slice(0,256));}catch{}
  const supported=['object_v5_posterior','object_v5_forward','object_generic_contact_motion','human_emf','robot_direction','robot_topo','robot_topo_emf'];
  const panel=make('details','batch-controls'),summary=make('summary',null,'批量操作');panel.appendChild(summary);
  const selectButtons=make('div','batch-buttons'),selectAll=make('button','small','全选当前显示'),clear=make('button','small','清空选择');selectAll.type=clear.type='button';selectButtons.append(selectAll,clear);panel.appendChild(selectButtons);
  const help=make('p','batch-help',preparedSourceOnly?'批量仅包含当前录制的已准备片段。':'按录制来源批量选择。ACE截取短片仅供方法比较，不进入完整操作计算。');panel.appendChild(help);
  const modelLabel=make('label',null,'批量目标物体模型'),model=make('select');model.id='batchObjectProfile';
  for(const [id,label] of [['per_clip','使用各片段已保存的模型'],['white_cup_2','白杯2 · 要求各片段已保存匹配模型'],['white_cup_1','白杯1 · 要求各片段已保存匹配模型']]){const o=make('option',null,label);o.value=id;model.appendChild(o);}model.value='per_clip';modelLabel.appendChild(model);panel.appendChild(modelLabel);
  panel.appendChild(make('p','batch-help','指定模型不会覆盖各片段自己的目标点或模型；不匹配的片段显示需要单独设置。'));
  const trackLabel=make('label',null,'机械手使用的物体追踪'),track=make('select');track.id='batchRetargetTrack';
  for(const [id,label] of [['object_v5_posterior','v5 · 视触联合轨迹'],['object_v5_forward','v5 · 视觉／触觉前向轨迹']]){const o=make('option',null,label);o.value=id;track.appendChild(o);}track.value='object_v5_posterior';trackLabel.appendChild(track);panel.appendChild(trackLabel);
  panel.appendChild(make('p','batch-help','只对机械手方法生效。可同时勾选对应物体追踪和机械手；未勾选物体追踪时，须已有同片段同目标的轨迹。v1 对照尚无合格3D输入，暂不可用于机械手。'));
  const methodTitle=make('label',null,'批量计算方法'),methodBox=make('div','batch-methods');methodBox.id='batchMethods';panel.append(methodTitle,methodBox);
  panel.appendChild(make('p','batch-help','融合方法会复用其内部依赖。'));
  const checks=new Map();for(const id of supported){const label=make('label'),input=make('input');input.type='checkbox';input.value=id;input.setAttribute('aria-label',(window.ReviewModel?.definitions[id]?.label||id));label.append(input,make('span',null,window.ReviewModel?.definitions[id]?.label||id));methodBox.appendChild(label);checks.set(id,input);}
  const methodButtons=make('div','batch-buttons'),copy=make('button','small','使用当前显示方法'),start=make('button','small','开始批量计算'),refresh=make('button','small','刷新进度'),cancel=make('button','small','停止批次');copy.type=start.type=refresh.type=cancel.type='button';refresh.hidden=cancel.hidden=true;methodButtons.append(copy,start,refresh,cancel);panel.appendChild(methodButtons);
  const status=make('div','batch-status','尚未开始批量计算。');status.id='batchStatus';status.setAttribute('role','status');panel.appendChild(status);
  const allButton=document.getElementById('computeAllMethods'),allPanel=document.getElementById('allMethodsJob'),allStatus=document.getElementById('allMethodsStatus'),allProgress=document.getElementById('allMethodsProgress'),allDetails=document.getElementById('allMethodsDetails'),allEntries=document.getElementById('allMethodsEntries'),allSkipped=document.getElementById('allMethodsSkipped'),allRefresh=document.getElementById('allMethodsRefresh'),allCancel=document.getElementById('allMethodsCancel');
  let deferredClipBatch=null;
  let displayedBatch=null;
  function showsCurrentClip(batch){
    const clip=window.REVIEW_UI?.getState?.().clip;
    return !clip||batch.entries?.some(entry=>entry.clip===clip);
  }
  window.addEventListener('review-clip-changing',()=>{
    if(allPanel&&displayedBatch&&!showsCurrentClip(displayedBatch)) allPanel.hidden=true;
  });

  function message(text){status.textContent=text;if(workflowStatus)workflowStatus.textContent=text;if(allPanel){allPanel.hidden=false;allStatus.textContent=text;}}
  function controls(){const busy=submitting||Boolean(batchId);start.disabled=busy;if(workflowStart)workflowStart.disabled=submitting;if(workflowRefresh)workflowRefresh.hidden=workflowCancel.hidden=!batchId;if(allButton)allButton.disabled=busy;refresh.hidden=cancel.hidden=!batchId;if(allRefresh)allRefresh.hidden=allCancel.hidden=!batchId;}
  function batchProgress(data){
    const physical=window.EGO_PIPELINE_UI?.getSourcePhysicsProgress?.(data);
    return physical?physical.percent:Math.max(0,Math.min(100,Number(data.progressPct)||0));
  }
  function setBatchProgress(bar,value){
    bar.hidden=false;
    if(value===null)bar.removeAttribute('value');
    else bar.value=value;
  }
  // Workflow batch view: one header, a time-based progress bar with elapsed / remaining time, one row per item.
  // Between polls the estimate keeps advancing with the clock (rows that report their own progress keep it).
  let workflowData=null,workflowReceived=0,workflowTimer=null;
  const fmtTime=s=>{s=Math.max(0,Math.round(s));const h=Math.floor(s/3600),m=Math.floor(s%3600/60),r=s%60;return h?`${h}:${String(m).padStart(2,'0')}:${String(r).padStart(2,'0')}`:`${m}:${String(r).padStart(2,'0')}`;};
  const STATE_NAMES={queued:'排队',running:'计算中',complete:'完成',complete_with_errors:'完成（含未完成项）',needs_input:'缺少输入',partial:'提前停止',failed:'失败',cancelled:'已取消',interrupted:'已中断'};
  function localEstimate(data,dt){
    // The server's estimate (GPU-shared 02 work counted once), advanced by the time since it arrived.
    const est=data.estimate;if(!est)return null;
    const active=['queued','running'].includes(data.status),total=Math.max(1,Number(est.expectedTotalSeconds)||1);
    const moving=active&&(data.entries||[]).some(x=>x.status==='running'&&x.progressSource!=='waiting_gpu');
    const pct=Math.min(active?99:100,(Number(est.progressPct)||0)+(moving?100*dt/total:0));
    const remaining=Math.max(0,(Number(est.remainingSeconds)||0)-(active?dt:0));
    return {pct,elapsed:(Number(est.elapsedSeconds)||0)+(active?dt:0),remaining,running:Number(est.running)||0,
      over:Boolean(est.overEstimate)||(active&&remaining<=0&&(data.entries||[]).some(x=>x.status==='running'))};
  }
  function entryLabel(e){
    const seg=e.segment?.segmentId||e.clip,node={pipeline_segment_02:'02',pipeline_recording_perception:'03',pipeline_source_physics:'04'}[e.methodId]||e.methodId;
    return [seg,node];
  }
  function paintWorkflow(){
    const data=workflowData;if(!data||!workflowStatus)return;
    const dt=['queued','running'].includes(data.status)?(Date.now()-workflowReceived)/1000:0;
    const est=localEstimate(data,dt),pct=est?est.pct:batchProgress(data);
    setBatchProgress(workflowProgress,pct);
    const entries=data.entries||[];
    const ok=entries.filter(e=>e.status==='complete').length,bad=entries.filter(e=>['failed','needs_input','cancelled'].includes(e.status)).length;
    workflowStatus.replaceChildren();
    const head=make('div','batch-head');
    head.append(make('strong',null,'批次 '+(data.id||'—')),make('span','batch-state',STATE_NAMES[data.status]||data.status),
      make('span',null,`完成 ${ok} · 未完成 ${bad} · 共 ${entries.length} 项`));
    workflowStatus.appendChild(head);
    const eta=make('div','batch-eta');
    // A running item past its estimate: say so instead of a misleading "剩余约 0:01".
    const left=est?.over?' · 已超出预计，仍在计算（预计偏低，按实际为准）':` · 预计剩余约 ${fmtTime(est?.remaining||0)}`;
    eta.textContent=est?`约 ${Math.floor(pct)}% · 已用 ${fmtTime(est.elapsed)}`+(['queued','running'].includes(data.status)?left+(est.running?'（'+est.running+' 项并行）':''):''):`${Math.floor(pct||0)}%`;
    if(data.estimate?.basis)eta.title=data.estimate.basis;
    workflowStatus.appendChild(eta);
    const list=make('ul','batch-items');
    for(const e of entries){
      const [seg,node]=entryLabel(e),li=make('li','batch-item');li.dataset.state=e.status;
      const x=Math.max(1,Number(e.expectedSeconds)||60);
      let f=['complete'].includes(e.status)?1:['failed','needs_input','cancelled'].includes(e.status)?1:0;
      if(e.status==='running'){const elapsed=(Number(e.elapsedSeconds)||0)+dt;f=e.progressSource==='gpu_shared'?null:e.progressSource==='waiting_gpu'?(Number(e.estimatedProgress)||0)/100:Math.max(Math.min(.95,elapsed/x),(Number(e.estimatedProgress)||0)/100);}
      const bar=make('progress');bar.max=100;if(f!==null)bar.value=Math.round(100*f);   // no value: indeterminate (sharing the GPU)
      const waitingGpu=e.status==='running'&&(e.progressSource==='waiting_gpu'||(e.abcCurrentStep||{}).progressPhase==='waiting_for_gpu');
      const time=waitingGpu?'等待 GPU（不计入进度）':e.status==='running'?`已用 ${fmtTime((Number(e.elapsedSeconds)||0)+dt)} / 预计 ${fmtTime(x)}`+(e.progressSource==='gpu_shared'?' · 与其他片段轮流用 GPU':''):e.status==='queued'?`预计 ${fmtTime(x)}`:(e.startedAt&&e.finishedAt?`用时 ${fmtTime(e.finishedAt-e.startedAt)}`:'');
      li.append(make('span','batch-item-name',seg+' · '+node),make('span','batch-item-state',STATE_NAMES[e.status]||e.status),bar,make('span','batch-item-time',time));
      const msg=(e.message||'').replace(/^02 段感知/,'');if(msg)li.appendChild(make('span','batch-item-msg',msg));
      list.appendChild(li);
    }
    workflowStatus.appendChild(list);
  }
  function renderBatch(data,updateWorkflow=true){
    window.EGO_PIPELINE_UI?.observeABCBatch?.(data);
    const percent=batchProgress(data);
    status.textContent=statusText(data,percent);
    if(updateWorkflow&&workflowStatus){
      workflowData=data;workflowReceived=Date.now();paintWorkflow();
      if(workflowTimer)clearInterval(workflowTimer);
      if(['queued','running'].includes(data.status))workflowTimer=setInterval(paintWorkflow,1000);
    }
    if(!allPanel)return;
    displayedBatch=data;
    if(!showsCurrentClip(data)){allPanel.hidden=true;return;}
    allPanel.hidden=false;allStatus.textContent=status.textContent.split('\n')[0];
    setBatchProgress(allProgress,percent);
    allDetails.hidden=false;allEntries.textContent=status.textContent.split('\n').slice(1).join('\n');
  }
  async function showBatch(id,clip){
    if(!/^[a-f0-9]{16}$/.test(id)||submitting)return;
    if(batchId&&batchId!==id){deferredClipBatch={id,clip};return;}
    try{
      const value=await request('/api/batches/'+encodeURIComponent(id));
      if(value.id!==id||window.REVIEW_UI?.getState?.().clip!==clip||!value.entries?.some(e=>e.clip===clip))return;
      renderBatch(value,false);
      if(['queued','running'].includes(value.status)&&!batchId){batchId=id;try{localStorage.setItem(activeKey,id);}catch{}controls();pollStatus();}
    }catch{/* Saved method results remain usable if batch telemetry is absent. */}
  }
  function showDeferredBatch(){const pending=deferredClipBatch;deferredClipBatch=null;if(pending)showBatch(pending.id,pending.clip);}
  sidebar.insertBefore(panel,document.getElementById('search'));
  const rawDownloads=make('div','batch-ego-download');
  const clipTools=preparedSourceOnly?make('details','clip-batch-tools'):null;
  const clipToolsSummary=clipTools?make('summary',null,'批量选择'):null;
  if(clipTools){
    clipTools.append(clipToolsSummary,rawDownloads);
    sidebar.insertBefore(clipTools,document.getElementById('clipList'));
  }else sidebar.insertBefore(rawDownloads,document.getElementById('search'));
  mountEgoDownload(rawDownloads,true);
  function activeSelected(){
    if(preparedSourceOnly){
      if(acrossRecordings)return [...chosen].filter(key=>window.EgoSegmentReference?.(key));
      const indexed=new Set(window.REVIEW_UI?.getPreparedClipIds?.()||[]);
      return [...chosen].filter(key=>indexed.has(key));
    }
    const source=document.getElementById('recordingSource')?.value||'current';
    if(source==='ace')return [];
    return [...chosen].filter(key=>source==='current'?!key.includes(':')&&!/^ace0[1-8]-/.test(key):key.startsWith(source+':'));
  }
  function downloadKey(kind,clips,selection){return JSON.stringify({kind,clips,selection:kind==='episode'?selection:undefined});}
  function refreshDownloads(){
    const clips=activeSelected(),eligible=clips.length>0&&!clips.some(id=>id.includes(':'));
    for(const item of downloadViews){
      const key=downloadKey(item.kind,clips,item.selection?.()),result=downloadResults.get(key);
      item.button.textContent=item.compact?'下载所选 Ego':
        `${item.kind==='ego'?'下载已选对齐 Ego 数据':'下载已选最终产物'}（${clips.length} 段）`;
      item.button.disabled=downloadBusy||!eligible;
      item.status.textContent=downloadBusy?'正在核对并打包…':downloadMessages.get(key)||'';
      item.link.hidden=!result;if(result){item.link.href=result.downloadUrl;item.link.download=result.filename;item.link.textContent=`下载 ZIP · ${result.completedCount}/${clips.length} 段`;}
    }
  }
  function mountEgoDownload(parent,compact=false,kind='ego',selection){
    downloadViews=downloadViews.filter(item=>item.row.isConnected!==false);
    const row=make('div','pipeline-download-action batch-ego-action'),button=make('button','small'),state=make('span'),link=make('a');button.type='button';link.hidden=true;state.setAttribute('role','status');row.append(button,state,link);parent.appendChild(row);downloadViews.push({row,button,status:state,link,compact,kind,selection});
    button.addEventListener('click',async()=>{
      if(downloadBusy)return;const clips=activeSelected();if(!clips.length||clips.some(id=>id.includes(':')))return;
      const selected=kind==='episode'?{...selection?.()}:undefined,key=downloadKey(kind,clips,selected);downloadBusy=true;downloadMessages.delete(key);refreshDownloads();
      try{const segments=clips.map(id=>window.EgoSegmentReference?.(id));const result=await request('/api/downloads',{kind:kind+'_batch',clips,...(segments.every(Boolean)?{segments}:{}),...(selected?{selection:selected}:{})});if(!result.downloadUrl)throw Error('未返回批量下载文件');downloadResults.set(key,result);downloadMessages.set(key,`完成 ${result.completedCount}/${clips.length} 段${result.failedCount?'；缺失原因见包内清单':''}。`);link.href=result.downloadUrl;link.download=result.filename;link.click();}
      catch(error){downloadMessages.set(key,'下载未完成：'+error.message);}finally{downloadBusy=false;refreshDownloads();}
    });
    refreshDownloads();return row;
  }
  function persist(){
    try{localStorage.setItem(storageKey,JSON.stringify([...chosen]));}catch{}
    const count=activeSelected().length;
    summary.textContent='批量操作 · 已选 '+count;
    if(clipToolsSummary)clipToolsSummary.textContent=count?'批量选择 · '+count+' 段':'批量选择';
    if(workflowSummary)workflowSummary.textContent='批量工作流 · 已选 '+count;
    refreshDownloads();
  }
  function sync(){
    persist();
    for(const node of document.querySelectorAll('.batch-clip-checkbox'))node.checked=chosen.has(node.dataset.batchKey);
    const signature=JSON.stringify(activeSelected());
    const scope=document.querySelector('.pipeline-model-scope');
    if(scope&&scope.dataset.selection!==signature){
      scope.dataset.selection=signature;
      scope.dispatchEvent(new Event('targetschange'));
    }
  }
  function decorate(button,key,label){const row=make('div','batch-clip-row'),input=make('input','batch-clip-checkbox');input.type='checkbox';input.dataset.batchKey=key;input.disabled=/^ace0[1-8]-/.test(key);if(input.disabled)input.title='ACE方法比较截取，不是独立完整操作';input.checked=!input.disabled&&chosen.has(key);input.setAttribute('aria-label',`批量选择 ${label}`);input.addEventListener('change',()=>{if(input.disabled)return;if(input.checked){if(chosen.size>=256&&!chosen.has(key)){input.checked=false;status.textContent='单批最多选择256个片段。';return;}chosen.add(key);}else chosen.delete(key);sync();});row.append(input,button);return row;}
  function visibleInputs(){const legacy=document.body.classList.contains('legacy-view-active');const container=document.getElementById(legacy?'legacyClipList':'clipList');return container?[...container.querySelectorAll('.batch-clip-checkbox')].filter(x=>!x.disabled):[];}
  selectAll.addEventListener('click',()=>{for(const input of visibleInputs()){if(chosen.size>=256&&!chosen.has(input.dataset.batchKey))break;chosen.add(input.dataset.batchKey);}sync();});
  clear.addEventListener('click',()=>{chosen.clear();sync();});
  copy.addEventListener('click',()=>{const selected=window.REVIEW_UI?.getState?.().displayed||[];for(const [id,input] of checks)input.checked=selected.includes(id);status.textContent='已复制当前显示的可计算方法；不会启动计算。';});
  async function request(path,body){const c=window.REVIEW_COMPUTE_API;if(!c?.baseUrl||!c?.token)throw Error('本地计算服务未连接。');const options={headers:{Authorization:'Bearer '+c.token},cache:'no-store'};if(body){options.method='POST';options.headers['Content-Type']='application/json';options.body=JSON.stringify(body);}let res;for(let attempt=0;;attempt++){try{res=await fetch(c.baseUrl+path,options);break;}catch(error){if(attempt<3){await new Promise(r=>setTimeout(r,1000*2**attempt));continue;}throw error;}}let data;try{data=await res.json();}catch{throw Error('服务返回了无法读取的状态。');}if(!res.ok){const e=Error(data.error||data.message||`请求失败 ${res.status}`);e.status=res.status;throw e;}return data;}
  function statusText(data,percent=batchProgress(data)){
    const names={queued:'等待',running:'计算中',complete:'完成',complete_with_errors:'完成（含未完成项）',needs_input:'缺少输入',partial:'提前停止',failed:'失败',cancelled:'已取消',interrupted:'已中断'};
    const phases={object_segmentation:'GPU双目分割',object_segmentation_cache:'已核验并复用分割缓存',tracking:'CPU逐帧几何拟合／视觉恢复',global_contact_visual:'CPU全段联合优化',retarget_direction:'方向法动作求解',retarget_topo:'Topo动作求解',mesh_rendering:'机械手渲染',publish_verification:'结果保存',rolling_search:'滚动 CEM 搜索',rolling_replay:'Isaac 连续复跑'};
    const physical=data.pipeline?.stage==='source_physics';
    const trackingNames={source30_object_contact_v6_fused:'V6 · 30 Hz',source30_object_contact_v7:'V7 旧版 · 30 Hz',source30_object_contact_v7_new:'V7 新版 · 30 Hz',source30_object_contact_s1_sam2gd:'S1 SAM2.1 · 30 Hz',source30_object_contact_s2_fpose:'S2 FoundationPose · 30 Hz',source30_object_contact_s12_fused:'S12 融合 · 30 Hz'};
    const tracking=data.pipeline?.stage==='tracking'&&data.entries?.some(entry=>trackingNames[entry.methodId]);
    const running=tracking&&data.entries.filter(entry=>entry.status==='running').length;
    const count=Number(physical?data.processedEntries??data.completedEntries:data.completedEntries)||0;
    const coverage=physical&&window.EGO_PIPELINE_UI?.getSourcePhysicsProgress?.(data)?.kind==='committed_source';
    const progress=physical?(data.pipeline?.selection?.sourceMethod==='source04_abc'?'ABC 预计工作进度 ':coverage?'04 已提交源时段 ':'04 实际物理进度 ')+(percent===null?'待回报':Math.floor(percent*10)/10+'%'):Math.round(percent??0)+'%';
    const head=['批次 '+(data.id||'—'),names[data.status]||data.status||'等待',(physical||tracking?'已处理 ':'')+count+'/'+(Number(data.totalEntries)||0)+' 项',progress];
    if(tracking&&running)head.push(running+' 项正在运行');
    if(tracking&&data.successfulEntries!==count)head.push('成功 '+(data.successfulEntries||0)+' 项');
    const items=Array.isArray(data.entries)?data.entries.map(entry=>{
      const e=window.EGO_PIPELINE_UI?.formatSourceProgressRow?.(entry)||entry;
      const detail=phases[e.progressPhase]||e.message;
      const physicalSteps=e.methodId==='pipeline_source_physics'&&Number.isFinite(e.physicsSteps)&&Number.isFinite(e.physicsTotal)?' · 物理步 '+e.physicsSteps+'/'+e.physicsTotal:'';
      const eta=e.status==='running'&&e.progressPhase==='native_physics'&&Number.isFinite(e.physicsEtaSeconds)&&e.physicsEtaSeconds>0?' · 物理剩余约 '+Math.ceil(e.physicsEtaSeconds)+'秒':'';
      const coverage=Number.isFinite(e.committedSourceS)&&Number.isFinite(e.sourceDurationS)&&e.sourceDurationS>0
        ?' · 已提交源时长 '+e.committedSourceS.toFixed(2)+'/'+e.sourceDurationS.toFixed(2)+' 秒':'';
      const elapsed=Number.isFinite(e.elapsedSeconds)?` · 已用 ${Math.round(e.elapsedSeconds)}秒`:'';
      const sourceMethod=e.sourceMethod||data.pipeline?.selection?.sourceMethod;
      const sourceLabel=e.sourceMethodLabel||window.EGO_PIPELINE_UI?.getSourceMethodLabel?.(sourceMethod)||sourceMethod||'原动作物理还原';
      return `${e.clip} / ${e.methodId==='pipeline_source_physics'?'04 · '+sourceLabel:(trackingNames[e.methodId]||window.ReviewModel?.definitions[e.methodId==='object_contact_v6'?'object_contact_v6_fused':e.methodId]?.label||e.methodId)}${e.retargetTrackId?' ← '+(window.ReviewModel?.definitions[e.retargetTrackId]?.label||e.retargetTrackId):''}：${e.progressPhase==='allocation_blocked'?'未启动':e.statusLabel||names[e.status]||e.status}${detail?' · '+detail:''}${e.frameTotal?' · '+(e.frameCurrent||0)+'/'+e.frameTotal:''}${physicalSteps}${coverage}${eta}${elapsed}`;
    }):[];
    const t=data.taskSummary,task=t?['04 拿放通过 '+t.sourceTaskPassed+'/'+t.total+'（实际执行 '+t.sourceExecuted+'） · 05 拿放通过 '+t.targetTaskPassed+'/'+t.total+'（实际执行 '+t.targetExecuted+'）']:[];
    return [head.join(' · '),...task,...items].join('\n');
  }
  async function pollStatus(){if(!batchId)return;const requestedId=batchId;try{const value=await request('/api/batches/'+encodeURIComponent(requestedId));if(batchId!==requestedId)return;renderBatch(value);if(['complete','complete_with_errors','failed','cancelled','interrupted'].includes(value.status)){batchId=null;try{localStorage.removeItem(activeKey);}catch{}controls();showDeferredBatch();const clip=window.REVIEW_UI?.getState?.().clip;if(value.entries?.some(e=>e.clip===clip&&e.status==='complete')){try{await window.REVIEW_UI?.refreshBatchResults?.(clip);if(value.pipeline?.stage==='source_physics'||value.pipeline?.chainedTargetTask)await window.EGO_PIPELINE_UI?.refreshSourceBatch?.();}catch{allStatus&&(allStatus.textContent+=' · 画面刷新失败，可重新选择片段');}}return;}poll=setTimeout(pollStatus,1200);}catch(error){if(batchId!==requestedId)return;if(error.status===404){batchId=null;try{localStorage.removeItem(activeKey);}catch{}controls();message('服务中找不到此前的批次记录，可重新选择并提交。');showDeferredBatch();}else message('读取批次状态失败，可点击刷新进度：'+error.message);}}
  async function submitBatch(body){
    // Workflow batches may be submitted while another runs (the service queues them); method batches may not.
    if(submitting||(batchId&&!body.pipeline))return;
    submitting=true;controls();message(body.pipeline?`正在提交 ${body.clips.length} 个片段的工作流。`:`正在提交 ${body.clips.length} 个片段 × ${body.methodIds.length} 个方法`);
    if(allProgress){allProgress.hidden=false;allProgress.value=0;allEntries.textContent='';allDetails.hidden=false;}
    try{const result=await request('/api/batches',body);if(!result.id)throw Error('服务未返回批次编号。');batchId=result.id;try{localStorage.setItem(activeKey,batchId);localStorage.setItem(lastKey,batchId);}catch{}renderBatch(result);pollStatus();}catch(error){message('批量计算未启动：'+error.message);}finally{submitting=false;controls();}
  }
  start.addEventListener('click',async()=>{if(submitting||batchId)return;const clips=activeSelected(),methodIds=[...new Set([...checks].filter(([,x])=>x.checked).map(([id])=>id==='object_contact_v6_fused'?'object_contact_v6':id))];if(!clips.length||!methodIds.length){message('请先勾选片段和至少一个批量计算方法。');return;}if(allSkipped)allSkipped.textContent='';return submitBatch({clips,methodIds,objectProfileId:model.value,retargetTrackId:track.value});});
  if(allButton)allButton.addEventListener('click',async()=>{
    if(submitting||batchId)return;
    const current=window.REVIEW_UI?.getAllMethodsContext?.();
    if(!current?.clip||!current.methodIds.length){message('当前片段没有已接入的可计算方法。');return;}
    if(current.busy){message('当前片段正在加载、计算或保存目标，请完成后再计算所有方法。');return;}
    window.REVIEW_UI?.selectComputationTrack?.(current.retargetTrackId);
    allSkipped.textContent=`${current.clip} · 机械手使用 ${window.ReviewModel?.definitions[current.retargetTrackId]?.label||current.retargetTrackId}。`+(current.skipped.length?`\n跳过 ${current.skipped.length} 项（只读或当前配置未接入）：${current.skipped.join('、')}`:'');
    return submitBatch({clips:[current.clip],methodIds:current.methodIds,objectProfileId:'per_clip',retargetTrackId:current.retargetTrackId});
  });
  refresh.addEventListener('click',()=>{if(poll)clearTimeout(poll);pollStatus();});
  async function cancelBatch(){if(!batchId)return;try{const value=await request('/api/batches/'+encodeURIComponent(batchId)+'/cancel',{});renderBatch(value);if(poll)clearTimeout(poll);pollStatus();}catch(error){message('停止批次失败：'+error.message);}}
  cancel.addEventListener('click',cancelBatch);
  if(allCancel)allCancel.addEventListener('click',cancelBatch);
  if(allRefresh)allRefresh.addEventListener('click',()=>{if(poll)clearTimeout(poll);pollStatus();});
  function mountWorkflow(header,library){
    if(!header||!library||workflowSummary)return;
    panel.hidden=true;
    if(clipTools)clipTools.insertBefore(selectButtons,rawDownloads);
    else library.insertBefore(selectButtons,document.getElementById('search'));
    const box=make('details','pipeline-batch-controls');workflowSummary=make('summary',null,'批量工作流');box.appendChild(workflowSummary);
    const content=make('div','pipeline-batch-panel'),targetLabel=make('label',null,'计算到节点'),target=make('select');target.id='batchWorkflowStage';
    const targets=[['input','01 · 片段输入'],['tracking','02 · 物体追踪'],['skeleton','03 · 骨架与手型'],['source_physics','04 · 原动作物理还原'],['retarget','05 · 机器人重定向与实际执行'],['objects','06 · 交互物体'],['scene','07 · 环境与初态'],['improve','08 · 交互泛化'],['output','09 · 导出已有结果']];
    for(const [value,label] of targets){const option=make('option',null,label);option.value=value;target.appendChild(option);}
    const hasTarget=id=>targets.some(([value])=>value===id);
    let observedStage=new URLSearchParams(location.search).get('stage');
    target.value=hasTarget(observedStage)?observedStage:'improve';
    targetLabel.appendChild(target);content.appendChild(targetLabel);
    // Methods of the nodes the batch computes: 02 / 03 / 04, chosen here and kept in the workbench selection.
    const methodRows=make('div','pipeline-batch-methods');content.appendChild(methodRows);
    const PICKERS={tracking:[['tracking','02 物体追踪','tracking']],skeleton:[['skeleton','03 骨架与手型','skeleton']],
      source_physics:[['tracking','02 物体追踪','tracking'],['skeleton','03 骨架与手型','skeleton'],['source_physics','04 原动作物理还原','sourceMethod']]};
    const pickers={};
    // 04 ABC can end after A or B (abcStopAfter); C means the whole chain.
    let abcEnd='C';
    const withEnd=(node,selection)=>node==='source_physics'&&selection?.sourceMethod==='source04_abc'&&abcEnd!=='C'?{...selection,abcStopAfter:abcEnd}:selection;
    function registryOptions(node){
      const r=window.EgoWorkflowMethods;if(!r?.catalog)return [];
      return r.methods(node).filter(([,m])=>!m.legacy&&!m.hidden&&(node==='source_physics'||(m.segRunner&&(m.outputs||[]).some(o=>o==='object30'||o==='hand30'))))
        .map(([id,m])=>[id,m.label+(m.channel==='testing'?' · 测试中':'')+(m.discovered?' · 测试目录':'')]);
    }
    function renderPickers(node,selection){
      const wanted=PICKERS[node]||[];
      methodRows.replaceChildren();
      for(const [regNode,title,key] of wanted){
        const label=make('label',null,title),select=make('select');select.dataset.batchMethod=key;
        const options=registryOptions(regNode);
        for(const [id,text] of options){const o=make('option',null,text);o.value=id;select.appendChild(o);}
        const current=selection?.[key];
        if(current&&!options.some(([id])=>id===current)){const o=make('option',null,current+' · 不能批量计算（旧方法或未声明执行器）');o.value=current;o.disabled=true;select.appendChild(o);}
        select.value=current||'';
        select.onchange=()=>{window.EGO_PIPELINE_UI?.choose?.(key,select.value);update();};
        label.appendChild(select);methodRows.appendChild(label);pickers[key]=select;
      }
      if(node==='source_physics'&&selection?.sourceMethod==='source04_abc'){
        const label=make('label',null,'04 ABC 计算到'),select=make('select');select.dataset.batchMethod='abcStopAfter';
        for(const [v,t] of [['A','只算 A（几何重建）'],['B','A → B'],['C','A → B → C（全部）']]){const o=make('option',null,t);o.value=v;select.appendChild(o);}
        select.value=abcEnd;select.onchange=()=>{abcEnd=select.value;update();};label.appendChild(select);methodRows.appendChild(label);
      }
      methodRows.hidden=!wanted.length;
    }
    const allLabel=make('label','pipeline-batch-all'),all=make('input');all.type='checkbox';all.id='batchWorkflowAll';allLabel.append(all,make('span',null,'08 计算全部已接入方法'));content.appendChild(allLabel);
    // Segments whose result is already current are skipped (「已是最新，跳过」) unless this is ticked.
    const forceLabel=make('label','pipeline-batch-all'),force=make('input');force.type='checkbox';force.id='batchWorkflowForce';forceLabel.append(force,make('span',null,'强制全部重算（默认只算失败、缺失或过期的片段）'));content.appendChild(forceLabel);
    // 2026-12-02: 发到远端 -- 02 / 03 default methods run on idle remote RTX 5090s and come back through the same
    // pointer checks; other nodes in the batch still run here (docs/remote.md).
    const remoteLabel=make('label','pipeline-batch-all'),remote=make('input');remote.type='checkbox';remote.id='batchWorkflowRemote';remoteLabel.append(remote,make('span',null,'发到远端计算（5090 空闲卡；只对 02 / 03 默认方法生效，其他节点仍在本机）'));content.appendChild(remoteLabel);
    const scopeLabel=make('label','pipeline-batch-all'),scope=make('input');scope.type='checkbox';scopeLabel.append(scope,make('span',null,'包含其他录制中已勾选的片段'));scope.onchange=()=>{acrossRecordings=scope.checked;sync();};content.appendChild(scopeLabel);
    const workflowModel=make('label',null,'目标物体模型');workflowModel.appendChild(model);content.appendChild(workflowModel);
    const description=make('p','batch-help','使用当前工作流选择；04按片段复用匹配缓存；默认最多并行 10 个片段，各片段按依赖顺序执行；共享物理引擎可排队。停止后，正在执行的源任务会先结束。各片段使用自己的来源和模型。');content.appendChild(description);
    const preview=make('p','batch-help');content.appendChild(preview);
    const readiness=make('ul','batch-readiness');readiness.setAttribute('aria-label','所选片段能否计算');content.appendChild(readiness);
    let readinessKey='';
    async function checkReadiness(node,selection){
      const clips=activeSelected().slice(0,BATCH_PREVIEW_LIMIT),key=JSON.stringify([node,selection,clips]);
      if(key===readinessKey)return;readinessKey=key;readiness.replaceChildren();
      if(!clips.length)return;
      const label=id=>(document.querySelector(`.batch-clip-checkbox[data-batch-key="${CSS.escape(id)}"]`)?.closest('.batch-clip-row')?.innerText||'').split('\n').map(s=>s.trim()).find(Boolean)||id;
      for(const clip of clips){
        const item=make('li',null,label(clip)+' · 检查中…');readiness.appendChild(item);
        const segment=window.EgoSegmentReference?.(clip);
        request('/api/pipeline/plan',{...(segment&&typeof segment==='object'?{segment}:{segment:clip}),pipeline:{stage:node,methodScope:'selected',selection}})
          .then(plan=>{if(readinessKey!==key)return;const ok=plan.capability==='available'||plan.capability==='configuration'||plan.capability==='export';
            item.textContent=label(clip)+' · '+(ok?'可提交'+((plan.steps||[])[0]?.seg02Methods?'（02 同批：'+plan.steps[0].seg02Methods.join('、')+'）':''):(plan.reason||plan.capability));item.dataset.ready=ok?'yes':'no';})
          .catch(error=>{if(readinessKey===key){item.textContent=label(clip)+' · '+error.message;item.dataset.ready='no';}});
      }
    }
    const buttons=make('div','batch-buttons');workflowStart=make('button','small','开始批量工作流');workflowRefresh=make('button','small','刷新进度');workflowCancel=make('button','small','停止批次');for(const b of [workflowStart,workflowRefresh,workflowCancel])b.type='button';buttons.append(workflowStart,workflowRefresh,workflowCancel);content.appendChild(buttons);
    const scheduleBox=make('details','batch-schedule');scheduleBox.open=true;
    const scheduleTitle=make('summary',null,'当前计算与排期');scheduleBox.appendChild(scheduleTitle);
    const scheduleList=make('div','batch-schedule-list');scheduleBox.appendChild(scheduleList);content.appendChild(scheduleBox);
    const stageNames={tracking:'02',skeleton:'03',source_physics:'04',input:'01',retarget:'05',improve:'08',output:'09',objects:'06',scene:'07'};
    const methodLabel=id=>{const r=window.EgoWorkflowMethods;for(const n of ['tracking','skeleton','source_physics']){const m=r?.entry?.(n,id);if(m)return m.label;}return id;};
    const leaseName=owner=>/^isaac61:/.test(owner||'')?'04 Isaac':/^s4:/.test(owner||'')?'02 '+String(owner).replace(/^s4:[0-9a-f]+-?/,''):/^batch:/.test(owner||'')?'02 '+String(owner).slice(6,22):owner;
    let scheduleBusy=false;
    async function refreshSchedule(){
      // one /api/queue at a time: the 5 s timer must not stack requests while 8796 answers slowly
      if(!box.open||scheduleBusy)return;
      scheduleBusy=true;
      let q;try{q=await request('/api/queue');}catch(error){scheduleBusy=false;const at=new Date().toLocaleTimeString('zh-CN',{hour12:false});let up=null;try{const h=await fetch(window.REVIEW_COMPUTE_API.baseUrl+'/api/health',{cache:'no-store'});up=h.ok;}catch{up=false;}const origin=location.origin;scheduleList.textContent=(up?`计算服务在线，但排期请求被浏览器拦下（${at}，页面地址 ${origin}）：`+error.message+'。请用 http://127.0.0.1:8793/ 打开工作台；仍出现请把这行发给我们。':`计算服务暂时没有响应（${at}，可能正忙或正在重启，会自动重试）：`+error.message);console.error('[batch] /api/queue failed',{at,origin,healthOk:up,error:String(error)});return;}finally{scheduleBusy=false;}
      scheduleList.replaceChildren();
      const batches=q.batches||[];
      scheduleTitle.textContent='当前计算与排期'+(batches.length?' · '+batches.length+' 个批次':' · 空闲');
      if(q.pool&&batches.length)scheduleList.appendChild(make('p','batch-help',`全局并行：${q.pool.runningGroups} 个片段在算 / CPU 槽 ${q.pool.cpuSlots}`+(q.pool.waitingGroups?` · ${q.pool.waitingGroups} 个片段在等`:'')+' · 不同批次、不同片段同时计算；同一片段按提交顺序衔接。'));
      if(!batches.length&&!(q.jobs||[]).length)scheduleList.appendChild(make('p','batch-help','没有正在计算或排队的任务。'));
      for(const b of batches){
        const row=make('div','batch-schedule-row');row.dataset.state=b.status;
        const what=[stageNames[b.stage]||b.stage,...Object.entries(b.methods||{}).map(([k,v])=>k==='abcStopAfter'?'计算到 '+v:methodLabel(v))].join(' · ');
        const est=b.estimate;
        const left=est&&b.status==='running'?(est.overEstimate?' · 已超出预计，仍在计算':' · 剩余约 '+fmtTime(est.remainingSeconds)):'';
        row.appendChild(make('strong',null,(b.status==='running'?'▶ 运行中':'⏸ 等待')+' · 批次 '+b.id));
        row.appendChild(make('span',null,`${what} · ${b.clips} 段`+(b.status==='running'?` · ${Math.floor(b.progressPct||0)}%${left}`:'')));
        for(const r of b.running||[])row.appendChild(make('small',null,`  ${r.segment} · ${stageNames[{pipeline_segment_02:'tracking',pipeline_recording_perception:'skeleton',pipeline_source_physics:'source_physics'}[r.methodId]]||r.methodId} · `+(r.phase==='waiting_for_gpu'||r.progressSource==='waiting_gpu'?'等待 GPU':`已用 ${fmtTime(r.elapsedSeconds||0)} / 计算约 ${fmtTime(r.expectedSeconds||0)}`)+(r.gpuWaitSeconds>=1?` · 等待 GPU ${fmtTime(r.gpuWaitSeconds)}`:'')+(r.poolWaitSeconds>=1?` · 排队 ${fmtTime(r.poolWaitSeconds)}`:'')));
        const waitingGroups=(b.groups||[]).filter(g=>g.state!=='running');
        const why=g=>g.reason==='dependency'?'等同一片段上更早的批次 '+(g.waitingFor||[]).map(w=>w.batch.slice(0,8)+(w.state==='running'?'（计算中）':'（排队）')).join('、'):g.reason==='cpu_slot'?'等 CPU 槽':g.reason==='ram'?'等待内存':g.reason==='method_limit'?'等同方法并发上限（'+(g.waitingFor||[]).map(w=>w.method+' ≤ '+w.maxConcurrent).join('、')+'）':'排队';
        for(const g of waitingGroups.slice(0,6))row.appendChild(make('small',null,`  ${g.segments.join('、')} · ${why(g)} · 已等 ${fmtTime(Date.now()/1000-(g.since||Date.now()/1000))}`));
        if(waitingGroups.length>6)row.appendChild(make('small',null,`  另有 ${waitingGroups.length-6} 个片段在等`));
        else if(!waitingGroups.length&&b.status==='running'&&b.waiting)row.appendChild(make('small',null,`  另有 ${b.waiting} 项按片段内顺序待算`));
        const view=make('button','small','查看');view.type='button';view.onclick=()=>showBatch(b.id);row.appendChild(view);
        scheduleList.appendChild(row);
      }
      for(const j of q.jobs||[])scheduleList.appendChild(make('div','batch-schedule-row',`单片段任务 · ${j.clip} · ${STATE_NAMES[j.status]||j.status}`));
      if(q.gpu)for(const line of gpuLines(q.gpu))scheduleList.appendChild(line);
    }
    setInterval(()=>{void refreshSchedule();},5000);
    // Memory: leases / budget, memory used outside the leases, and every request waiting for the GPU.
    function gpuLines(g){
      const out=[],gb=v=>Number(v||0).toFixed(1);
      const leased=(g.leases||[]).reduce((s,l)=>s+(Number(l.gb)||0),0);
      const ext=g.physicalCheck==='off'?'物理检查已关闭':g.physicalCheck==='failed'||g.externalGb==null?'物理检查不可用':`外部占用 ${gb(g.externalGb)} GB`+(g.physicalStale?'（读数较旧）':'');
      out.push(make('p','batch-help batch-gpu',`显存：租用 ${gb(leased)} / 预算 ${gb(g.budgetGb)} GB · ${ext}`));
      for(const l of g.leases||[])out.push(make('small','batch-gpu-lease',`  ${leaseName(l.owner)} · ${l.stage||''} · ${l.exclusive?'独占':gb(l.gb)+' GB'} · 已用 ${fmtTime(Date.now()/1000-(l.since||Date.now()/1000))}`));
      for(const w of g.waiting||[]){
        const minutes=Math.max(0,Math.floor((Date.now()/1000-(w.since||Date.now()/1000))/60));
        const item=make('small','batch-gpu-waiting',`  等待 GPU：${leaseName(w.owner)} 需要 ${w.exclusive||w.gb==null?'独占':gb(w.gb)+' GB'}`+(w.exclusive&&w.gb!=null?'（独占）':'')+(w.externalGb!=null?`，外部占用 ${gb(w.externalGb)} GB`:'')+`，已等 ${minutes} 分钟`);
        if(w.reason)item.title=w.reason;
        out.push(item);
      }
      return out;
    }
    if(window.BatchClipSelection)window.BatchClipSelection.gpuLines=gpuLines;
    box.addEventListener('toggle',()=>{void refreshSchedule();});
    workflowProgress=make('progress');workflowProgress.max=100;workflowProgress.hidden=true;workflowProgress.setAttribute('aria-label','批量工作流进度');content.appendChild(workflowProgress);
    workflowStatus=make('div','batch-status batch-status-rich');workflowStatus.textContent=status.textContent;workflowStatus.setAttribute('role','status');content.appendChild(workflowStatus);box.appendChild(content);header.appendChild(box);
    function update(){
      const ui=window.EGO_PIPELINE_UI,recipe=ui?.getRecipe?.();
      if(hasTarget(recipe?.stage)&&recipe.stage!==observedStage){
        observedStage=recipe.stage;
        target.value=observedStage;
      }
      const node=target.value,p=ui?.checkBatch?.(node,false)?.selection||recipe?.selection;
      allLabel.hidden=node!=='improve';
      if(!p){preview.textContent='等待工作流读取';return;}
      renderPickers(node,p);
      void checkReadiness(node,withEnd(node,p));
      all.checked=p.improveScope==='all';
      const registryLabel=id=>{const r=window.EgoWorkflowMethods;for(const node of ['tracking','skeleton','source_physics']){const m=r?.entry?.(node,id);if(m)return m.label;}return null;};
      const label=id=>window.ReviewModel?.definitions?.[id]?.label||registryLabel(id)||id;
      const fields={
        input:[],tracking:[p.tracking],skeleton:[p.skeleton],objects:[p.object],scene:[p.sceneSet,p.scene],
        source_physics:[p.tracking,p.skeleton,ui?.getSourceMethodLabel?.(p.sourceMethod)||p.sourceMethod,
          p.engine==='isaac'?'Isaac '+p.isaacVersion:p.engine,p.executionLocation==='local'?'本地':'远程'],
        retarget:[p.tracking,p.skeleton,p.robot,p.retarget],improve:[p.robot,p.retarget,p.improveScope==='all'?'全部方法':p.improve],
        output:[p.output]
      };
      preview.textContent=(fields[node]||[]).filter(Boolean).map(label).join(' · ');
      if(node==='source_physics'&&p.sourceMethod==='source04_abc')preview.textContent+=' · 计算到 '+abcEnd;
    }
    workflowUpdate=update;box.ontoggle=update;target.onchange=update;
    window.addEventListener?.('ego-methods-ready',update);all.onchange=()=>{window.EGO_PIPELINE_UI?.choose?.('improveScope',all.checked?'all':'selected');update();};
    workflowStart.addEventListener('click',async()=>{if(submitting)return;const clips=activeSelected(),ui=window.EGO_PIPELINE_UI,allMethods=target.value==='improve'&&all.checked;if(!clips.length){message('请在01输入中选择录制片段。');return;}const plan=ui?.checkBatch?.(target.value,allMethods);if(!plan){message('工作流尚未读取完成。');return;}if(plan.block){message(plan.block);return;}const segments=clips.map(id=>window.EgoSegmentReference?.(id)||id);
      if(segments.every(ref=>typeof ref==='string'&&ref.includes(':'))){message('所选片段均未登记到计算工作台。');return;}
      const scoped=segments.some(ref=>typeof ref==='object'||ref.includes(':'));
      return submitBatch({clips:segments.map(ref=>ref.clip||ref),...(scoped?{segments}:{}),objectProfileId:model.value,...(force.checked?{force:true}:{}),...(remote.checked?{target:'remote'}:{}),pipeline:{stage:target.value,methodScope:allMethods?'all':'selected',selection:withEnd(target.value,plan.selection)}});});
    workflowRefresh.addEventListener('click',()=>{if(poll)clearTimeout(poll);pollStatus();});workflowCancel.addEventListener('click',cancelBatch);persist();controls();update();
  }
  window.BatchClipSelection={decorate:(button,clip)=>decorate(button,clip.id,clip.display_id||clip.id),decorateLegacy:(button,session,segment)=>decorate(button,session.id+':'+segment.id,session.id+' '+segment.id),getSelected:activeSelected,refresh:sync,showBatch,mountWorkflow,mountEgoDownload,mountSelectedDownload:(parent,kind,selection)=>mountEgoDownload(parent,false,kind,selection),updateWorkflow:()=>workflowUpdate?.()};
  persist();
  // Restoring only reads an existing batch; it never starts or resumes work.
  try{const old=localStorage.getItem(activeKey),last=localStorage.getItem(lastKey);if(old&&/^[a-zA-Z0-9-]{1,80}$/.test(old)){batchId=old;refresh.hidden=cancel.hidden=false;start.disabled=true;const restore=(attempt)=>{if(window.REVIEW_COMPUTE_API?.baseUrl&&window.REVIEW_COMPUTE_API?.token)pollStatus();else if(attempt<20)setTimeout(()=>restore(attempt+1),250);else status.textContent='已有批次记录，但本地服务未连接；可稍后刷新进度。';};restore(0);}else if(last&&/^[a-zA-Z0-9-]{1,80}$/.test(last)){const restoreLast=(attempt)=>{if(window.REVIEW_COMPUTE_API?.baseUrl&&window.REVIEW_COMPUTE_API?.token)request('/api/batches/'+encodeURIComponent(last)).then(value=>{if(!batchId)renderBatch(value);}).catch(()=>{});else if(attempt<20)setTimeout(()=>restoreLast(attempt+1),250);};restoreLast(0);}}catch{}
  controls();
})();
