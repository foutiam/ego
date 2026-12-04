/* Node workflow over existing source-bound review and execution adapters. */
(function(){
  'use strict';
  const $=id=>document.getElementById(id),data=window.EGO_PIPELINE_DATA||{},api=window.REVIEW_UI;
  if(!api||!document.querySelector('.workspace'))return;
  const releasedStages=new Set(['input','tracking','skeleton','object_model','objects']);
  const stages=[
    {id:'input',title:'片段输入',hint:'已准备的片段 · 双目 · 手套',pos:[25,150]},
    // 1.5 (2026-12-01): the segment's object model (library or Point2Pose reconstruction); 02 reads it (objectModel)
    {id:'object_model',title:'物体模型',hint:'每个片段使用的物体模型 · 06 模型库或片段重建',pos:[20,210]},
    // 01 -> 03 -> 02 -> 04 (2026-11-30): 03 is upstream; 02 reads 03 触觉快速 (contact30). Numbers stay 02 / 03.
    {id:'skeleton',title:'骨架与手型拟合',hint:'手套与腕部观测 · 上游：02 读取 03 触觉快速',pos:[320,20]},
    {id:'tracking',title:'物体追踪候选',hint:'录制物体、环境与初态 · 物体追踪 · 读 03 接触',pos:[320,210]},
    {id:'source_physics',title:'原动作物理还原',hint:'02物体轨迹与03手形汇合',pos:[620,210]},
    {id:'retarget',title:'动作重定向',hint:'04还原动作 → 机器人目标动作',pos:[920,210]},
    {id:'objects',title:'交互物体 · 模型库',hint:'模型库（接收 1.5 重建的模型）· 选择08使用的目标物体',pos:[320,400]},
    {id:'scene',title:'环境与初态',hint:'选择08使用的目标环境与初态',pos:[920,400]},
    {id:'improve',title:'交互泛化',hint:'05目标动作＋06交互物体＋07环境与初态',pos:[1220,210]},
    {id:'output',title:'最终输出',hint:'源还原、重定向或泛化产物',pos:[1520,20]},
  ];
  const edges=[
    ['input','skeleton','hand','录制手部观测'],
    ['input','object_model','object','录制片段与时间段（重建来源）'],['object_model','tracking','object','片段物体模型（objectModel）'],
    ['object_model','objects','object','1.5 重建的模型进入 06 模型库'],
    ['skeleton','tracking','hand','03 触觉快速接触（contact30）'],
    ['tracking','source_physics','object','物体轨迹、录制几何与环境'],['skeleton','source_physics','hand','腕部轨迹与手形'],
    ['source_physics','retarget','trajectory','04 还原的手物交互'],
    ['tracking','retarget','comparison','既有候选支路'],['skeleton','retarget','comparison','既有候选支路'],
    ['retarget','improve','trajectory','机器人目标动作'],
    ['objects','improve','configuration','目标物体'],['scene','improve','configuration','目标环境与初态'],
    ['source_physics','output','result','源还原结果'],['improve','output','result','已执行的泛化结果'],
    ['retarget','output','result','关闭泛化时沿用05实际结果'],['input','output','provenance','对齐Ego数据独立下载'],
  ];
  const dependencyMeaning={sharedInputs:['source_timestamps','camera_scene_registration','source_wrist_pose','recorded_sdk','raw_tactile'],trackingHand:'recorded_sdk_and_common_wrist',selectedSkeletonFeedsTracking:true,selectedTrackingFeedsSkeleton:false,joinAt:'source_physics',sourceObjectAndEnvironmentAt:'tracking',generalizationInputs:['retarget','objects','scene'],objectModelFeeds:['tracking','objects'],scientificOrder:['input','object_model','skeleton','tracking','source_physics','retarget','target_object_and_scene','improve','output'],qualifiedSourceToTargetAdapterConnected:false,preparationWorker:'object_v5_posterior',repairRequiresBaselineSuccess:false,baselineToRepair:'optional_comparison_only',targetGeometryChangesSourceObservations:false,outputInputs:'source_data_or_selected_physical_branch'};
  dependencyMeaning.sourceActualTraceToTargetAdapterConnected=true;
  dependencyMeaning.nativeSceneExecution='native_local_replays_unchanged_stage05_targets_for_interface_validation';
  dependencyMeaning.configurationExecution='native_local_scene_connected_other_object_and_scene_solvers_not_connected';
  const placementMethod='object_event_source_fidelity_stable_tactile_event_placement';
  const placementAlgorithm='source_tactile_placement_dynamics_v4';
  const placementLabel='动力学扶正与放置';
  const abcMethod='source04_abc',abcLabel='ABC · 手物交互重建';
  let abcActiveStage='A';
  let placementVersion='current',placementRun='',placementHistory=null,placementLoading=false;
  const placementVersions=[['current','v4 · 当前计算'],['v2','v2 · 历史回放'],
    ['v3','v3 · 旧兼容分支'],['v4','v4 · 历史回放']];
  const historicalPlacement=()=>prefs.sourceMethod===placementMethod&&placementVersion!=='current';
  function historicalPlacementRows(){return (placementHistory?.runs?.[currentClip]||[]).filter(row=>row.version===placementVersion);}
  function historicalPlacementRow(){const rows=historicalPlacementRows();return rows.find(row=>row.jobID===placementRun)||rows[0];}
  function setPlacementVersion(version){
    placementVersion=version;placementRun='';
    const url=new URL(location.href);url.searchParams.set('placementVersion',version);history.replaceState(null,'',url);
    renderInspector();renderSourcePhysics();bindNodePreview();
  }
  async function loadPlacementHistory(){
    if(placementHistory||placementLoading)return;
    placementLoading=true;
    try{
      const response=await fetch(new URL('../source-physics-20261031/placement-version-index.json',document.baseURI),{cache:'no-store'});
      if(!response.ok)throw Error('历史版本索引暂不可用。');
      const data=await response.json();
      if(data.schema!=='source04-placement-versions-v1')throw Error('历史版本索引格式不匹配。');
      placementHistory=data;
    }catch(e){placementHistory={error:e.message};}
    finally{
      placementLoading=false;
      if(stage==='source_physics'&&historicalPlacement()){renderInspector();renderSourcePhysics();bindNodePreview();}
    }
  }
  const oldABCStages={source04_abc_geometry:'A',source04_abc_force:'B',source04_abc_hand:'C'};
  const abcMethods={
    A:{stage:'A',label:'A · 手物几何与事件重建',process:'联合重建手腕、手指、物体和移动接触区，检查全段净空、连续性与观测偏差。',output:'手物几何路径、接触区域和几何验收'},
    B:{stage:'B',label:'B · 面力与物体动力学还原',process:'从同源合格 A 路径绑定面片，用 Isaac 6.1 执行面力并检查物体运动、支撑交接和相对触觉。',output:'实际物体轨迹、面力与动力学验收'},
    C:{stage:'C',label:'C · 腕指控制与整手物理复现',process:'从同源合格 B 的实际面力轨迹生成腕指目标，用 Isaac 6.1 检查控制、真实触点和整段物理运动。',output:'腕指下发与实测状态、真实接触和整手验收'}
  };
  const abcRows=new Map(),abcLoading=new Set();
  const abcCandidateViews=new Map();
  const geometryMovieCache=new Map();
  function geometryMovie(receipt,original){
    // An archived run can have a new presentation of exactly the same A report.
    const base=new URL(original),sha=receipt?.reportSha256;
    if(!/^[a-f0-9]{64}$/.test(sha||'')||!base.pathname.endsWith('/original-corrected-overlay.mp4')||
       !['http:','https:'].includes(base.protocol))return Promise.resolve(original);
    const trails=new URL('ego-trails-'+sha+'.mp4',base).href;
    if(!geometryMovieCache.has(trails)){
      const resolve=async()=>{
        for(const url of [trails,new URL('ego-plane-'+sha+'.mp4',base).href]){
          const response=await fetch(url,{method:'HEAD'});
          if(response.ok&&response.headers.get('Content-Type')?.startsWith('video/mp4'))return url;
        }
        return original;
      };
      geometryMovieCache.set(trails,resolve().catch(()=>{geometryMovieCache.delete(trails);return original;}));
    }
    return geometryMovieCache.get(trails);
  }
  let abcCandidateFocus=null;
  const validSourceMethod=id=>id===placementMethod||id===abcMethod;
  const sourceMethodOptions=()=>{
    const rows=window.EgoWorkflowMethods?.methods('source_physics')||[];
    return rows.length?rows.filter(([,m])=>m.mode==='compute').map(([id,m])=>[id,m.label]):[[placementMethod,placementLabel],[abcMethod,abcLabel]];
  };
  const rollingAlgorithm='source_rolling_policy_cem_isaac_v1';
  const defaults={executionLocation:'local',augmentationEnabled:false,augmentationVariant:'near-left',tracking:'object_contact_s4_touch_v3',skeleton:'human_emf',robot:'fr3_sharpa_right',retarget:'robot_topo',retargetPreview:'current',sourceMethod:placementMethod,sourceOutput:'actual',physics:'R0',improve:'R0',improveScope:'selected',correctionProfile:'fidelity',proposal:'none',prefixPolicy:'keep_full',referencePolicy:'sparse_anchors',physicsCompare:'selected',layer:'clean',object:'recorded',sceneSet:'deployment',environment:'normal',scene:'WC2-N-01',sceneView:'close',output:'robot_episode',engine:'isaac',isaacVersion:'6.1.0',simulationAuthority:'source04-v1',outputHz:30,seed:26102901,sizeMin:0.8,sizeMax:1.2};
  const referencePolicies=[['sparse_anchors','稀疏锚点＋物理连续求解'],['bounded_completion','有界条件补全 · 旧方法对照'],['observed_only','原始参考 · 缺帧时停止']];
  const referenceNotes={sparse_anchors:'只将已观测锚点用作对齐与事件约束；机器人命令缺口使用有界初始化种子。原手物记录及 missing mask 保持不变，生成的连续轨迹由实际物理计算产生。',bounded_completion:'旧方法对照：先生成带推断标记的有界条件参考，再进行实际物理执行；原始缺失记录仍保留。',observed_only:'只使用原始参考；所需输入有缺口时停止，不生成条件参考。'};
  const v7Pointers={object_contact_v7:'manifest-v7-30hz.json',object_contact_v7_new:'manifest-v7-new-30hz.json',object_contact_s1_sam2gd:'manifest-s1-sam2gd-30hz.json',object_contact_s2_fpose:'manifest-s2-fpose-30hz.json',object_contact_s12_fused:'manifest-s12-fused-30hz.json'};
  const isV7=id=>Object.hasOwn(v7Pointers,id);
  const tracking30Ids=['object_contact_v6_fused',...Object.keys(v7Pointers)];
  // Further 02 30 Hz methods come from the registry: compute rows that output object30 and name a pointer.
  function mergeRegisteredPointers(){
    for(const [id,row] of window.EgoWorkflowMethods?.methods?.('tracking')||[]){
      if(id==='object_contact_v6_fused'||Object.hasOwn(v7Pointers,id)||row.mode!=='compute'||
         !row.outputs?.includes('object30')||!/^[A-Za-z0-9._-]+\.json$/.test(row.pointer||''))continue;
      v7Pointers[id]=row.pointer;tracking30Ids.push(id);
    }
  }
  window.addEventListener?.('ego-methods-ready',mergeRegisteredPointers);
  window.EgoWorkflowMethods?.ready?.then(mergeRegisteredPointers);
  // Registered seg- segments run through /api/batches only; their 02 default is the published layered method.
  const SEGMENT_TRACKING_DEFAULT='object_contact_s4_touch_v3';
  // Default S4 + touch (latest); when this segment has no S4 + touch result but has the vision-only evidence, use that.
  const SEGMENT_TRACKING_FALLBACK='object_evidence_02';
  function savedFor(id){return Boolean((snapshot?.methods||[]).find(m=>m.id===id)?.saved);}
  function registeredClip(){return Boolean(window.EgoSegmentReference?.(currentClip)?.clip?.startsWith('seg-'));}
  function normalizeMethodSelection(input,explicit=input){
    const result={...input};
    if(!result.tracking)result.tracking=defaults.tracking;
    // A retired (alias) 02 / 03 id from a saved selection or URL resolves to its target method.
    for(const node of ['tracking','skeleton'])if(typeof result[node]==='string')result[node]=window.EgoWorkflowMethods?.canonical?.(node,result[node])??result[node];
    if(registeredClip()&&window.EgoWorkflowMethods?.entry('tracking',result.tracking)?.legacy)result.tracking=SEGMENT_TRACKING_DEFAULT;
    if(registeredClip()&&result.tracking===SEGMENT_TRACKING_DEFAULT&&snapshot&&!savedFor(SEGMENT_TRACKING_DEFAULT)&&savedFor(SEGMENT_TRACKING_FALLBACK))result.tracking=SEGMENT_TRACKING_FALLBACK;
    for(const key of ['physics','improve']){
      const old=result[key];
      if(['R3','C1','R3F','R4'].includes(old))result[key]='contact';
      if(old==='R4'&&!Object.prototype.hasOwnProperty.call(explicit,'correctionProfile'))result.correctionProfile='expanded';
      if(old==='C1')result.referencePolicy='bounded_completion';
      if(old==='world_model'){result[key]='cem';result.proposal='local_proxy';}
    }
    if(explicit.simulationAuthority!=='source04-v1'){result.engine='isaac';result.isaacVersion='6.1.0';}
    result.simulationAuthority='source04-v1';result.outputHz=30;result.sourceOutput='actual';if(Object.hasOwn(oldABCStages,result.sourceMethod))result.sourceMethod=abcMethod;else if(!validSourceMethod(result.sourceMethod))result.sourceMethod=placementMethod;delete result.sourceScene;
    result.physics='R0';return result;
  }
  const storageKey='ego-pipeline-workbench.E.v2';let saved={};
  try{saved=JSON.parse(localStorage.getItem(storageKey)||'{}');}catch{}
  let prefs={...defaults},workflowSelectionLoaded=false,snapshot=null,currentClip=null,lastSignature='',stage='input',message='',view={x:15,y:12,scale:.55},drag=null,physicsKey='',sequenceStops=[],dependencyBatch=null,pollTimer=null,submitting=false,dependencyDetailsOpen=null,dependencyDetailsBatch=null,completionDetailsOpen=null;
  let readingInput=false,inputMessage='';
  let source30Job=null,source30Timer=null,source30Cache={},source30Loading={};
  let source30Status=null,source30StatusPending=false,source30DisplayJob=null;
  let source30OutputEpoch=0,source30OutputKey=null,source30PendingKey=null,source30FailedKey=null;
  const batchKey='ego-pipeline-active-batch.E.v1';
  const positions=Object.fromEntries(stages.map(s=>[s.id,saved.layoutVersion===10&&Array.isArray(saved.positions?.[s.id])&&saved.positions[s.id].length===2&&saved.positions[s.id].every(Number.isFinite)?saved.positions[s.id]:s.pos.slice()]));
  // Fixed node numbers (01..09), independent of the display order.
  const STAGE_NUMBER={input:'01',object_model:'1.5',tracking:'02',skeleton:'03',source_physics:'04',retarget:'05',objects:'06',scene:'07',improve:'08',output:'09'};
  const aliasStage=id=>({'01':'input','1.5':'object_model','015':'object_model','02':'tracking','03':'skeleton','04':'source_physics','05':'retarget','06':'objects','07':'scene','08':'improve','09':'output',physics:'source_physics',generalize:'improve'})[id]||id;
  const requestedStage=aliasStage(new URLSearchParams(location.search).get('stage'));
  if(releasedStages.has(requestedStage))stage=requestedStage;
  else if(releasedStages.has(aliasStage(saved.stage)))stage=aliasStage(saved.stage);
  const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;};
  // Inspector overview (2026-11-30, nodes 01-04): one status line (node · current method · result state · conclusion),
  // the upstream inputs with freshness in plain words, key quality numbers only when the node provides them, then the
  // actions; ids, read / produce lists, notes, pointer files and 来源与配置 fold into 详细信息 / 调试. Method lists,
  // comparison toggles and dependency-layer states live in the method panel (#methodToggles) only.
  const FOLD_UPSTREAM_LAYERS=true;           // 02's layer card (upstream-perception-methods.js) mounts in the debug fold
  const OVERVIEW_STAGES=['input','tracking','skeleton','source_physics'];
  const REGISTRY_NODE={tracking:'tracking',skeleton:'skeleton',source_physics:'source_physics'};
  const segmentResultsCache=new Map();
  let methodChoice=null,overviewQuality=[];
  function segmentResultsFor(clip){
    if(!clip||!registeredClip())return null;
    const reference=window.EgoSegmentReference?.(clip),key=reference?.clip||clip;
    if(segmentResultsCache.has(key))return segmentResultsCache.get(key);
    segmentResultsCache.set(key,null);
    (window.EgoSegmentResults?window.EgoSegmentResults(key):fetch('/api/workflow/segment-results?'+new URLSearchParams({clip:key}),{cache:'no-store'}).then(r=>r.ok?r.json():null))
      .then(value=>{segmentResultsCache.set(key,value);if((window.EgoSegmentReference?.(currentClip)?.clip||currentClip)===key){renderInspector();renderNodes();}}).catch(()=>{});
    return null;
  }
  window.addEventListener?.('review-segment-results',()=>segmentResultsCache.clear());
  const RESULT_TEXT={complete:'已有结果 · 最新',rebindable:'已有结果 · 可重新绑定（无需重算）',stale:'过期，需要重算',missing:'缺失',
    incomplete:'未完成',unreadable:'结果无法读取',no_delivery:'缺 01 交付'};
  // This segment's 07 recording mesh index (manifest-07-mesh.json, ego-07-mesh-index-v1): {modelId, descriptorUrl}
  // (model id from viewer/objects07/<modelId>/<version>/descriptor.json), false when absent, undefined while reading.
  const meshIndexCache=new Map();
  function recordingMeshIndex(clip){
    const key=window.EgoSegmentReference?.(clip)?.clip||clip;if(!key)return false;
    if(meshIndexCache.has(key))return meshIndexCache.get(key);
    meshIndexCache.set(key,undefined);
    fetch(new URL('viewer/computed/'+encodeURIComponent(key)+'/manifest-07-mesh.json',document.baseURI),{cache:'no-store'})
      .then(r=>r.ok?r.json():null)
      .then(row=>{const id=/objects07\/([^/]+)\//.exec(row?.descriptorUrl||'')?.[1];
        meshIndexCache.set(key,row&&row.status!=='failed'&&id?{modelId:id,descriptorUrl:row.descriptorUrl}:false);})
      .catch(()=>meshIndexCache.set(key,false)).finally(()=>{if((window.EgoSegmentReference?.(currentClip)?.clip||currentClip)===key)renderInspector();});
    return undefined;
  }
  // 02 key numbers of a registered segment (GET /api/workflow/segment-metrics -> workflow_02_seg.segment_metrics).
  const segmentMetricsCache=new Map();
  function segmentMetricsFor(clip){
    if(!clip||!registeredClip())return null;
    const key=window.EgoSegmentReference?.(clip)?.clip||clip;
    if(segmentMetricsCache.has(key))return segmentMetricsCache.get(key);
    segmentMetricsCache.set(key,null);
    fetch('/api/workflow/segment-metrics?'+new URLSearchParams({clip:key}),{cache:'no-store'}).then(r=>r.ok?r.json():null)
      .then(value=>{segmentMetricsCache.set(key,value);if((window.EgoSegmentReference?.(currentClip)?.clip||currentClip)===key)renderInspector();}).catch(()=>{});
    return null;
  }
  window.addEventListener?.('review-segment-results',()=>segmentMetricsCache.clear());
  function metricsLines(m){
    if(!m)return [];
    const v3=m.v3||{},touch=m.touch||{},ev=m.evidence||{};
    const num=(x,f)=>x==null?'—':f(x),pct=x=>Math.round(1000*x)/10+'%';
    const rest=ev.restCheckFlagged;
    return [
      '握持段：'+num(v3.holdIntervals,x=>x+' 段')+(v3.holdSeconds==null?'':'（'+v3.holdSeconds.toFixed(1)+' 秒）'),
      '测量覆盖：'+num(v3.measuredFraction,pct),
      '平均置信度：'+num(v3.meanConfidence,x=>x.toFixed(2)),
      '触觉未验证比例：'+num(touch.unverifiedFraction,pct),
      '静置检查标记：'+(rest==null?'—':Array.isArray(rest)?rest.length+' 处':typeof rest==='boolean'?(rest?'有':'无'):String(rest)),
    ];
  }
  function resultOf(results,method){return results?.methods?.find(m=>m.method===method)||null;}
  function methodLabel(node,id){return window.EgoWorkflowMethods?.entry?.(node,id)?.label||sourceLabel(id)||id;}
  // 「02 S4 + 触觉 v3」: the node number once, also when the label already starts with it
  function nodeMethod(node,id){const label=methodLabel(node,id),n=STAGE_NUMBER[node];return label.startsWith(n+' ')?label:n+' '+label;}
  function stateWords(row){return row?(RESULT_TEXT[row.status]||row.status)+(row.reason&&row.status!=='complete'&&row.status!=='missing'?'（'+row.reason+'）':''):'状态未知';}
  // A pointer file name in a message becomes the method it belongs to (「03 EMF 指尖 IK」的结果).
  function humanize(text){
    if(!text)return text;
    const registry=window.EgoWorkflowMethods,owner={};
    for(const node of Object.keys(registry?.catalog?.nodes||{}))for(const [id,row] of registry.methods(node))
      for(const name of [row.segPointer,row.pointer])if(name)owner[name]=[node,id];
    return text.replace(/seg-[0-9a-f]{32}\s*/g,'当前片段').replace(/manifest-[A-Za-z0-9_.-]+\.json/g,name=>owner[name]?'「'+nodeMethod(...owner[name])+'」的结果':'所需的上游结果');
  }
  function upstreamRows(results){
    const rows=[];
    if(!results)return [['上游结果','正在读取…','ok']];
    if(stage==='tracking'||stage==='skeleton')
      rows.push(['01 交付',results?.deliverySha256?'已生成（当前片段）':'缺失 · 请先在 01 整理并交付此片段',results?.deliverySha256?'ok':'missing']);
    if(stage==='tracking'){
      const touch=resultOf(results,'hand03_touch_fast');
      rows.push(['03 触觉接触',touch?(touch.status==='complete'?stateWords(touch):stateWords(touch)+' · 请先在 03 计算「'+methodLabel('skeleton','hand03_touch_fast')+'」'):'状态未知',touch?.status==='complete'?'ok':'warn']);
      const model=results.objectModel;
      const active=model?.modelId||model?.selection?.modelId||model?.previousSelection?.modelId;
      rows.push(['1.5 物体模型',active||'请在 1.5 选择或计算模型',active?'ok':'missing']);
    }
    if(stage==='source_physics')for(const [node,key] of [['tracking','tracking'],['skeleton','skeleton']]){
      const row=resultOf(results,prefs[key]);
      rows.push([nodeMethod(node,prefs[key]),row?(row.status==='complete'?stateWords(row):stateWords(row)+' · 请先在 '+STAGE_NUMBER[node]+' 计算'):'状态未知',row?.status==='complete'?'ok':'warn']);
    }
    return rows;
  }
  function renderOverview(){
    const line=$('pipelineStatusLine'),inputs=$('pipelineInputs'),quality=$('pipelineQuality'),debug=$('pipelineDebugBody');
    const active=OVERVIEW_STAGES.includes(stage);
    for(const host of [line,inputs,quality])host.replaceChildren();
    line.hidden=!active;inputs.hidden=true;quality.hidden=true;
    debug.querySelectorAll('.pipeline-debug-method').forEach(n=>n.remove());
    const layerDetails=debug.querySelector('.pipeline-debug-layers');
    if(layerDetails)layerDetails.hidden=stage!=='tracking';
    if(!active)return;
    if(stage==='input'){
      renderInputOverview(line,quality);
      return;
    }
    const results=segmentResultsFor(currentClip),node=REGISTRY_NODE[stage];
    const current=stage==='tracking'?prefs.tracking:stage==='skeleton'?prefs.skeleton:stage==='source_physics'?prefs.sourceMethod:null;
    if(methodChoice&&['tracking','skeleton'].includes(stage)){
      const select=addSelect(line,'当前方法',...methodChoice);select.classList.add('pipeline-status-method');
      line.appendChild(el('small','pipeline-status-hint','对比与依赖层见方法面板'));
    }else if(stage==='source_physics'){line.appendChild(el('span','pipeline-status-method','当前方法：'+sourceMethodLabel(prefs.sourceMethod)));line.appendChild(el('small','pipeline-status-hint','04 方法在下方选择'));}
    if(['tracking','skeleton'].includes(stage)){
      const row=resultOf(results,current);
      const state=el('span','pipeline-status-state',row?stateWords(row):registeredClip()?'正在读取结果状态…':'—');
      state.dataset.status=row?.status||'unknown';line.appendChild(state);
      if(row?.status==='missing')line.appendChild(el('small',null,'点「一键计算」补齐'));
      if(row?.status==='stale')line.appendChild(el('small',null,'上游已变化，点「一键计算」重算'));
    }
    const upstream=registeredClip()?upstreamRows(results):[];
    if(upstream.length){
      inputs.hidden=false;inputs.appendChild(el('h4',null,'输入'));
      for(const [label,text,level] of upstream){const p=el('p','pipeline-input-row');p.dataset.level=level;p.append(el('strong',null,label+'：'),text);inputs.appendChild(p);}
    }
    if(stage==='tracking')overviewQuality.push(...metricsLines(segmentMetricsFor(currentClip)));
    if(overviewQuality.length){
      quality.hidden=false;quality.appendChild(el('h4',null,'质量'));
      for(const text of overviewQuality)quality.appendChild(el('p','pipeline-settings-note',text));
    }
    const entry=node&&current?window.EgoWorkflowMethods?.entry?.(node,current):null;
    if(entry){
      const box=el('div','pipeline-debug-method');
      const facts=[['方法 id',current],['结果指针',entry.segPointer||entry.pointer||'—'],['读',(entry.consumes||entry.inputs||[]).join('、')||'—'],
        ['产出',(entry.produces||entry.outputs||[]).join('、')||'—']];
      const raw=$('pipelineCompatibility').dataset.raw;if(raw)facts.push(['原始提示',raw]);
      const dl=el('dl','pipeline-lineage-list');for(const [k,v] of facts){const r=el('div');r.append(el('dt',null,k),el('dd',null,v));dl.appendChild(r);}
      box.appendChild(dl);if(entry.note)box.appendChild(el('p','pipeline-settings-note',entry.note));
      debug.prepend(box);
    }
  }
  window.addEventListener('review-catalog-updated',()=>{
    if(!api.inputPublication?.(currentClip))return;
    const previous=$('pipelineQuality')?.querySelector('.pipeline-input-publication')?.open;
    renderInspector();
    renderNodeActions();
    if(previous){const details=$('pipelineQuality')?.querySelector('.pipeline-input-publication');if(details)details.open=true;}
  });

  function renderInputOverview(line,quality){
    if(!currentClip){
      line.appendChild(el('span','muted','从片段库选择一段录制。'));
      return;
    }
    line.appendChild(el('strong','pipeline-input-clip',snapshot?.clipLabel||currentClip));
    if(Number.isFinite(snapshot?.clipStart)&&Number.isFinite(snapshot?.clipEnd)){
      const start=snapshot.clipStart.toFixed(2),end=snapshot.clipEnd.toFixed(2);
      line.appendChild(el('span','pipeline-input-range',start+'–'+end+' s'));
    }
    const publication=api.inputPublication?.(currentClip);
    if(publication){
      const pending=['queued','running'].includes(publication.state);
      const text=(pending?'准备中 · ':'')+publication.phase+
        (Number.isFinite(publication.seconds)?' · '+publication.seconds.toFixed(1)+' s':'');
      const label=el('span','pipeline-status-state',text);
      label.setAttribute('role','status');
      if(publication.reason)label.title=publication.reason;
      line.appendChild(label);
      if(publication.stages?.length||publication.stereo){
        const details=el('details','pipeline-input-publication');
        details.appendChild(el('summary',null,'阶段耗时'));
        for(const step of publication.stages||[])
          details.appendChild(el('p','pipeline-settings-note',step.name+' · '+step.seconds.toFixed(2)+' s'));
        const stereo=publication.stereo;
        if(stereo){
          const timing=stereo.reused?'已复用':Number.isFinite(stereo.seconds)?stereo.seconds.toFixed(2)+' s':
            stereo.state==='running'?'后台检查中':'等待后台检查';
          const coverage=stereo.result?` · ${stereo.result.framesUsed}/${stereo.result.framesSampled} 对可用`:'';
          const result=stereo.state==='failed'?'失败 · ':stereo.state==='unavailable'?'无可用结果 · ':'';
          details.appendChild(el('p','pipeline-settings-note','双目质量 · '+result+timing+coverage));
        }
        quality.appendChild(details);
      }
    }
    const alignment=api.getRecordedInputAlignment?.();
    const facts=alignment&&!imported()?[
      [alignment.tactileSamples,'触觉样本'],
      [alignment.tactileMatchedCameraFrames,'帧关联触觉'],
      [alignment.sdkMatchedCameraFrames,'帧关联骨架']
    ]:[];
    for(const [value,label] of facts){
      if(!Number.isFinite(value))continue;
      const item=el('span','pipeline-input-fact');
      item.append(el('strong',null,value.toLocaleString('zh-CN')),el('span',null,label));
      quality.appendChild(item);
    }
    if(alignment&&!imported())line.appendChild(el('span','pipeline-input-clock',
      alignment.cameraAnchor==='cam0_qr_clock'?'二维码对时':'主机接收时间'));
    if(imported()&&snapshot?.frames)quality.appendChild(el('span','pipeline-input-fact',snapshot.frames+' 帧 · 30 Hz'));
    // 「验收」 (2026-12-01): the capture side's qc-summary, read through the delivery's qcSummary reference (display only)
    const qc=segmentResultsFor(currentClip)?.qcSummary;
    if(qc){
      const SYNC={qr_offset_and_drift:'二维码时钟',host_receipt:'主机接收时间'},MODEL={confirmed:'已确认',station_default:'工位默认',none:'无'};
      const text=qc.state!=='ok'?(qc.state==='changed'?'验收汇总已变化，请在采集与处理重新整理':'验收汇总缺失'):[
        qc.playback?'回放可用':'回放不可用',
        '对时 '+(MODEL[qc.timeModel]||qc.timeModel||'—'),
        Number.isFinite(qc.worldValid)?'世界定位 '+qc.worldValid+'/'+qc.worldTotal:null,
        ...(qc.exo||[]).map(c=>(c.role||'EXO').toUpperCase()+' '+(SYNC[c.sync]||c.sync||'')+' '+c.matched+' 帧位 / '+c.unique+' 原片帧')
      ].filter(Boolean).join(' · ');
      const item=el('span','pipeline-input-fact pipeline-input-qc');
      item.append(el('strong',null,'验收'),el('span',null,text));
      if(qc.worldMatchesDelivery===false)item.title='验收用的世界轨迹比 01 交付登记的新（同一录制与标定）；仅作展示';
      quality.appendChild(item);
    }
    quality.hidden=!quality.childElementCount;
  }
  function showCompatibility(block){
    const compatibility=$('pipelineCompatibility');compatibility.hidden=!block;
    compatibility.textContent=humanize(block||'');compatibility.dataset.raw=block&&humanize(block)!==block?block:'';
  }
  const safeKey=(value,keys,fallback)=>keys.includes(value)?value:fallback;
  const root=el('section','pipeline-root');root.id='pipelineWorkbench';
  root.innerHTML=`<div class="pipeline-heading"><div><h2>物理交互工作流</h2></div><div class="pipeline-actions"><label class="pipeline-execution-choice" title="04、05、08 物理执行位置；02/03为本地预处理。未接通时明确提示，不自动切换。"><span>物理计算位置</span><select id="pipelineExecutionLocation" aria-label="物理计算位置"><option value="local">本地 GPU</option><option value="remote">远程 GPU</option></select></label><button id="pipelineLoad">导入流程</button><input id="pipelineImport" type="file" accept="application/json,.json"><button id="pipelineSave">保存流程</button><button id="pipelineRefresh">刷新缓存</button></div></div>
    <div class="pipeline-graph-shell"><div class="pipeline-graph-tools"><div class="pipeline-graph-options"><label class="pipeline-layer-switch"><input id="pipelineDetailEdges" type="checkbox">显示对照与导出连线</label><div class="pipeline-graph-legend" aria-label="连线图例"><span class="data">数据流</span><span class="configuration" title="08 读取目标物体及环境配置">目标配置</span><span class="comparison">对照／导出</span></div></div><div><button id="pipelineZoomOut" aria-label="缩小流程">−</button><span id="pipelineZoomLabel">55%</span><button id="pipelineZoomIn" aria-label="放大流程">＋</button><button id="pipelineFit">适应画布</button><button id="pipelineResetLayout">重排节点</button></div></div><div id="pipelineGraphLayout" class="pipeline-graph-layout"><svg id="pipelineInputEdges" class="pipeline-input-edges" aria-hidden="true"></svg><div id="pipelineSourcePanel" class="pipeline-source-panel"></div><div id="pipelineGraph" class="pipeline-graph" aria-label="可拖动的Ego处理节点图"><div id="pipelineWorld" class="pipeline-world"><svg id="pipelineEdges" class="pipeline-edges" aria-hidden="true"></svg></div></div></div></div>
    <div id="pipelineInspector" class="pipeline-inspector"><div class="pipeline-inspector-head"><div class="pipeline-stage-heading"><h3 id="pipelineStageTitle"></h3></div><div class="pipeline-compute-actions"><button id="pipelinePlan" aria-expanded="false">查看计算包</button><select id="pipelineRunScope" aria-label="计算范围" hidden><option value="selected">当前方法</option><option value="all">全部方法</option></select><button id="pipelineRun" class="pipeline-run">一键计算</button></div></div><div id="pipelineStatusLine" class="pipeline-status-line" hidden></div><p id="pipelineCompatibility" class="pipeline-compatibility" hidden></p><div id="pipelineInputs" class="pipeline-inputs" hidden></div><div id="pipelineQuality" class="pipeline-quality" hidden></div><div id="pipelineStageForm" class="pipeline-form"></div><div class="pipeline-method-catalog" id="pipelineNodeCatalog" hidden></div><section id="pipelineRecordedInputs" class="pipeline-recorded-inputs" hidden><h4 id="pipelineRecordedObject"></h4><div id="pipelineRecordedChoice" class="recorded-object-choice"></div></section><details id="pipelineDebug" class="pipeline-lineage pipeline-debug"><summary>详细信息 / 调试</summary><div id="pipelineDebugBody"></div><h5 id="pipelineLineageHeading">来源与配置</h5><dl id="pipelineLineage" class="pipeline-lineage-list"></dl></details><div id="pipelineMessage" class="pipeline-message" role="status"></div><div id="pipelinePackagePlan" class="pipeline-dependencies" hidden></div><div id="pipelineDependencies" class="pipeline-dependencies" hidden></div></div>`;
  const workspace=document.querySelector('.workspace');workspace.insertBefore(root,workspace.firstChild);
  $('pipelineRunScope').value=prefs.improveScope;
  const library=document.querySelector('.library');
  if(library){
    $('pipelineSourcePanel').appendChild(library);
    const title=library.querySelector('.library-title h2');
    if(title)title.textContent='01 · 片段输入';
    const sourceButton=el('button','small pipeline-open-input','打开 01');
    sourceButton.type='button';
    sourceButton.setAttribute('aria-controls','pipelineInspector');
    sourceButton.onclick=openInput;
    library.querySelector('.library-title')?.appendChild(sourceButton);
    const grip=$('sidebarResize'),graph=$('pipelineGraph');
    if(grip&&graph?.parentNode)graph.parentNode.insertBefore(grip,graph);
    window.BatchClipSelection?.mountWorkflow?.(root.querySelector('.pipeline-actions'),library);
  }
  const extra=el('section','pipeline-extra');extra.id='pipelineExtra';extra.hidden=true;workspace.insertBefore(extra,$('framesPanel'));
  const comparison=el('section','pipeline-source-comparison');comparison.id='pipelineSourceComparison';comparison.setAttribute('aria-label','所有节点共用的双目输入与当前输出');
  const sourceTitle=$('framesPanel').querySelector('.source-title'),sourceGrid=$('framesPanel').querySelector('.source-grid');
  const reviewLayout=el('div','pipeline-input-review-layout'),reviewPlayer=el('div','pipeline-input-player');
  const recordedDetails=el('div','input-recording-details'),exoViews=el('div','input-exo-views');
  recordedDetails.hidden=exoViews.hidden=true;
  $('pipelineDebug').append(recordedDetails);
  sourceGrid?.append(exoViews);
  const inputRecording=window.EgoInputRecording?.create(recordedDetails,exoViews,data=>{
    api.setRecordedInputCameraLabels?.(data ? {clip:data.clip,assignment:data.stereo.eyeAssignment} : null);
  });
  const importedGrid=el('section','source-grid imported-camera-grid');
  importedGrid.id='importedCameraGrid';importedGrid.hidden=true;
  importedGrid.setAttribute('aria-label','头部和腕部四路录制画面');
  const eventPanel=el('aside','pipeline-input-events');
  eventPanel.hidden=true;
  eventPanel.setAttribute('aria-labelledby','pipelineInputEventTitle');
  const inputTimeline=el('section','input-timeline');inputTimeline.hidden=true;
  inputTimeline.setAttribute('aria-labelledby','inputTactileTitle');
  const seekInput=time=>api.seekRecordedInputTime?.(time);
  const timeline=window.EgoInputTimeline?.create(inputTimeline,seekInput,hands=>api.setRecordedInputHands?.(hands));
  const inputEvents=window.TactileEventReview&&window.EgoInputEvents?.create(eventPanel,
    seekInput,()=>api.pausePlayback(),events=>timeline?.setEvents(events));
  function refreshInputEvents(reloadRecording=false) {
    const input=stage==='input'&&document.body.dataset.workspace!=='capture'?api.getInputReviewScope():null;
    void inputRecording?.setClip(input,reloadRecording===true);
    void timeline?.setClip(input);
    void inputEvents?.setClip(api.getPipelineSnapshot().recordingFormat?null:input);
    if(input){
      const time=api.getInputReviewTime();
      inputRecording?.setPlayback(api.getRecordedInputPlayback?.());
      timeline?.setTime(input.ref.clip,time);
      inputEvents?.setTime(input.ref.clip,time);
    }
  }
  window.addEventListener?.('review-input-time',({detail})=>{
    inputRecording?.setPlayback(detail);
    timeline?.setTime(detail.clip,detail.time);
    inputEvents?.setTime(detail.clip,detail.time);
  });
  window.addEventListener?.('ego-workspace-changed',refreshInputEvents);
  const transport=$('transport'),clipHeading=$('clipTitle')?.closest?.('.clip-heading');
  const headingHome=clipHeading?.parentNode,headingNext=clipHeading?.nextSibling;
  const rawHand=$('localHandSection'),handHome=rawHand?.parentNode,handNext=rawHand?.nextSibling;
  function layoutInput(stageId){
    const input=stageId==='input',fourStreams=input&&imported();
    importedGrid.hidden=!fourStreams;
    comparison.dataset.recordingView=fourStreams?'four-stream':'default';
    const title=sourceTitle?.querySelector('h3');
    if(title)title.textContent=imported()?(input?'录制画面':'录制画面与节点输出'):input?'双目回放':'双目与节点输出';
    if(input){
      if(clipHeading&&clipHeading.parentNode!==comparison)comparison.insertBefore(clipHeading,reviewLayout);
      if(transport&&fourStreams){
        if(transport.nextElementSibling!==importedGrid)importedGrid.before(transport);
      }else if(transport&&transport.previousElementSibling!==sourceGrid)sourceGrid?.after(transport);
      if(rawHand&&rawHand.parentNode!==reviewPlayer)reviewPlayer.appendChild(rawHand);
      return;
    }
    if(clipHeading?.parentNode===comparison&&headingHome)headingHome.insertBefore(clipHeading,headingNext||null);
    if(transport&&sourceTitle&&transport.nextElementSibling!==sourceTitle)reviewPlayer.insertBefore(transport,sourceTitle);
    if(rawHand?.parentNode===reviewPlayer&&handHome)handHome.insertBefore(rawHand,handNext||null);
  }
  for(const part of [transport,sourceTitle,sourceGrid,importedGrid,inputTimeline])if(part)reviewPlayer.appendChild(part);
  sourceGrid?.querySelectorAll('.source-card:not(.alignment-card) .card-top').forEach((header,index)=>{
    const expand=el('button','input-camera-expand','⛶');expand.type='button';
    expand.setAttribute('aria-label','放大 CAM'+index);
    expand.title='放大画面';
    expand.onclick=()=>header.closest('.source-card')?.requestFullscreen?.().catch(()=>{});
    header.appendChild(expand);
  });
  reviewLayout.appendChild(reviewPlayer);reviewLayout.appendChild(eventPanel);comparison.appendChild(reviewLayout);
  if(sourceTitle?.querySelector('h3'))sourceTitle.querySelector('h3').textContent='双目与节点输出';
  workspace.insertBefore(comparison,extra);
  window.addEventListener?.('review-clip-changing',()=>{clearSource30Output();physicsKey='';window.EgoInteractionEvidence?.invalidate();clearExtra();if(!extra.hidden)extra.appendChild(el('p','pipeline-empty','正在读取所选片段；旧回放已停止并移除。'));if(stage==='input'){refreshInputEvents();void sync(true);}});
  document.body.classList.add('pipeline-mode');
  document.title='Ego · 交互数据工作台';
  const brand=document.querySelector('.brand h1');if(brand)brand.textContent='Ego · 交互数据工作台';
  const subtitle=document.querySelector('.brand p');if(subtitle)subtitle.textContent='数据 → 追踪／手型 → 原动作物理还原 → 重定向 → 仿真 → 输出';

  function persist(){
    saved.stage=stage;saved.layoutVersion=10;saved.positions=positions;
    if(workflowSelectionLoaded)saved.workflowSelection={...prefs};
    try{localStorage.setItem(storageKey,JSON.stringify(saved));}catch{}
  }
  function sourceLabel(id){return snapshot?.methods.find(m=>m.id===id)?.label||window.ReviewModel?.definitions?.[id]?.label||id;}
  function method(id){return snapshot?.methods.find(m=>m.id===id);}
  const runtimeMatches=r=>(r.engine||r.selection?.engine)!=='isaac'||(r.isaacVersion||r.selection?.isaacVersion||'5.1.0')===(prefs.isaacVersion||'6.1.0');   // unversioned records are 5.1-era
  const isIsaac=selection=>selection.robot==='fr3_sharpa_right'&&selection.engine==='isaac';
  const robotLabel=id=>({wujihand2_left:'WujiHand2左手 · 26维',fr3_sharpa_right:'FR3＋Sharpa右手 · 命名29维',ur5_rh5dg2:'UR5＋RH5DG2'})[id]||id;
  function retargetCount(record){return record.frameSequence?.length||record.frameCount||record.metadata?.frameCount||0;}
  const sourceRuntime = Object.freeze({engine:'isaac',isaacVersion:'6.1.0'});
  function sourceMethodAvailable(id,selection=prefs){
    return validSourceMethod(id)&&tracking30Ids.includes(selection.tracking)&&['human_sdk','human_emf',...hand03Skeletons].includes(selection.skeleton)
      &&(id===abcMethod||selection.executionLocation==='local');
  }
  function sourceMethodBlock(selection=prefs){
    const registry=window.EgoWorkflowMethods;
    const outputs=(node,id,fallback)=>registry?.catalog?(registry.entry(node,id)?.outputs||[]):fallback;
    if(!outputs('tracking',selection.tracking,tracking30Ids.includes(selection.tracking)?['object30']:[]).includes('object30'))return '请选择 02 的 30 Hz 物体轨迹。';
    if(!outputs('skeleton',selection.skeleton,['human_sdk','human_emf',...hand03Skeletons].includes(selection.skeleton)?['hand30']:[]).includes('hand30'))return '04需要带腕姿和源时钟的 SDK 或 EMF 手形。';
    return sourceMethodAvailable(selection.sourceMethod,selection)?'':'此方法需要本地 Isaac Sim 6.1。';
  }
  function sourceMethodLabel(id){return id===placementMethod?placementLabel:id===abcMethod?abcLabel:undefined;}
  const source8Tracking='object_cad_silhouette_8hz',source8Skeleton='human_emf_contact_8hz';
  const hand03Skeleton='human_emf_tip_ik';   // default 03 hand (owner 2026-11-30; registry segmentDefaults.skeleton)
  const hand03Skeletons=[hand03Skeleton,'human_emf_clean_v2','human_emf_clean_v3'];   // 03 hands 04 may read (clean_v2 kept selectable)
  function source8Selected(node=stage,selection=prefs){
    return node==='skeleton'&&selection.skeleton===source8Skeleton;
  }
  const importedMethods={tracking:'object_rgbd_mesh',skeleton:'human_rgbd_landmarks'};
  const imported=()=>snapshot?.recordingFormat==='touchscale_rgbd';
  const selectedInput=id=>prefs[id];
  function pipelineSelection(node=stage,selection=prefs){
    if(node==='source_physics')return {...selection,...sourceRuntime};
    if(node==='retarget'||(node==='output'&&selection.output==='robot_episode'&&!selection.augmentationEnabled))
      return {...selection,object:'recorded',sceneSet:'deployment',environment:'normal',scene:undefined,seed:defaults.seed,sizeMin:1,sizeMax:1};
    if((node==='improve'||node==='output'&&selection.augmentationEnabled)&&selection.sceneSet==='native_local'&&['near-left','near-tilt'].includes(selection.scene))
      return {...selection,augmentationVariant:selection.scene};
    return selection;
  }
  function optionsFor(id){
    const options=baseOptionsFor(id);
    if(!/^seg-[0-9a-f]{32}$/.test(currentClip||'')||!['tracking','skeleton'].includes(id))return options;
    // Registered segments: legacy methods stay listed but cannot be chosen (old clips only).
    return options.map(([value,label])=>window.EgoWorkflowMethods?.entry(id,value)?.legacy?[value,label.replace(/ · [^·]*$/,'')+' · 旧方法，仅旧片段可用',true]:[value,label]);
  }
  function baseOptionsFor(id){
    const methods=snapshot?.methods||[];
    if(imported()&&importedMethods[id]){
      const options=methods.filter(m=>m.id===importedMethods[id]).map(m=>[m.id,m.label]);
      if(!options.some(([method])=>method===prefs[id]))options.unshift([prefs[id],sourceLabel(prefs[id])+' · 当前输入不匹配']);
      return options;
    }
    if(id==='input')return [['recorded','当前已录制数据']];
    if(id==='source_physics')return sourceMethodOptions();
    if(id==='tracking')return methods.filter(m=>window.EgoWorkflowMethods?.catalog?window.EgoWorkflowMethods.entry(id,m.id)?.mode==='compute'&&(window.EgoWorkflowMethods.entry(id,m.id)?.outputs||[]).includes('object30'):tracking30Ids.includes(m.id)).map(m=>[m.id,m.label+(m.saved?' · 缓存':m.computable?' · 可计算':' · 只读')]);
    if(id==='skeleton')return methods.filter(m=>m.id.startsWith('human_')).map(m=>[m.id,m.label+(m.saved?' · 缓存':m.computable?' · 可计算':' · 无当前结果')]);
    if(id==='retarget')return prefs.robot==='fr3_sharpa_right'?[['robot_topo','功能重求解 · 物体相对目标 · Sharpa29维'],['robot_direction','方向向量法 · Sharpa尚未接通']]:[['robot_topo','TopoRetarget'],['robot_direction','方向向量法']];
    if(id==='physics')return [['R0','R0 · 原目标直接回放／基线']];
    if(id==='improve')return [['__all__',isIsaac(prefs)?'全部已接通方法 · 当前仅R0':'全部方法 · 一键计算'],['R0','R0 · 原目标直接回放'],['contact',isIsaac(prefs)?'有界接触修正 · Isaac尚未接通':'有界接触修正（阶段特征）'],['cem',isIsaac(prefs)?'有界物理搜索 · Isaac尚未接通':'有界物理搜索']];
    if(id==='objects'&&imported())return [['recorded','1.5 节点输出']];
    if(id==='objects'){   // 2026-12-01 (owner): 1.5 节点输出 or a 06 模型库 model; a saved choice that is not (yet) listed stays visible
      const lib=(window.EgoObjectModelNode?.libraryModels?.()||[]).filter(m=>!m.archived||m.modelId===prefs.object).map(m=>[m.modelId,'模型库 · '+(m.label||m.modelId)]);
      if(prefs.object&&prefs.object!=='recorded'&&!lib.some(([v])=>v===prefs.object))lib.push([prefs.object,'模型库 · '+prefs.object+'（不可用）']);
      return [['recorded','1.5 节点输出'],...lib];}
    if(id==='scene')return [['deployment','目标本体默认仿真环境'],['native_local','Isaac本地场景 · R0真实执行'],['random100','既有100随机场景 · 执行尚未接通'],['source_scene','录制来源场景']];
    return [['robot_episode','机器人动作＋模拟触觉'],['interaction','人类交互表征／标签'],['workflow','完整流程配置与来源']];
  }
  const keyFor=id=>({input:null,source_physics:'sourceMethod',tracking:'tracking',skeleton:'skeleton',retarget:'retarget',physics:'physics',improve:'improve',objects:'object',scene:'sceneSet',output:'output'})[id];
  function buildNodes(){
    queueMicrotask?.(()=>markRejectedNodes?.());
    for(const s of stages){
      const node=el('article','pipeline-node');node.id='pipelineNode-'+s.id;node.dataset.stage=s.id;node.tabIndex=0;node.title=s.hint;
      const title=el('div','pipeline-node-title');title.appendChild(el('span','pipeline-stage-number',STAGE_NUMBER[s.id]));title.appendChild(el('span','pipeline-stage-name',({retarget:'动作重定向',improve:'交互泛化'})[s.id]||s.title));node.appendChild(title);
      // 2026-12-01: one input port (left) and one output port (right); every edge shares them
      if(edges.some(([a,b])=>b===s.id&&!sameColumn(a,b)))node.appendChild(el('i','pipeline-port in'));
      if(edges.some(([a,b])=>a===s.id&&!sameColumn(a,b)))node.appendChild(el('i','pipeline-port out'));
      const content=el('div','pipeline-node-content');
      if(!releasedStages.has(s.id)){
        node.classList.add('pipeline-placeholder');
        node.setAttribute('aria-disabled','true');
        node.removeAttribute('tabindex');
        node.title='待接入';
        content.appendChild(el('div','pipeline-node-status','待接入'));
        node.appendChild(content);
        $('pipelineWorld').appendChild(node);
        continue;
      }
      if(s.id!=='object_model'){
        const select=el('select');select.id='pipelineSelect-'+s.id;select.setAttribute('aria-label',s.title+'方法');
        select.onpointerdown=e=>e.stopPropagation();select.onclick=e=>e.stopPropagation();
        select.onchange=()=>{const key=keyFor(s.id);if(s.id==='improve')chooseImprovement(select.value);else if(key)choose(key,select.value);activate(s.id);};
        content.appendChild(select);
      }
      content.appendChild(el('div','pipeline-node-status',s.hint));node.appendChild(content);
      const actions=el('div','pipeline-node-actions'),run=el('button',null,'计算');run.id='pipelineNodeRun-'+s.id;run.setAttribute('aria-label',s.title+'：计算');
      run.onpointerdown=e=>e.stopPropagation();run.onclick=async e=>{e.stopPropagation();if(stage!==s.id)activate(s.id);await runPipeline(s.id==='improve'&&prefs.improveScope==='all');};if(s.id!=='object_model')actions.appendChild(run);
      content.appendChild(actions);
      node.onclick=e=>{if(!drag&&e.target.tagName!=='SELECT'&&e.target.tagName!=='OPTION')activate(s.id);};
      node.onkeydown=e=>{if(e.target===node&&(e.key==='Enter'||e.key===' ')){e.preventDefault();activate(s.id);}};
      title.onpointerdown=e=>{if(e.button!==0)return;e.preventDefault();e.stopPropagation();activate(s.id);autoFit=false;drag={type:'node',id:s.id,x:e.clientX,y:e.clientY,start:positions[s.id].slice()};title.setPointerCapture(e.pointerId);};
      title.onpointermove=e=>{if(drag?.type!=='node'||drag.id!==s.id)return;positions[s.id]=[Math.max(0,drag.start[0]+(e.clientX-drag.x)/view.scale),Math.max(0,drag.start[1]+(e.clientY-drag.y)/view.scale)];drawPositions();};
      title.onpointerup=()=>{drag=null;persist();};title.onpointercancel=()=>{drag=null;};
      $('pipelineWorld').appendChild(node);
    }
    drawPositions();
  }
  let routeDiagnostics=[],graphShapeSignature='';
  function graphRects(){return stages.filter(s=>s.id!=='input').map(s=>({id:s.id,x:positions[s.id][0],y:positions[s.id][1],width:$('pipelineNode-'+s.id).offsetWidth||250,height:$('pipelineNode-'+s.id).offsetHeight||180}));}
  function svgNode(tag,attrs={},text){const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v]of Object.entries(attrs))n.setAttribute(k,String(v));if(text!==undefined)n.textContent=text;return n;}
  function edgeMarkers(svg,prefix){const defs=svgNode('defs');for(const [kind,color]of Object.entries({object:'#6bd2bd',hand:'#b79be8',trajectory:'#89adcb',partial:'#89adcb',result:'#89adcb',configuration:'#d8b978',comparison:'#d3a874',provenance:'#6b9eaa'})){const marker=svgNode('marker',{id:prefix+'-'+kind,viewBox:'0 0 10 10',refX:8,refY:5,markerWidth:6,markerHeight:6,orient:'auto'});marker.appendChild(svgNode('path',{d:'M 0 0 L 10 5 L 0 10 z',fill:color}));defs.appendChild(marker);}svg.appendChild(defs);}
  // parallel nodes stacked in one column (03 above 02): the only vertical joins
  const PARALLEL=[['skeleton','tracking']];
  function sameColumn(a,b){return PARALLEL.some(([x,y])=>(x===a&&y===b)||(x===b&&y===a));}
  const PORT_Y=62;     // the one input / output port of every node (css .pipeline-port top 57px + 5px)
  function edgeAnchors(a,b,kind,rects){
    const p=rects.find(r=>r.id===a),q=rects.find(r=>r.id===b);
    if(sameColumn(a,b)){
      const down=p.y<q.y;
      return {start:{x:p.x+p.width/2,y:down?p.y+p.height:p.y,side:down?'bottom':'top'},end:{x:q.x+q.width/2,y:down?q.y:q.y+q.height,side:down?'top':'bottom'}};
    }
    return {start:{x:p.x+p.width,y:p.y+PORT_Y,side:'right'},end:{x:q.x,y:q.y+PORT_Y,side:'left'}};
  }
  function detailEdge(a,b,kind){
    return ['comparison','provenance'].includes(kind)||(a==='retarget'&&b==='output');
  }
  function edgeClass(a,b,kind){
    return 'pipeline-edge '+kind+(detailEdge(a,b,kind)?' detail-edge':'');
  }
  function drawPositions(){
    for(const s of stages){const n=$('pipelineNode-'+s.id);n.style.left=positions[s.id][0]+'px';n.style.top=positions[s.id][1]+'px';}
    $('pipelineEdges').replaceChildren();edgeMarkers($('pipelineEdges'),'workflow-arrow');routeDiagnostics=[];
    const rects=graphRects(),routed=[];graphShapeSignature=JSON.stringify(rects);
    for(const [a,b,kind,label] of edges.slice().sort((l,r)=>Number(detailEdge(...l))-Number(detailEdge(...r)))){
      if(a==='input')continue;
      const anchors=edgeAnchors(a,b,kind,rects),{start:s0,end:e0}=anchors;
      let d;
      if(sameColumn(a,b))d=`M ${s0.x} ${s0.y} L ${e0.x} ${e0.y}`;
      else{
        const between=rects.filter(r=>r.x>s0.x+1&&r.x+r.width<e0.x-1&&r.y<Math.max(s0.y,e0.y)&&r.y+r.height>Math.min(s0.y,e0.y));
        if(between.length){
          // a lane in the gap above the lower row (or below the upper one): short bends at both ends, straight between
          const p=rects.find(r=>r.id===a),q=rects.find(r=>r.id===b),upper=p.y<=q.y?p:q,lowerTop=Math.max(p.y,q.y);
          const upperBottom=Math.max(...rects.filter(r=>Math.abs(r.y-upper.y)<5).map(r=>r.y+r.height));
          const lane=lowerTop>upperBottom?(upperBottom+lowerTop)/2:Math.max(...between.map(r=>r.y+r.height))+18;
          d=`M ${s0.x} ${s0.y} C ${s0.x+36} ${s0.y},${s0.x+36} ${lane},${s0.x+72} ${lane} L ${e0.x-72} ${lane} C ${e0.x-36} ${lane},${e0.x-36} ${e0.y},${e0.x} ${e0.y}`;
        }else{const dx=Math.max(40,Math.abs(e0.x-s0.x)*.45);d=`M ${s0.x} ${s0.y} C ${s0.x+dx} ${s0.y},${e0.x-dx} ${e0.y},${e0.x} ${e0.y}`;}
      }
      const route={path:d,points:[[s0.x,s0.y],[e0.x,e0.y]]};
      routeDiagnostics.push({from:a,to:b,kind,...route});
      routed.push(route.points);
      const path=svgNode('path',{d:route.path,class:edgeClass(a,b,kind),'marker-end':'url(#workflow-arrow-'+kind+')','data-from':a,'data-to':b});path.appendChild(svgNode('title',{},label));$('pipelineEdges').appendChild(path);
    }drawInputEdges();
  }
  function drawInputEdges(){
    const svg=$('pipelineInputEdges'),layout=$('pipelineGraphLayout').getBoundingClientRect(),source=$('pipelineSourcePanel').getBoundingClientRect(),graph=$('pipelineGraph').getBoundingClientRect();svg.replaceChildren();edgeMarkers(svg,'workflow-input-arrow');
    const x=source.left+source.width-layout.left,y=source.top+source.height/2-layout.top;
    const project=(px,py)=>[graph.left-layout.left+view.x+px*view.scale,graph.top-layout.top+view.y+py*view.scale];
    for(const [a,b,kind,label]of edges){if(a!=='input')continue;const p=positions[b];let d;
      if(kind==='provenance'){
        const rects=graphRects(),target=rects.find(r=>r.id===b),bottom=Math.max(...rects.map(r=>r.y+r.height))+38;
        const [tx,ty]=project(target.x+target.width/2,target.y+target.height),lower=Math.min(graph.top-layout.top+graph.height-8,Math.max(project(0,bottom)[1],source.top+source.height-layout.top-10)),sy=source.top+source.height-layout.top-18;
        d=`M ${x} ${sy} L ${x+12} ${sy} L ${x+12} ${lower} L ${tx} ${lower} L ${tx} ${ty}`;
      }else{const [tx,ty]=project(p[0],p[1]+62),dx=Math.max(50,Math.abs(tx-x)*.5);
        const sy=Math.max(source.top-layout.top+16,Math.min(source.top-layout.top+source.height-16,ty));
        d=`M ${x} ${sy} C ${x+dx} ${sy},${tx-dx} ${ty},${tx} ${ty}`;}
      const path=svgNode('path',{d,class:edgeClass(a,b,kind),'marker-end':'url(#workflow-input-arrow-'+kind+')','data-from':a,'data-to':b});path.appendChild(svgNode('title',{},label));svg.appendChild(path);
    }
  }
  function transform(){ $('pipelineWorld').style.transform=`translate(${view.x}px,${view.y}px) scale(${view.scale})`;$('pipelineZoomLabel').textContent=Math.round(view.scale*100)+'%';drawInputEdges();}
  let autoFit=true;
  function fit(){
    const g=$('pipelineGraph'),rects=graphRects();
    if(!g.clientWidth||!g.clientHeight||!rects.length)return;
    const left=Math.min(...rects.map(r=>r.x)),top=Math.min(...rects.map(r=>r.y));
    const width=Math.max(...rects.map(r=>r.x+r.width))-left;
    const height=Math.max(...rects.map(r=>r.y+r.height))-top;
    view.scale=Math.max(.25,Math.min(1.15,(g.clientWidth-56)/width,(g.clientHeight-68)/height));
    view.x=(g.clientWidth-width*view.scale)/2-left*view.scale;
    view.y=(g.clientHeight-height*view.scale)/2-top*view.scale;
    autoFit=true;transform();
  }
  function zoom(factor,cx=$('pipelineGraph').clientWidth/2,cy=$('pipelineGraph').clientHeight/2){autoFit=false;const old=view.scale,next=Math.max(.25,Math.min(1.6,old*factor));view.x=cx-(cx-view.x)*next/old;view.y=cy-(cy-view.y)*next/old;view.scale=next;transform();}
  const graph=$('pipelineGraph');
  if(typeof ResizeObserver!=='undefined'){const observer=new ResizeObserver(()=>autoFit?fit():drawInputEdges());observer.observe($('pipelineGraphLayout'));observer.observe($('pipelineSourcePanel'));observer.observe(graph);}
  const layers=$('pipelineDetailEdges');
  layers.onchange=()=>root.classList.toggle('show-detail-edges',layers.checked);
  graph.onwheel=e=>{e.preventDefault();const r=graph.getBoundingClientRect();zoom(e.deltaY<0?1.1:1/1.1,e.clientX-r.left,e.clientY-r.top);};
  graph.onpointerdown=e=>{if(e.button!==0||e.target.closest('.pipeline-node'))return;autoFit=false;drag={type:'pan',x:e.clientX,y:e.clientY,start:[view.x,view.y]};graph.classList.add('panning');graph.setPointerCapture(e.pointerId);};
  graph.onpointermove=e=>{if(drag?.type!=='pan')return;view.x=drag.start[0]+e.clientX-drag.x;view.y=drag.start[1]+e.clientY-drag.y;transform();};
  graph.onpointerup=graph.onpointercancel=()=>{drag=null;graph.classList.remove('panning');};
  $('pipelineResetLayout').onclick=()=>{for(const item of stages)positions[item.id]=item.pos.slice();drawPositions();fit();persist();};$('pipelineFit').onclick=fit;$('pipelineZoomIn').onclick=()=>zoom(1.2);$('pipelineZoomOut').onclick=()=>zoom(1/1.2);

  function loadSource30(clip, force=false){
    if(!clip || !/^[a-z][a-z0-9_-]{0,47}$/.test(clip))return Promise.resolve();
    if(source30Loading[clip])return force?source30Loading[clip].then(()=>loadSource30(clip,true)):source30Loading[clip];
    if(!force&&clip in source30Cache)return Promise.resolve();
    const task=readSource30(clip,force);
    source30Loading[clip]=task;
    return task;
  }
  async function readSource30(clip,force){
    if(force){if(clip===currentClip)clearSource30Output();delete source30Cache[clip];source30FailedKey=null;}
    if(/^seg-[0-9a-f]{32}$/.test(clip)){source30Cache[clip]={segment:true,error:'登记片段的结果按方法单独读取'};delete source30Loading[clip];return;}
    try{
      const get=async path=>{const r=await fetch(new URL(path,document.baseURI),{cache:'no-store'});if(!r.ok)throw Error('暂无已完成的 30 Hz 结果');return r.json();};
      const index=await get('viewer/computed/'+clip+'/manifest-30hz.json');
      if(index.clip!==clip || index.status!=='complete' || index.outputHz!==30 || !index.samplingIdentitySha256)throw Error('30 Hz 来源不匹配');
      const safePath=p=>typeof p==='string' && p.startsWith('viewer/computed/'+clip+'/versions/') && !p.includes('..') && p.endsWith('.json');
      if(!safePath(index.objectSidecarUrl) || !safePath(index.handSidecarUrl))throw Error('30 Hz 结果路径无效');
      // Load the selected branch only after source/method selection; the
      // verified loader checks its hash and sampling identity before handoff.
      if(!safePath(index.handManifestUrl))throw Error('30 Hz 手部来源路径无效');
      const r=await fetch(new URL(index.handManifestUrl,document.baseURI),{cache:'no-store'});
      if(!r.ok)throw Error('30 Hz 来源清单缺失');
      const bytes=await r.arrayBuffer(),m=JSON.parse(new TextDecoder().decode(bytes));
      if(m.samplingIdentitySha256!==index.samplingIdentitySha256)throw Error('30 Hz 来源时钟不一致');
      const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))).map(x=>x.toString(16).padStart(2,'0')).join('');
      const v7Indices=Object.fromEntries(await Promise.all(Object.entries(v7Pointers).map(async ([id,name])=>{
        try{
          const result=await fetch(new URL('viewer/computed/'+clip+'/'+name,document.baseURI),{cache:'no-store'});
          if(!result.ok)return [id,null];
          const row=await result.json();
          return [id,(row.methodId||'object_contact_v7')===id&&row.status==='complete'&&row.outputHz===30&&
            row.clip===clip&&row.targetRevision===index.targetRevision&&row.samplingIdentitySha256===index.samplingIdentitySha256&&
            row.v6ObjectSidecarSha256===index.objectSidecarSha256&&row.v6ObjectBundleSha256===index.objectBundleSha256?row:null];
        }catch{return [id,null];}
      })));
      source30Cache[clip]={index,v7Indices,source04Binding:{sourceBundle:m.resultBundleUrl,sourceManifestSha256:hash}};
    }catch(e){source30Cache[clip]={error:e.message};}
    finally{
      delete source30Loading[clip];
      if(currentClip===clip&&['tracking','skeleton','source_physics'].includes(stage)){
        renderInspector();
        if(stage==='source_physics'){renderSourcePhysics();void refreshSourceComparison();}
      }
    }
  }
  function clearSource30Output(){
    if(source30OutputKey===null&&source30PendingKey===null)return;
    ++source30OutputEpoch;source30OutputKey=null;source30PendingKey=null;
    api.setSource30MethodOutput?.(null);
  }
  function desiredSource30(){
    if(stage==='tracking'&&prefs.tracking==='object_contact_v6_fused')return {kind:'object',method:prefs.tracking};
    if(stage==='skeleton'&&prefs.skeleton==='human_emf')return {kind:'hand',method:prefs.skeleton};
    return null;
  }
  function comparisonSource30(){
    if(stage==='tracking')return {kind:'object',method:'object_contact_v6_fused'};
    if(stage==='skeleton')return {kind:'hand',method:'human_emf'};
    return null;
  }
  function syncSource30Output(){
    if(snapshot?.externalTrackingReport||imported()){clearSource30Output();return;}
    const choice=comparisonSource30(),clip=currentClip,record=source30Cache[clip];
    if(!choice||!clip||api.getState?.().clip!==clip){clearSource30Output();return;}
    if(!(clip in source30Cache)){clearSource30Output();void loadSource30(clip);return;}
    if(record?.error||!record?.index||record.index.targetRevision!==(snapshot?.targetRevision||'default')){
      clearSource30Output();return;
    }
    const index=record.index,key=JSON.stringify([clip,choice.kind,index.samplingIdentitySha256,
      choice.kind==='object'?index.objectBundleSha256:index.handBundleSha256,
      choice.kind==='object'?index.objectSidecarSha256:index.handSidecarSha256]);
    if(key===source30OutputKey||key===source30PendingKey||key===source30FailedKey)return;
    clearSource30Output();const epoch=++source30OutputEpoch;source30PendingKey=key;
    const loader=window.Source30Preview?.loadVerified;
    if(!loader){source30PendingKey=null;source30FailedKey=key;message='无法校验高频来源，保留原有结果。';return;}
    void loader(index,clip,choice.kind).then(({bundle,sidecar})=>{
      const current=comparisonSource30();
      if(epoch!==source30OutputEpoch||currentClip!==clip||api.getState?.().clip!==clip||
         current?.kind!==choice.kind||current?.method!==choice.method||
         (snapshot?.targetRevision||'default')!==index.targetRevision)return;
      source30PendingKey=null;source30OutputKey=key;source30FailedKey=null;
      api.setSource30MethodOutput?.({clip,method:choice.method,bundle,sidecar,index});
    }).catch(error=>{
      if(epoch!==source30OutputEpoch)return;
      source30PendingKey=null;source30FailedKey=key;api.setSource30MethodOutput?.(null);
      message='高频来源校验失败：'+error.message+'；保留原有结果。';
      const status=$('pipelineMessage');if(status)status.textContent=message;
    });
  }
  // The original comparison cards and the current-node output share one
  // verified high-rate source; no second player or extra scrubber is inserted.
  function renderSource30(){syncSource30Output();}
  async function source30Request(path,body){
    const config=window.REVIEW_SOURCE30_API;
    if(!config?.baseUrl||!config?.token)throw Error('独立 30 Hz 计算服务尚未启动或页面需要刷新');
    const options={headers:{Authorization:'Bearer '+config.token},cache:'no-store'};
    if(body){options.method='POST';options.headers['Content-Type']='application/json';options.body=JSON.stringify(body);}
    let response;try{response=await fetch(config.baseUrl+path,options);}catch{throw Error('无法连接独立 30 Hz 计算服务');}
    const value=await response.json();if(!response.ok)throw Error(value.error||value.message||'30 Hz 请求失败');return value;
  }
  function matchingSource30Job(clip,revision,method){
    if(!clip)return null;
    const local=source30DisplayJob;
    const live=local?.clip===clip&&local.method===method&&local.revision===revision?local.job:null;
    const remote=source30Status?.clip===clip&&source30Status.targetRevision===revision?source30Status.jobs?.[method]:null;
    return live&&(!remote||['submitting','queued','running','loading'].includes(live.status)||!live.id||live.id===remote.id)?live:remote;
  }
  api.getV6Source30Job=(clip,revision)=>matchingSource30Job(clip,revision,'object_contact_v6_fused');
  function renderTrackingNotice(){
    const notice=$('clipNotice');
    if(stage!=='tracking'||!currentClip||snapshot?.loading){
      if(notice.dataset.source30){delete notice.dataset.source30;notice.textContent='';}
      return false;
    }
    const revision=snapshot?.targetRevision||'default',method=prefs.tracking;
    if(imported()){
      const result=snapshot.methods.find(m=>m.id===importedMethods.tracking);
      notice.dataset.source30='1';notice.className='notice';
      notice.textContent=result?.saved?'RGB-D 追踪 · '+result.validFrames+'/'+snapshot.frames+' 帧有位姿':'RGB-D 追踪 · 待计算';
      return true;
    }
    if(/^seg-[0-9a-f]{32}$/.test(currentClip)){
      // Registered segment: the result state comes from the segment results (registry pointers).
      const result=api.getSegmentResult?.(method)||window.REVIEW_UI?.getSegmentResult?.(method);
      notice.dataset.source30='1';notice.className='notice'+(result?.status==='complete'?'':' warn');
      notice.textContent=sourceLabel(method)+' · 30 Hz · '+(result?.status==='complete'
        ?(result.objectValidFrames!=null?result.objectValidFrames+'/'+result.outputFrames+' 帧有位姿':'已完成')
        :(result?.reason||'未计算'));
      return true;
    }
    if(snapshot?.externalTrackingReport){
      notice.dataset.source30='1';notice.className='notice';
      notice.textContent=method==='object_contact_v7_new'?'HOT3D · V7 新版 · 30 Hz · 视觉评测已完成':'HOT3D · 当前仅有新版 V7 的视觉评测';
      return true;
    }
    const job=matchingSource30Job(currentClip,revision,method);
    const record=source30Cache[currentClip];
    const index=record?.index?.targetRevision===revision?
      (isV7(method)?record.v7Indices?.[method]:record.index):null;
    const methodLabel=method==='object_contact_v6_fused'?'V6':method==='object_contact_v7'?'V7 旧版':method==='object_contact_s1_sam2gd'?'S1 SAM2.1':method==='object_contact_s2_fpose'?'S2 FoundationPose':method==='object_contact_s12_fused'?'S12 融合':'V7 新版';
    const labels={submitting:'正在提交',queued:'排队中',running:'计算中',loading:'正在读取结果',failed:'计算失败',needs_input:'缺少输入'};
    const detail=labels[job?.status];
    const frames=index&&index.sourceExposureFrames!=null?
      ' · '+index.objectValidFrames+'/'+index.outputFrames+' 帧有位姿':'';
    const text=detail?detail+(job.message?' · '+job.message:''):
      index?(index.objectValidFrames===0?'计算结束，未找到有效位姿':'已完成')+frames:
      job?.status==='complete'?'已计算 · 正在核验产物':'待计算';
    const kind=['failed','needs_input'].includes(job?.status)||(!detail&&index?.objectValidFrames===0)?' warn':'';
    notice.dataset.source30='1';notice.className='notice'+kind;
    notice.textContent=methodLabel+' · 30 Hz · '+text;
    return true;
  }
  api.renderTrackingNotice=renderTrackingNotice;

  async function refreshSource30Status(){
    if(imported()||stage!=='tracking'||!currentClip||snapshot?.loading||source30StatusPending||!window.REVIEW_SOURCE30_API?.baseUrl)return;
    const clip=currentClip;
    source30StatusPending=true;
    try{
      const status=await source30Request('/api/source30/jobs?clip='+encodeURIComponent(clip));
      if(currentClip!==clip||status.clip!==clip)return;
      const old=source30Status?.clip===clip?source30Status.jobs:null;
      source30Status=status;
      const priorV6=old?.object_contact_v6_fused,currentV6=status.jobs?.object_contact_v6_fused;
      if(['id','targetRevision','status','progress','message'].some(key=>priorV6?.[key]!==currentV6?.[key]))
        api.refreshMethodJobs?.();
      const record=source30Cache[clip];
      if(record&&Object.entries(status.jobs||{}).some(([method,job])=>{
        const index=isV7(method)?record.v7Indices?.[method]:record.index;
        return job.status==='complete'&&index?.jobId!==job.id&&old?.[method]?.status!=='complete';
      }))void loadSource30(clip,true);
      renderTrackingNotice();
    }catch{/* The local submission and verified published index still describe this page. */}
    finally{source30StatusPending=false;}
  }

  async function runSource30(tracking=null){
    const v7=isV7(tracking),clip=currentClip;
    if(source30Job||submitting){
      if(v7&&!source30Job?.affectedMethodIds?.includes(tracking)&&!submitting)
        api.setV7Job?.(clip,{status:'failed',message:'已有来源计算，请等待完成后再运行 V7。'},tracking);
      return;
    }
    if(!v7&&tracking!=='object_contact_v6_fused'&&!desiredSource30())return;
    if(!clip||snapshot?.loading)return;
    const revision=api.getPipelineSnapshot().targetRevision||'default';
    const selectedMethod=tracking||'object_contact_v6_fused';
    const v6Body={clip,tracking:'object_contact_v6_fused',skeleton:'human_emf',targetRevision:revision};
    const v7Body={clip,tracking,targetRevision:revision};
    let preparing=false;
    const publish=job=>{
      source30DisplayJob={clip,method:selectedMethod,revision,job};
      if(v7&&currentClip===clip&&(api.getPipelineSnapshot().targetRevision||'default')===revision)
        api.setV7Job?.(clip,job,tracking);
      if(currentClip===clip&&(api.getPipelineSnapshot().targetRevision||'default')===revision){
        if(!v7)api.refreshMethodJobs?.();
        if(stage!=='tracking')message=job.message||'正在提交计算。';
        renderInspector();
      }
    };
    const fail=error=>{source30Job=null;publish({status:'failed',message:error.message});};
    const matches=job=>job.clip===clip&&job.targetRevision===revision&&(!v7||preparing||job.affectedMethodIds?.includes(tracking));
    const poll=async()=>{
      if(!source30Job)return;
      try{
        const job=await source30Request('/api/jobs/'+encodeURIComponent(source30Job.id));
        if(!matches(job))throw Error('计算任务与当前方法不一致。');
        source30Job=job;await update(job);
      }catch(error){fail(error);}
    };
    const update=async job=>{
      if(['queued','running'].includes(job.status)){
        publish(preparing?{...job,message:'正在补算同片段 V6 30 Hz 来源；完成后自动计算 V7。 '+(job.message||'')}:job);
        source30Timer=setTimeout(poll,1000);return;
      }
      if(preparing){
        if(job.status!=='complete'){source30Job=null;publish({...job,message:'V7 前置来源未完成：'+(job.message||'计算失败')});return;}
        await loadSource30(clip,true);
        if(source30Cache[clip]?.index?.targetRevision!==revision){source30Job=null;publish({status:'failed',message:'V6 来源计算完成，但无法读取匹配的 30 Hz 结果。'});return;}
        preparing=false;publish({status:'submitting',message:'30 Hz 来源已就绪，正在提交 V7。'});
        const next=await source30Request('/api/source30',v7Body);
        if(!matches(next))throw Error('V7 任务与当前片段不一致。');
        source30Job=next;await update(next);return;
      }
      let result=job;
      if(job.status==='complete'&&currentClip===clip){
        if(v7){
          publish({...job,status:'loading',message:''});
          await loadSource30(clip,true);
          if(!await api.refreshV7?.(clip,job.id,tracking))result={...job,message:'结果已保存，刷新页面可读取回放。'};
        }else{await loadSource30(clip,true);await api.loadHand03?.(clip,true);}
      }
      source30Job=null;publish(result);
    };
    submitting=true;publish({status:'submitting',message:v7?'正在检查 V7 前置来源。':'正在提交 02／03 30 Hz 计算。'});
    try{
      if(v7){
        await loadSource30(clip);
        preparing=source30Cache[clip]?.index?.targetRevision!==revision;
      }
      const job=await source30Request('/api/source30',v7&&!preparing?v7Body:v6Body);
      if(!matches(job))throw Error('计算任务与当前方法不一致。');
      source30Job=job;await update(job);
    }catch(error){fail(error);}
    finally{submitting=false;renderInspector();}
  }
  // 02／03 8 Hz comparison: retired with V6 (2026-11-30); existing results stay viewable, nothing is submitted.
  async function runSource8(){message='02／03 8 Hz 对照已随 V6 退役，不再提交计算；已有结果仍可查看。';renderInspector();}
  api.runSource30Method=id=>{
    // Retired 02 methods (no longer in the registry) are not submitted to the old 30 Hz path.
    if(stage==='tracking'&&window.EgoWorkflowMethods?.catalog&&!window.EgoWorkflowMethods.entry('tracking',id))return false;
    if(registeredClip())return false;          // registered segments: api.runSegmentMethod (/api/batches)
    if(stage==='tracking'&&tracking30Ids.includes(id)){void runSource30(id);return true;}
    if(id===source8Skeleton){void runSource8();return true;}
    const selected=stage==='tracking'?prefs.tracking:stage==='skeleton'?prefs.skeleton:null;
    if(id!==selected||!desiredSource30())return false;
    void runSource30();return true;
  };
  function retargetId(){return prefs.robot==='wujihand2_left'&&prefs.skeleton==='human_emf'&&prefs.retarget==='robot_topo'?'robot_topo_emf':prefs.retarget;}
  function selectedPhysical(){return data.physics?.[currentClip];}
  function sourceMatches(record){return Boolean(record&&record.sourceBundle===snapshot?.sourceBundle&&(record.targetRevision||'default')===(snapshot?.targetRevision||'default'));}
  function physicalCompatible(m){
    const augmentation=(stage==='improve'||stage==='output')&&prefs.augmentationEnabled&&localPlacementTarget('improve',prefs);
    const selected=pipelineSelection(),variant=selected.augmentationVariant;
    const physicalPrefs=augmentation?{...selected,sceneSet:'native_local',scene:variant}:selected;
    if(m.engine==='isaac'&&(augmentation?m.augmentationVariant!==variant:Boolean(m.augmentationVariant)))return false;
    if(!window.EgoObjectPriorMatches?.(m.sceneConfig?.objectPhysicsPrior||m.initialStateBinding?.objectPhysicsPrior))return false;
    if(!['deployment','source_scene','native_local'].includes(physicalPrefs.sceneSet)||physicalPrefs.object!=='recorded')return false;
    if(physicalPrefs.sceneSet==='native_local'&&!isIsaac(prefs))return false;
    if(m.engine==='isaac'&&!window.EgoNativeScene?.matches(m,physicalPrefs))return false;
    const contract=m.currentContract;
    // Historical names cannot upgrade an older numerical recipe into a current solver.
    if(!contract||!m.canonicalRecipeId||!['R0','contact','cem'].includes(contract.solver))return false;
    if(contract.solver!=='R0'&&(contract.correctionProfile!==prefs.correctionProfile||contract.referencePolicy!==prefs.referencePolicy||contract.prefixPolicy!==prefs.prefixPolicy))return false;
    if(contract.solver==='cem'&&contract.proposal!==prefs.proposal)return false;
    if(!runtimeMatches(m)||m.engine==='isaac'&&(m.sourceMethod||'R0_source')!==prefs.sourceMethod)return false;
    return m.embodiment===prefs.robot&&m.sourceTracking===prefs.tracking&&m.sourceHand===prefs.skeleton&&(m.sourceRetarget||'robot_topo')===prefs.retarget&&m.engine===prefs.engine&&(physicalPrefs.object==='recorded'||physicalPrefs.object===(m.objectId||'white_cup_2'));
  }
  function currentPhysicalMethods(){
    const parent=selectedPhysical(),rows=[...(parent?.methods||[]),...(data.nativeSceneExecutions?.[currentClip]||[])],seen=new Set();
    return rows.map(row=>({...row,sourceBundle:row.sourceBundle||row.sourceBinding?.sourceBundle||parent?.sourceBundle,targetRevision:row.targetRevision||row.sourceBinding?.targetRevision||'default'})).filter(m=>{
      if(!physicalCompatible(m)||m.sourceBundle!==snapshot?.sourceBundle||m.targetRevision!==(snapshot?.targetRevision||'default'))return false;
      const identity=[m.executionId||m.canonicalRecipeId||m.clean,m.id,m.sceneConfigHash].join('|');if(seen.has(identity))return false;seen.add(identity);return true;
    });
  }
  function currentRetargets(){const baseline=pipelineSelection('retarget');return (data.retargets?.[currentClip]||[]).filter(r=>(r.engine!=='isaac'||window.EgoObjectPriorMatches?.(r.sceneConfig?.objectPhysicsPrior))&&runtimeMatches(r)&&r.sourceBundle===snapshot?.sourceBundle&&r.sourceTracking===prefs.tracking&&r.sourceHand===prefs.skeleton&&r.embodiment===prefs.robot&&(r.engine!=='isaac'||(r.sourceMethod||'R0_source')===prefs.sourceMethod)&&r.method===retargetId()&&(!(r.embodiment==='fr3_sharpa_right'||baseline.sceneSet==='native_local')||window.EgoNativeScene?.matches(r,baseline)));}
  function sceneSelectionMatches(actual,selected=pipelineSelection()){if((stage==='improve'||stage==='output')&&selected.augmentationEnabled&&localPlacementTarget('improve',selected)){return Boolean(actual)&&actual.seed===selected.seed&&actual.augmentationVariant===selected.augmentationVariant&&
        (actual.scene===selected.augmentationVariant||actual.sceneSet===selected.sceneSet);}return selected.sceneSet==='native_local'?actual?.sceneSet==='native_local'&&actual.scene===selected.scene&&actual.seed===selected.seed&&actual.environment===selected.environment:actual?.sceneSet!=='native_local'&&(!actual?.sceneSet||actual.sceneSet===selected.sceneSet)&&(actual?.seed===undefined||actual.seed===selected.seed);}
  function retargetLabel(record){return record.embodiment==='fr3_sharpa_right'?'功能重求解 · Sharpa命名29维':record.label?.startsWith('自动依赖')?(prefs.retarget==='robot_direction'?'方向向量法 · 重定向画面':'TopoRetarget · 重定向画面'):record.label;}
  function chosenMethod(){return stage==='tracking'||stage==='skeleton'?selectedInput(stage):stage==='retarget'&&prefs.robot==='wujihand2_left'?retargetId():null;}
  function segmentSource04(){
    // Registered segments (seg-…): 04 lists its frozen source per selection in SOURCE_PHYSICS_INDEX.
    if(!/^seg-[0-9a-f]{32}$/.test(currentClip||''))return null;
    const primary=window.SOURCE_PHYSICS_INDEX?.clips?.[currentClip];
    return [primary,...(primary?.variants||[])].filter(Boolean).find(row=>row.segment===true&&['tracking','skeleton'].every(k=>row.selections?.[k]===prefs[k]))||null;
  }
  function sourceBindingFor04(){
    const segment=segmentSource04();
    if(/^seg-/.test(currentClip||''))return {sourceBundle:segment?.sourceBinding?.sourceBundle,sourceManifestSha256:segment?.sourceBinding?.sourceManifestSha256,
      trackingGridSha256:segment?.sourceBinding?.trackingComponent?.gridSha256};
    if(!(currentClip in source30Cache))void loadSource30(currentClip);
    const high=source30Cache[currentClip];
    if(tracking30Ids.includes(prefs.tracking)&&['human_sdk','human_emf',...hand03Skeletons].includes(prefs.skeleton)&&high?.source04Binding&&high.index.targetRevision===(snapshot?.targetRevision||'default')){
      const selected=isV7(prefs.tracking)?high.v7Indices?.[prefs.tracking]:high.index;
      return {...high.source04Binding,trackingGridSha256:selected?.objectSidecarSha256};
    }
    return {sourceBundle:snapshot?.sourceBundle,sourceManifestSha256:data.clips?.[currentClip]?.sourceManifestSha256};
  }
  function selectedSourceSnapshot(){const primary=window.SOURCE_PHYSICS_INDEX?.clips?.[currentClip];return [primary,...(primary?.variants||[])].filter(Boolean).reverse().find(row=>(row.snapshotCache?.object?.geometry_m?.type==='fixed_plane'||window.EgoObjectPriorMatches?.(row.snapshotCache?.object?.physicsPrior))&&['tracking','skeleton'].every(k=>row.selections?.[k]===prefs[k])&&row.sourceBinding?.sourceBundle===sourceBindingFor04().sourceBundle&&row.sourceBinding?.sourceManifestSha256===sourceBindingFor04().sourceManifestSha256&&row.sourceBinding?.trackingComponent?.gridSha256===sourceBindingFor04().trackingGridSha256)||null;}
  let comparisonKey='',comparisonRows=[],comparisonRequest=0;
  function sourceComparisonKey(){
    const source=selectedSourceSnapshot();
    return JSON.stringify([currentClip,source?.sourceID,source?.sourceManifestSha256,sourceRuntime.engine,sourceRuntime.isaacVersion,prefs.executionLocation]);
  }
  function currentComparisonRows(){return comparisonKey===sourceComparisonKey()?comparisonRows:[];}
  async function refreshSourceComparison(force=false){
    const catalog=window.Source04Comparison;
    if(!catalog||!currentClip)return;
    const key=sourceComparisonKey();
    if(!force&&key===comparisonKey)return;
    if(key!==comparisonKey){comparisonRows=[];comparisonKey=key;}
    const request=++comparisonRequest;
    try{
      const {rows}=await catalog.load(selectedSourceSnapshot(),currentClip,pipelineSelection('source_physics'));
      if(request!==comparisonRequest||key!==sourceComparisonKey())return;
      if(JSON.stringify(rows)===JSON.stringify(comparisonRows))return;
      comparisonRows=rows;
      bindNodePreview();renderNodes();
      if(stage==='source_physics')renderInspector();
    }catch{
      if(request===comparisonRequest&&key===sourceComparisonKey())comparisonKey='';
    }
  }
  function bindNodePreview(){
    const node=stages.find(s=>s.id===stage),source=stage==='source_physics'&&prefs.sourceMethod===abcMethod?abcDisplaySource(selectedSourceSnapshot()):selectedSourceSnapshot();
    if(stage==='source_physics'&&prefs.sourceMethod===abcMethod){
      const {records,batch}=abcProcessRecords(source);
      const c=records.C,video=c?.cleanVideo;
      const sameSource=source&&['A','B','C'].every(letter=>{
        const r=records[letter];
        return r?.sourceID===source.sourceID&&r?.sourceManifestSha256===source.sourceManifestSha256&&
          r?.trackingGridSha256===source.sourceBinding?.trackingComponent?.gridSha256;
      });
      const executed=sameSource&&records.A?.handoffReady===true&&(records.B?.handoffReady===true||(archiveSelected()&&records.B?.frozenReplayMatched===true))&&
        !abcReceiptStale('C',records)&&c?.abcStage==='C'&&c.resultKind==='native_hand'&&c.actualExecuted===true&&c.physicsSteps>0;
      const clock=video?.sourceTimesS;
      const available=executed&&video?.kind==='native_hand_actual_only'&&video.sourceID===source.sourceID&&
        video.sourceManifestSha256===source.sourceManifestSha256&&video.url&&video.outputHz>0&&
        Array.isArray(clock)&&clock.length>0&&clock.length===video.frames&&
        clock.every((t,i)=>Number.isFinite(t)&&(!i||t>clock[i-1]));
      const media=available?{kind:'abc_native_hand',url:new URL('../'+video.url,document.baseURI).href,
        sourceID:source.sourceID,sourceManifestSha256:source.sourceManifestSha256,clip:currentClip,
        outputHz:video.outputHz,maxHold:1/video.outputHz,sourceEndS:clock.at(-1),diagnostic:c.handoffReady!==true,
        completedFullSource:c.assessment?.completeNativeExecution===true,
        frames:clock.map((t,i)=>[t,i/video.outputHz,true,null])}:null;
      let reason='等待当前来源的 C 实际执行。';
      if(executed)reason=c.cleanExportMessage||'C 已有物理记录，尚无实际手物视频。';
      else if(c?.status==='running')reason='C 正在计算，实际手物视频将在导出后显示。';
      else if(records.A&&records.A.handoffReady!==true)reason=records.A.status==='running'?'A 正在计算。':(abcGeometryBlocker(records.A)||'A 尚未通过交接')+'，当前来源未启动 C。';
      else if(records.B&&records.B.handoffReady!==true)reason=records.B.status==='running'?'B 正在计算。':'B 尚未通过交接，当前来源未启动 C。';
      else if(c?.message||batch?.message)reason=c?.message||batch.message;
      api.setPipelinePreview?.({stage,method:abcMethod,label:'04 · C 整手物理复现',media,
        emptyLabel:executed?'待导出':'暂无 C 输出',emptyReason:reason,outputHz:media?.outputHz});
      return;
    }
    let preview;
    const nativeFingerprint=window.SOURCE_PHYSICS_INDEX?.runtimeAdapters?.isaac61?.executorFingerprint,nativePhysicsFingerprint=window.SOURCE_PHYSICS_INDEX?.runtimeAdapters?.isaac61?.physicsFingerprint;
    const native=prefs.sourceMethod===placementMethod&&placementVersion==='current'?source?.physicsResults?.filter(row=>row.engine===sourceRuntime.engine&&(row.executionLocation||'remote')===prefs.executionLocation&&row.isaacVersion===sourceRuntime.isaacVersion&&row.method===placementMethod&&(row.sourceScene||'recorded')==='recorded'&&(row.algorithm||row.contactController)===placementAlgorithm&&row.actualExecuted===true&&row.sourceID===source.sourceID&&row.sourceManifestSha256===source.sourceManifestSha256&&(!nativeFingerprint||row.executorBinding?.executorFingerprint===nativeFingerprint||nativePhysicsFingerprint&&row.physicsFingerprint===nativePhysicsFingerprint)).at(-1):null;
    if(stage==='source_physics'&&prefs.sourceOutput!=='geometry'&&native?.preview?.actual_source_physics)preview=native.preview.actual_source_physics;
    if(stage==='source_physics'&&prefs.sourceOutput!=='geometry'&&native?.surfaceReplay?.actualVideoUrl&&preview)preview={...preview,url:native.surfaceReplay.actualVideoUrl};
    if(stage==='source_physics'&&prefs.sourceOutput==='geometry'&&source?.geometryReplay?.videoUrl&&source.geometryReplay.outputHz===30){const start=Number(api.getOutputPreviewData?.(prefs)?.frames?.[0]?.time_s);if(Number.isFinite(start))preview={url:source.geometryReplay.videoUrl,maxHold:.035,frames:Array.from({length:source.geometryReplay.frameCount},(_,i)=>[start+i/30,i/30,true])};}
    let media=preview?{...preview,url:new URL('../'+preview.url,document.baseURI).href,clip:currentClip,sourceID:source.sourceID,sourceManifestSha256:source.sourceManifestSha256,geometric:prefs.sourceOutput==='geometry',outputHz:native?.outputContract?.outputHz,completedFullSource:native?.completedFullSource===true,viewpointLabel:native?.outputContract?.offlineStateIllustrationFrames>0?'仿真观察视角 · 正交投影':'仿真观察视角'}:null;
    if(stage==='source_physics'){
      const row=!historicalPlacement()&&prefs.sourceMethod===placementMethod?currentComparisonRows().find(item=>item.name===prefs.sourceMethod):null;
      const actualVideo=row?.assets?.video;
      const main=!actualVideo&&row?.mainReplay?.schema==='source04-main-replay-v1'&&row.assets?.mainVideo?row.mainReplay:null;
      const url=row?.currentUnified&&row.actualExecuted===true
        ?window.Source04Comparison?.artifact(actualVideo||row.assets?.mainVideo):null;
      const start=main?.sourceStartS??row?.sourceStartS??source?.sourceBinding?.interval_s?.[0];
      const count=main?.actualFrames??row?.frames;
      if(url&&Number.isFinite(start)&&Number.isSafeInteger(count)&&count>0){
        media={url,clip:currentClip,sourceID:source.sourceID,sourceManifestSha256:source.sourceManifestSha256,
          outputHz:30,maxHold:1/30,diagnostic:row.diagnosticOnly===true,
          completedFullSource:row.status==='complete'&&!main,
          originalPoseReplay:false,actualFrameCount:count,
          referenceContinuationSourceS:row.referenceContinuation?.started?row.referenceContinuation.startSourceS:null,
          frames:Array.from({length:count},(_,i)=>[start+i/30,i/30,true,null])};
      }
    }
    if(stage==='source_physics'&&historicalPlacement()){
      const row=historicalPlacementRow();
      if(row&&Number.isFinite(row.startS)&&Number.isSafeInteger(row.frames)&&row.frames>0){
        media={url:new URL('../'+row.videoUrl,document.baseURI).href,clip:currentClip,sourceID:row.sourceID,
          sourceManifestSha256:row.sourceManifestSha256,outputHz:30,maxHold:1/30,completedFullSource:row.completed,
          diagnostic:true,viewpointLabel:'历史 '+row.version+' · 原始来源',frames:Array.from({length:row.frames},(_,i)=>[row.startS+i/30,i/30,true,null])};
      }
    }
    const retargets=currentRetargets(),physicalMethod=stage==='improve'&& !localPlacementTarget(stage,prefs)?prefs.improve:prefs.physics;
    const actual05=stage==='retarget'&&localPlacementTarget(stage,prefs);
    const targetRecord=actual05?currentPhysicalMethods().filter(row=>row.id==='R0').at(-1):stage==='retarget'?(retargets.find(row=>row.id===prefs.retargetPreview)||retargets.at(-1)):['physics','improve'].includes(stage)?currentPhysicalMethods().filter(row=>row.id===physicalMethod).at(-1):null;
    const targetVideo=stage==='retarget'&&!actual05?targetRecord?.previewVideo:targetRecord?.clean;
    if(targetVideo&&targetRecord?.preview?.frames)media={...targetRecord.preview,url:new URL(targetVideo,document.baseURI).href,clip:currentClip,
      sourceID:targetRecord.executionId||'selected_target_reference',kind:stage==='retarget'&&!actual05?'target_geometry':'target_physics',
      geometric:stage==='retarget'&&!actual05,completedFullSource:targetRecord.fullHorizon===true};
    // The 05 node renders the recorded 30 Hz target execution without a resampled
    // media row, so the preview strip must report the node's own output rate
    // (recorded in target05-trace.js) instead of the 04 analysis cadence.
    const trace05=stage==='retarget'&&!media?boundTarget05Trace():null;
    const output05Hz=trace05&&Number(trace05.render?.fps)>0?Number(trace05.render.fps):null;
    api.setPipelinePreview?.({stage,method:stage==='input'?'human_sdk':stage==='source_physics'?prefs.sourceMethod:chosenMethod(),label:stage==='source_physics'?sourceMethodLabel(prefs.sourceMethod):(STAGE_NUMBER[node.id]||String(stages.indexOf(node)+1).padStart(2,'0'))+' · '+node.title,media,outputHz:output05Hz});
  }
  function localPlacementTarget(node,selection){
    return ['retarget','improve'].includes(node)&&isIsaac(selection)&&selection.executionLocation==='local'&&selection.isaacVersion==='6.1.0'&&selection.sourceMethod===placementMethod;
  }
  let inspectedPlan=null;
  function planKey(nodeStage,selection){
    const fields={input:[],tracking:['tracking','outputHz'],skeleton:['skeleton','outputHz'],
      source_physics:['tracking','skeleton','sourceMethod','outputHz','executionLocation','placementVersion']}[nodeStage];
    const values=fields?fields.map(key=>selection[key]):selection;
    const high=source30Cache[currentClip];
    const selectedTrack=isV7(selection.tracking)?high?.v7Indices?.[selection.tracking]:high?.index;
    const upstream=nodeStage==='source_physics'
      ?[high?.index?.handBundleSha256,selectedTrack?.objectSidecarSha256,snapshot?.targetRevision]:null;
    return JSON.stringify([nodeStage,currentClip,window.EgoSegmentReference?.(currentClip)?.segmentRevision,values,upstream]);
  }
  function executionBlock(allMethods=false,nodeStage=stage,selection=prefs){
    const publication=api.inputPublication?.(currentClip);
    if(nodeStage!=='input'&&publication&&publication.state!=='ready')
      return publication.reason||'01 正在准备交付，请稍候';
    if(nodeStage==='retarget'||nodeStage==='output')selection=pipelineSelection(nodeStage,selection);
    if(imported()&&!['source_physics','objects','scene','output'].includes(nodeStage)){
      if(nodeStage==='input')return '';
      if(importedMethods[nodeStage]&&selection[nodeStage]!==importedMethods[nodeStage])return '当前录制缺少所选方法的输入，可选择本节点的 RGB-D 方法。';
      if(importedMethods[nodeStage])return snapshot.loading?'正在读取录制观测':window.REVIEW_COMPUTE_API?.baseUrl?'':'本地计算服务未连接';
      return nodeStage==='objects'?'已绑定录制模型 · 预览':'当前导入录制提供 01–03 与 02 录制网格预览';
    }
    if(snapshot?.externalTrackingReport&&nodeStage!=='input')return '公开录制评测 · 已保存的结果可查看';
    if(['retarget','improve'].includes(nodeStage)&&selection.sourceMethod===placementMethod&&historicalPlacement())
      return '当前 04 选择的是历史回放，05／08 不会改用其他 04 输出。请切回 v4 · 当前计算并验收。';
    if(nodeStage==='tracking'&&isV7(selection.tracking)){
      const method=snapshot?.methods?.find(m=>m.id===selection.tracking);
      return method?.computable?'':'请检查本机计算服务、片段和目标配置。';
    }

    if(source8Selected(nodeStage,selection))return !snapshot||snapshot.loading?'正在读取录制与缓存':!window.REVIEW_COMPUTE_API?.baseUrl?'02／03 本机计算服务未连接':'';
    if(inspectedPlan?.key===planKey(nodeStage,selection)&&inspectedPlan.reason)return inspectedPlan.reason;
    const registered=window.EgoSegmentReference?.(currentClip)?.clip.startsWith('seg-');
    if(registered&&['tracking','skeleton'].includes(nodeStage))return '';
    if(nodeStage==='improve'&&localPlacementTarget(nodeStage,selection)&&allMethods)return '本地 08 请先选择一种场景增广。';
    if(['retarget','physics','improve'].includes(nodeStage)&&isIsaac(selection)&&selection.executionLocation==='local'&&!localPlacementTarget(nodeStage,selection))return '本地05需要 Isaac Sim 6.1 录制场景中「04 原动作 · 动力学扶正与放置」的合格回执。';
    if(nodeStage==='source_physics'){
      if(selection.sourceMethod===placementMethod&&historicalPlacement())return '历史版本使用原始执行回执。选择 v4 · 当前计算可提交新任务。';
      const reason=sourceMethodBlock(selection);
      // Registered segments: the 8796 batch gate (04 source04_seg_source.batch_gate) checks that the
      // selected 02/03 results are current; the old-clip 30 Hz trajectory cache does not apply.
      if(/^seg-[0-9a-f]{32}$/.test(currentClip||''))return reason;
      if(!reason&&selection===prefs&&currentClip&&!(currentClip in source30Cache))return '正在读取 02 的 30 Hz 轨迹。';
      if(!reason&&selection===prefs&&currentClip&&source30Cache[currentClip]
        &&!sourceBindingFor04().trackingGridSha256&&selectedSourceSnapshot()?.snapshotCache?.object?.geometry_m?.type!=='fixed_plane')
        return source30Cache[currentClip]?.error||('当前 02 轨迹与所选目标版本不符（轨迹 '+(source30Cache[currentClip]?.index?.targetRevision||'未知')+'，所选 '+(snapshot?.targetRevision||'default')+'）。');
      if(nodeStage==='source_physics'||reason)return reason;
    }
    if(!snapshot||snapshot.loading)return '正在读取录制与缓存';
    if(nodeStage==='input')return '';

    if(nodeStage==='objects'&&window.EgoSegmentReference?.(currentClip))return '';
    if(nodeStage==='objects')return '可替换对象配置；新对象的接触／动作需重新求解';
    if(nodeStage==='scene'&&window.EgoSegmentReference?.(currentClip))return '';
    if(nodeStage==='output'&&window.EgoSegmentReference?.(currentClip))return '';
    if(nodeStage==='scene'){const reason=window.EgoNativeScene?.validate(selection)||(!window.EgoNativeScene?'本地场景模块尚未载入':'');if(reason)return reason;}
    if(nodeStage==='retarget'&&selection.sceneSet==='native_local'){const reason=window.EgoNativeScene?.validate(selection)||(!window.EgoNativeScene?'本地场景模块尚未载入':'');if(reason)return reason;}
    if(nodeStage==='output'&&selection.output==='workflow')return '';
    if(['physics','improve','output'].includes(nodeStage)&&selection.output!=='workflow'&&selection.output!=='interaction'){
      if(selection.sceneSet==='native_local'){const reason=window.EgoNativeScene?.validate(selection)||(!window.EgoNativeScene?'本地场景模块尚未载入':'');if(reason)return reason;}
      else if(!['deployment','source_scene'].includes(selection.sceneSet||'deployment'))return '所选新场景尚未执行；请先在07采用本体默认环境，或接通新场景求解。';
      if((selection.object||'recorded')!=='recorded')return '替换物体尚未重解；请先在06采用录制原物体。';
    }
    if(nodeStage==='retarget'&&(selection.object||'recorded')!=='recorded')return '新目标物体尚未接通重定向求解；请在06使用录制原物体。';
    if(nodeStage!=='skeleton'&&!tracking30Ids.includes(selection.tracking))return '所选追踪方法尚无通用计算器';
    if(nodeStage==='skeleton'&&hand03Skeletons.includes(selection.skeleton))return method(selection.skeleton)?.saved?'':'该片段尚无 03 清洗手型结果；随 03 的 30 Hz 计算一起生成。';
    if(nodeStage!=='tracking'&&!['human_sdk','human_emf'].includes(selection.skeleton)&&!(nodeStage==='source_physics'&&hand03Skeletons.includes(selection.skeleton)))return '该手型尚未接入自动计算';
    if(['retarget','physics','improve','output'].includes(nodeStage)){
      if(!['wujihand2_left','fr3_sharpa_right'].includes(selection.robot))return '该本体的同源重定向尚未接入';
      if(selection.robot==='fr3_sharpa_right'&&selection.retarget!=='robot_topo')return 'Sharpa当前仅接通物体相对功能重求解；方向法尚未接通。';
      if(selection.skeleton==='human_emf'&&selection.retarget!=='robot_topo')return '缺少计算包：EMF手型的方向法求解器';
    }
    if(nodeStage==='improve'&&localPlacementTarget(nodeStage,selection))return selection.augmentationEnabled?'':'请先启用 08 增广。';
    if(['physics','improve','output'].includes(nodeStage)&&!(nodeStage==='output'&&selection.output==='interaction')){
      if(!(selection.robot==='wujihand2_left'&&selection.engine==='mujoco')&&!isIsaac(selection))return '本体与后端不匹配：Wuji使用MuJoCo，FR3＋Sharpa使用Isaac。';
      if(isIsaac(selection)&&!allMethods&&(nodeStage==='physics'?selection.physics:selection.improve)!=='R0')return 'Isaac当前已接通命名29维重定向与R0原生回放；接触修正和CEM尚未接通，不会用MuJoCo结果替代。';
      if(!allMethods&&!['R0','contact','cem'].includes(nodeStage==='physics'?selection.physics:selection.improve))return '该求解器暂无执行入口';
      if(selection.object!=='recorded'&&selection.object!=='white_cup_2')return '新对象替换的物理求解尚未接入';
    }
    return '';
  }
  function executionOffer(allMethods=false,nodeStage=stage){
    if(['retarget','physics','improve'].includes(nodeStage)&&prefs.engine==='mujoco'&&prefs.executionLocation==='remote')return {block:'远程MuJoCo执行器未接通；不会自动在本地执行。',changes:{},note:'当前MuJoCo仅支持本地计算。'};
    const block=executionBlock(allMethods,nodeStage);
    return {block,changes:{},note:block};
  }
  function renderNodeActions(){
    const busy=submitting||['queued','running'].includes(dependencyBatch?.status);
    for(const s of stages){const run=$('pipelineNodeRun-'+s.id);if(!run||s.id==='object_model')continue;if(s.id==='source_physics'){run.disabled=busy||Boolean(executionBlock(false,s.id))||!sourceMethodAvailable(prefs.sourceMethod);run.textContent=busy?'计算中…':'计算';run.title='使用当前02／03输入执行04，复用匹配缓存';continue;}const offer=executionOffer(s.id==='improve'&&prefs.improveScope==='all',s.id);run.disabled=busy||Boolean(offer.block)||(s.id==='improve'&&!prefs.augmentationEnabled);run.title=offer.note||(s.id==='input'?'重新读取并检查当前录制输入':'补齐上游依赖并复用有效缓存');run.textContent=s.id==='input'?'检查输入':(s.id==='objects'||s.id==='scene'&&!['deployment','native_local'].includes(prefs.sceneSet))?'计算待接入':Object.keys(offer.changes).length?'切换并计算':'计算';}
  }
  const archivedParams=new URLSearchParams(location.search);
  let archivedReplayClip=archivedParams.get('abcReplay')==='patch_b23'?archivedParams.get('clip'):null;
  function archiveSelected(){return canReplayArchive()&&archivedReplayClip===currentClip;}
  function rememberArchiveBatch(batch){
    if(batch?.pipeline?.selection?.abcArchiveReplay!=='patch_b23'||!batch.clips?.includes(currentClip))return;
    const u=new URL(location.href);
    u.searchParams.set('abcBatch',batch.id);
    history.replaceState(null,'',u);
    try{localStorage.setItem(batchKey+'.patch_b23.'+currentClip,batch.id);}catch{}
  }
  let lastArchiveLookup=null;
  function abcDisplaySource(source){
    if(!archiveSelected())return source;
    const batch=dependencyBatch;
    const target=new URLSearchParams(location.search).get('abcBatch')||localStorage.getItem(batchKey+'.patch_b23.'+currentClip);
    if(target&&target!==batch?.id&&lastArchiveLookup!==target&&!submitting&&!['queued','running'].includes(batch?.status)){
      lastArchiveLookup=target;
      void restoreArchiveView();
    }
    const entry=batch?.entries?.find(row=>row.clip===currentClip&&row.sourceMethod===abcMethod);
    const anchor=entry?.abcSteps?.[0]||entry?.abcCurrentStep;
    if(batch?.pipeline?.selection?.abcArchiveReplay!=='patch_b23'||anchor?.archiveReplay!=='patch_b23'||
      !anchor.sourceID||!anchor.sourceManifestSha256)return null;
    return {sourceID:anchor.sourceID,sourceManifestSha256:anchor.sourceManifestSha256,sourceBinding:{tracking:anchor.tracking,skeleton:anchor.skeleton}};
  }
  function canReplayArchive(){return !imported()&&currentClip==='normal-5'&&prefs.tracking==='object_contact_v6_fused'&&prefs.skeleton==='human_emf'&&prefs.executionLocation==='local'&&prefs.sourceMethod===abcMethod;}
  function choose(key,value){
    if(key==='executionLocation'&&!['local','remote'].includes(value))return;
    if(api.getState().clip!==currentClip)sync(true);
    if(key==='augmentationEnabled' ? typeof value!=='boolean' : typeof value!=='string'||value.length>120)return;
    if(key==='sourceOutput')value='actual';
    if(key==='sourceScene'||key==='sourceMethod'&&!validSourceMethod(value))return;
    if(prefs[key]===value)return;
    $('pipelinePackagePlan').hidden=true;
    prefs[key]=value;if(['tracking','skeleton'].includes(key))setTimeout(()=>window.dispatchEvent(new CustomEvent('ego-pipeline-selection',{detail:{key,value}})),0);if(key==='executionLocation'){$('pipelineExecutionLocation').value=value;message='物理计算位置已改为'+(value==='local'?'本地 GPU':'远程 GPU')+'；不会自动改用其他位置。';}
    if(['tracking','skeleton','executionLocation','sourceMethod'].includes(key)){try{const url=new URL(location.href);url.searchParams.set(key,value);history.replaceState(null,'',url);}catch{}}
    if(key==='sceneSet'&&value==='native_local'&&!window.EgoNativeScene?.validCase(prefs.scene))prefs.scene='baseline';
    if(key==='robot')prefs.retargetPreview='current';
    if(key==='simulationRuntime'){prefs.engine=value==='mujoco'?'mujoco':'isaac';if(value!=='mujoco')prefs.isaacVersion=value.slice(6);prefs.simulationAuthority='source04-v1';}
    if(['physics','improve'].includes(key)){
      if(value==='R4')prefs.correctionProfile='expanded';
      prefs=normalizeMethodSelection(prefs);
    }
    message=['tracking','skeleton','robot','retarget'].includes(key)?'上游选择已改变；仅显示匹配来源的结果，下游需重新核验。':'';
    if(key==='tracking'){
      const supported=snapshot?.tracks.find(t=>t.id===value);
      if(supported)api.selectRetargetTrack(value);
    }
    if(key==='skeleton'&&['human_sdk','human_emf'].includes(value))api.selectHandSource(value);
    if(key==='retarget')prefs.retargetPreview='current';
    if(key==='retarget'&&prefs.skeleton==='human_emf'&&value==='robot_direction')message='方向法当前使用SDK；EMF派生手型请选择TopoRetarget。';
    persist();sync(true);activate(stage);
  }
  function chooseImprovement(value){
    if(value==='__all__'){choose('improveScope','all');return;}
    if(!optionsFor('improve').some(([id])=>id===value&&id!=='__all__'))return;
    const scopeChanged=prefs.improveScope!=='selected';prefs.improveScope='selected';
    if(prefs.improve!==value)choose('improve',value);
    else if(scopeChanged){persist();sync(true);activate(stage);}
  }
  function renderNodes(){
    for(const s of stages){
      if(!releasedStages.has(s.id))continue;
      const select=$('pipelineSelect-'+s.id),key=keyFor(s.id);
      if(select){
        const opts=optionsFor(s.id),value=s.id==='improve'&&prefs.improveScope==='all'?'__all__':key?selectedInput(key):'recorded';
        select.replaceChildren();for(const [v,label,disabled] of opts){const o=el('option',null,label);o.value=v;o.disabled=Boolean(disabled);select.appendChild(o);}
        if(!opts.some(o=>o[0]===value)&&value){const o=el('option',null,value+' · 此片段无结果');o.value=value;select.appendChild(o);}
        select.value=value;select.title=opts.find(([id])=>id===value)?.[1]||value||'';
      }
      const status=$('pipelineNode-'+s.id).querySelector('.pipeline-node-status');
      const mid=s.id==='retarget'?retargetId():key?selectedInput(key):null,m=method(mid);
      if(s.id==='input')status.textContent=(currentClip||'选择录制')+' · '+(snapshot?.frames||0)+' 分析帧';
      else if(s.id==='source_physics')status.textContent='Isaac Sim '+sourceRuntime.isaacVersion;
      else if(s.id==='retarget'&&currentRetargets().length)status.textContent='既有候选目标动作 · '+retargetCount(currentRetargets()[0])+'帧';
      else if(s.id==='retarget'&&prefs.robot==='fr3_sharpa_right')status.textContent=prefs.retarget==='robot_topo'?'命名29维目标 · 按需计算':'所选Sharpa求解器待接通';
      else if(s.id==='skeleton'&&m?.localDisplayFrames)status.textContent=m.validFrames+' 帧相机定位 · '+m.localDisplayFrames+' 帧腕局部';
      else if(['tracking','skeleton','retarget'].includes(s.id)){const r=source30Cache[currentClip];const high=r?.index&&r.index.targetRevision===(snapshot?.targetRevision||'default')&&((s.id==='tracking'&&(prefs.tracking==='object_contact_v6_fused'||isV7(prefs.tracking)&&m?.saved))||(s.id==='skeleton'&&prefs.skeleton==='human_emf'));status.textContent=high?'30 Hz · 已保存':m?.saved?m.validFrames+' 有效帧':m?.computable?'待计算':'无匹配结果';}
      else if(s.id==='improve'&&prefs.improveScope==='all')status.textContent=new Set(currentPhysicalMethods().map(v=>v.id).filter(id=>(isIsaac(prefs)?['R0']:['R0','contact','cem']).includes(id))).size+' / '+(isIsaac(prefs)?1:3)+' 已接通求解器已有缓存';
      else if(['physics','improve'].includes(s.id))status.textContent=currentPhysicalMethods().some(v=>v.id===prefs[key])?'当前选择已有缓存':'当前选择待计算';
      else if(s.id==='objects')status.textContent=prefs.object==='recorded'?'':'待重解接触';
      else if(s.id==='object_model')status.textContent=window.EgoObjectModelNode?.status(segmentResultsFor(currentClip)?.objectModel)||(registeredClip()?'正在读取':'选择已登记片段');
      else if(s.id==='scene')status.textContent=prefs.sceneSet==='native_local'?(currentPhysicalMethods().length?'当前场景有同源真实回放':'配置预览 · 当前场景待执行'):['source_scene','deployment'].includes(prefs.sceneSet)?'':(data.scenes?.length||0)+' 个已保存随机场景';
      else status.textContent=prefs.output==='robot_episode'&&!prefs.augmentationEnabled?'物理产物来源 · 05实际执行（08关闭）':prefs.output==='robot_episode'?'物理产物来源 · '+(prefs.improve==='R0'?'08 R0目标动作对照':'08 '+(prefs.improve==='cem'?'有界物理搜索':'有界接触修正')):'来源清单／配置可导出';
      $('pipelineNode-'+s.id).classList.toggle('selected',stage===s.id);
    }
    if(JSON.stringify(graphRects())!==graphShapeSignature){drawPositions();if(autoFit)fit();}
  }
  function addSelect(parent,label,choices,value,onchange){const l=el('label',null,label),s=el('select');s.setAttribute('aria-label',label);for(const [v,t,disabled] of choices){const o=el('option',null,t);o.value=v;o.disabled=Boolean(disabled);s.appendChild(o);}if(value&&!choices.some(c=>c[0]===value)){const o=el('option',null,value+' · 当前无对应缓存');o.value=value;s.appendChild(o);}s.value=value;s.title=choices.find(c=>c[0]===value)?.[1]||value||'';s.onchange=()=>onchange(s.value);l.appendChild(s);parent.appendChild(l);return s;}
  function settingsGroup(parent,title,note){const group=el('section','pipeline-settings-group');group.appendChild(el('h4',null,title));if(note)group.appendChild(el('p','pipeline-settings-note',note));const fields=el('div','pipeline-settings-fields');group.appendChild(fields);parent.appendChild(group);return fields;}
  function addBackendChoice(parent){
    addSelect(parent,'目标仿真引擎',[['isaac-6.1.0','Isaac Sim 6.1'],['mujoco','MuJoCo']]   /* Isaac Sim 5.1 retired 2026-11-30 */,
      prefs.engine==='isaac'?'isaac-'+prefs.isaacVersion:'mujoco',value=>choose('simulationRuntime',value));
    const progress=el('details','pipeline-solver-help');progress.appendChild(el('summary',null,'Isaac实际连接进度'));
    const native=currentPhysicalMethods().filter(m=>m.engine==='isaac'),executions=new Set(native.map(m=>m.executionId).filter(Boolean));
    progress.appendChild(el('p',null,`已接入网页依赖队列：当前来源功能重求解、命名29维参考、Isaac原生R0及产物导出。当前选择匹配的Isaac执行 ${executions.size} 条，完整回放 ${native.filter(m=>m.fullHorizon).length} 项，获动作训练资格 ${native.filter(m=>m.qualified).length} 项。接通执行入口不代表任务或训练验收通过，实际结果及失败原因在下方列出。`));
    const report=el('a','small','查看当前来源输出与报告');report.href='#pipelineInspector';report.onclick=event=>{event.preventDefault();activate('output');$('pipelineInspector').scrollIntoView({block:'start'});};progress.appendChild(report);parent.appendChild(progress);
  }
  function renderSolverHelp(parent){
    const details=el('details','pipeline-solver-help');details.appendChild(el('summary',null,'引擎与搜索方法有什么不同？'));
    details.appendChild(el('p',null,'物理后端决定如何执行碰撞与动力学；接触修正和 CEM 决定如何调整动作；局部代理只帮助 CEM 提出候选。更换引擎不会自动修复初态、坐标或接触约束。'));
    details.appendChild(el('p',null,'当前局部代理：4条当前仿真轨迹拟合线性动力学，2条留出检查，GPU筛选32个局部候选；通过检查后仍需实际物理回放，未改善则沿用原搜索结果。它不是预训练模型，也没有通过模型反传训练控制策略。'));
    details.appendChild(el('p',null,'SuperMimic 学习可微世界模型并通过模型更新策略，官方工作使用 MuJoCo Warp。当前局部代理只借鉴了模型辅助提案的思路；Isaac目前接入FR3＋Sharpa的原生R0，接触修正、CEM和代理提案仍属于MuJoCo／Wuji执行链。'));
    const links=el('div','pipeline-file-links');fileLinks(links,[{label:'SuperMimic 官方说明',url:'https://supermimic.github.io/'},{label:'Isaac Lab 官方项目',url:'https://github.com/isaac-sim/IsaacLab'}]);details.appendChild(links);parent.appendChild(details);
  }
  function renderCompletionPlan(parent){
    if(prefs.robot!=='wujihand2_left')return;
    const source=data.completionPlans?.[currentClip];if(source?.sourceBundle!==snapshot?.sourceBundle)return;
    if(prefs.tracking!==(source.sourceTracking||'object_contact_v6_fused'))return;
    const plans=source.byHand?.[prefs.skeleton],p=plans?.[prefs.prefixPolicy],full=plans?.keep_full;if(!p||!full)return;
    const panel=el('details','pipeline-gap-plan');panel.style.gridColumn='1 / -1';const missing=full.missingObjectSourceIndices.length+p.missingHandSourceIndices.length+p.missingCameraSourceIndices.length;
    panel.open=completionDetailsOpen===null?missing>0:completionDetailsOpen;panel.ontoggle=()=>{completionDetailsOpen=panel.open;};
    panel.appendChild(el('summary',null,`来源检查 · 物体缺 ${full.missingObjectSourceIndices.length}/${p.totalSourceFrames} 帧 · 手型缺 ${p.missingHandSourceIndices.length} 帧 · 相机缺 ${p.missingCameraSourceIndices.length} 帧`));
    if(full.missingObjectSourceIndices.length)panel.appendChild(el('p',null,'缺失源帧：'+full.missingObjectSourceIndices.join('、')+'。R0直接回放与08生成结果分别记录。'));
    if(p.missingHandSourceIndices.length)panel.appendChild(el('p',null,'手型缺失源帧：'+p.missingHandSourceIndices.join('、')+(prefs.referencePolicy==='sparse_anchors'?'。缺失标记保留；08仅为机器人命令生成有界初始化种子。':'；其中可生成条件参考 '+(p.handCompletion?.generatedSourceIndices?.length||0)+' 帧，其余 '+(p.unresolvedHandSourceIndices?.length??p.missingHandSourceIndices.length)+' 帧仍缺约束。')));
    addSelect(panel,'操作窗口',[['trim_preparation','允许裁剪合格的接触前准备前缀'],['keep_full','保留原片段全部帧']],prefs.prefixPolicy,v=>choose('prefixPolicy',v));
    panel.appendChild(el('p',null,`保留源帧 ${p.firstRetainedSourceIndex}–${p.lastRetainedSourceIndex}，来源 ${p.firstRetainedTime_s.toFixed(3)}–${p.lastRetainedTime_s.toFixed(3)}秒；准备前缀 ${p.trimmedPrefixSeconds.toFixed(3)}秒，内部缺口 ${p.missingObjectSourceIndices.length}帧。时间轴不压缩。`));
    const cameraGenerated=p.cameraCompletion?.generatedSourceIndices?.filter(i=>i>=p.firstRetainedSourceIndex).length||0;
    if(cameraGenerated&&prefs.referencePolicy!=='sparse_anchors')panel.appendChild(el('p',null,`08可生成 ${cameraGenerated} 帧条件相机参考；原02／03定位仍保留缺失，生成参考不算新观测。`));
    if(!p.canComplete)panel.appendChild(el('p','pipeline-completion-note',(prefs.referencePolicy==='sparse_anchors'?'旧条件补全诊断（不作为稀疏模式的整段门槛）：':'')+p.reasons.join('；')));
    if(stage!=='improve'&&missing){const button=el('button','pipeline-complete-action','一键转08并补全');button.disabled=(!p.canComplete&&prefs.referencePolicy!=='sparse_anchors')||submitting||['queued','running'].includes(dependencyBatch?.status);button.onclick=async()=>{if(prefs.referencePolicy==='observed_only')choose('referencePolicy','sparse_anchors');choose('improve','contact');$('pipelineRunScope').value='selected';activate('improve');await $('pipelineRun').onclick();};panel.appendChild(button);}
    if(stage==='improve')panel.appendChild(el('p','pipeline-completion-note',prefs.referencePolicy==='sparse_anchors'?referenceNotes.sparse_anchors+' R0仍按原始参考直接回放，缺口不会由本选项放宽。':'缺帧处理是公共前置步骤；有界修正和物理搜索共用同一份参考与初态。扩大修正范围不等于重新恢复初态。生成段不算新实测，物理执行、任务成败和来源一致性分别记录。'));
    parent.appendChild(panel);
  }
  function addNumber(parent,key,label,min,max,step,update){
    const l=el('label',null,label),input=el('input');input.type='number';input.value=prefs[key];input.min=min;input.max=max;input.step=step;input.setAttribute('aria-label',label);
    const valid=()=>String(input.value).trim()!==''&&Number.isFinite(Number(input.value))&&Number(input.value)>=min&&Number(input.value)<=max&&(key!=='seed'||Number.isInteger(Number(input.value)));
    input.onchange=()=>{if(valid()){prefs[key]=Number(input.value);persist();}else input.value=prefs[key];input.removeAttribute('aria-invalid');update();};
    if(key==='seed')input.oninput=()=>{
      if(!valid()){input.setAttribute('aria-invalid','true');$('pipelineRun').disabled=true;$('pipelineNodeRun-scene').disabled=true;return;}
      input.removeAttribute('aria-invalid');prefs.seed=Number(input.value);persist();renderScenes();renderNodes();renderNodeActions();
      message='场景种子已更新；仅显示同一种子与来源的执行缓存，尚未启动计算。';$('pipelineMessage').textContent=message;
      $('pipelineRun').disabled=Boolean(executionBlock(stage==='improve'&&prefs.improveScope==='all'))||submitting||['queued','running'].includes(dependencyBatch?.status);
    };
    l.appendChild(input);parent.appendChild(l);
  }
  function clearExtra(){for(const stop of sequenceStops)stop();sequenceStops=[];for(const video of extra.querySelectorAll('video'))video.pause();extra.replaceChildren();}
  function sequencePlayer(parent,frames,diagnostic=false){
    if(!frames?.length)return;
    const image=el('img','pipeline-sequence-image'),controls=el('div','pipeline-sequence-controls'),play=el('button',null,'播放'),prev=el('button',null,'‹'),next=el('button',null,'›'),range=el('input'),caption=el('p','pipeline-sequence-caption');
    range.type='range';range.min=0;range.max=frames.length-1;range.step=1;
    let i=Math.max(0,frames.findIndex(f=>f.index===snapshot?.frame)),timer=null,playing=false;
    const stop=()=>{playing=false;if(timer!==null)clearTimeout(timer);timer=null;play.textContent='播放';};
    const paint=()=>{const f=frames[i];image.src=diagnostic?(f.diagnostic||f.clean):f.clean;image.alt='已保存模型 · 来源帧 '+f.index;range.value=i;caption.textContent=`来源帧 ${f.index} · ${i+1}/${frames.length}`+(Number.isFinite(f.sourceTime)?` · 来源 ${f.sourceTime.toFixed(3)}s`:'');};
    const advance=()=>{if(!playing)return;if(i>=frames.length-1){stop();return;}const dt=Math.max(15,Math.min(500,(Number(frames[i+1].sourceTime)-Number(frames[i].sourceTime))*1000||125));timer=setTimeout(()=>{i++;paint();advance();},dt);};
    play.onclick=()=>{if(playing){stop();return;}if(i===frames.length-1)i=0;playing=true;play.textContent='暂停';paint();advance();};
    prev.onclick=()=>{stop();i=Math.max(0,i-1);paint();};next.onclick=()=>{stop();i=Math.min(frames.length-1,i+1);paint();};range.oninput=()=>{stop();i=Number(range.value);paint();};
    controls.append(play,prev,next,range);parent.append(image,controls,caption);sequenceStops.push(stop);paint();
  }
  function boundTarget05Trace(){
    const view=window.EgoTarget05TraceView?.data(currentClip);
    return view?.sourceJobID&&view.geometryID&&currentPhysicalMethods().some(row=>row.sourceJobID===view.sourceJobID&&row.geometryID===view.geometryID)?view:null;
  }
  function target05TraceCard(){
    const view=boundTarget05Trace();
    if(!view)return null;
    const card=el('article','pipeline-output-card'),canvas=el('canvas');
    canvas.width=960;canvas.height=540;canvas.style.width='100%';canvas.style.height='auto';canvas.style.background='#0b121b';
    card.appendChild(el('h3',null,'05 · 状态轨迹 · 详细'));
    card.appendChild(el('p','pipeline-video-caption','04 执行 '+String(view.sourceJobID)+' → 05 几何 '+String(view.geometryID)+'：目标腕局部形态、05 目标路径、实际杯位／腕位与接触调用。下方状态帧可逐帧播放；上方同帧预览显示 05 实际 PhysX 状态的仿真画面。'));
    card.appendChild(canvas);
    // The state trace is a recorded 198-row 30 Hz PhysX state sequence, not a
    // decoded video, so it needs its own frame clock instead of one static paint.
    const times=(Array.isArray(view.trace?.time)?view.trace.time:[]).map(Number).filter(value=>Number.isFinite(value));
    const steps=times.slice(1).map((value,index)=>value-times[index]).filter(value=>value>0).sort((a,b)=>a-b);
    const stepMs=Math.max(15,Math.min(500,steps.length?steps[Math.floor(steps.length/2)]*1000:1000/30));
    const fps=times.length>1?1000/stepMs:(Number(view.render?.fps)||30);
    const controls=el('div','pipeline-sequence-controls'),play=el('button',null,'播放'),prev=el('button',null,'‹'),next=el('button',null,'›'),range=el('input'),caption=el('p','pipeline-sequence-caption');
    range.type='range';range.min=0;range.max=Math.max(0,times.length-1);range.step=1;range.value=0;range.setAttribute('aria-label','05 状态轨迹帧');
    let i=0,timer=null,playing=false;
    const paint=()=>{
      if(!times.length)return;
      window.EgoTarget05TraceView.paint(canvas,currentClip,times[i]);
      range.value=i;
      const contact=Boolean(view.trace?.contact?.[i]);
      caption.textContent=`05 状态帧 ${i+1}/${times.length} · ${times[i].toFixed(3)} s · 实际输出 ${fps.toFixed(1)} FPS${contact?' · 接触':''}（真实关节与杯状态绘制，非相机观测）`;
    };
    const stop=()=>{playing=false;if(timer!==null)clearTimeout(timer);timer=null;play.textContent='播放';};
    const advance=()=>{if(!playing)return;if(i>=times.length-1){stop();return;}timer=setTimeout(()=>{i+=1;paint();advance();},stepMs);};
    play.onclick=()=>{if(!times.length)return;if(playing){stop();return;}if(i>=times.length-1)i=0;playing=true;play.textContent='暂停';paint();advance();};
    prev.onclick=()=>{stop();i=Math.max(0,i-1);paint();};
    next.onclick=()=>{stop();i=Math.min(times.length-1,i+1);paint();};
    range.oninput=()=>{stop();i=Number(range.value)||0;paint();};
    controls.append(play,prev,next,range);
    card.appendChild(controls);
    card.appendChild(caption);
    card.appendChild(el('p','pipeline-completion-note',(view.acceptance?.accepted05?'05 判定通过：':'05 判定未通过：')+String(view.acceptance?.reason||'未形成握持')+'。轨迹由真实关节与物体状态绘制，不是相机观测。'));
    sequenceStops.push(stop);
    stop();paint();
    return card;
  }
  function renderRetarget(){
    physicsKey='';clearExtra();
    if(localPlacementTarget('retarget',prefs)){
      const actual=currentPhysicalMethods().filter(row=>row.id==='R0').at(-1);
      if(actual?.clean){
        const card=el('article','pipeline-output-card'),video=el('video');
        card.appendChild(el('h3',null,'05 · FR3＋Sharpa 实际物理执行'));
        card.appendChild(el('p',null,actual.physicalPass?'完整执行 · 拿放通过':'完整执行 · 拿放未通过'));
        video.src=actual.clean;video.controls=true;video.preload='metadata';video.playsInline=true;video.style.width='100%';video.style.maxHeight='70vh';card.appendChild(video);
        fileLinks(card,[{url:actual.clean,label:'下载实际物理回放 MP4'},...(actual.artifacts||[])]);extra.appendChild(card);
      }
    }
    const source04=selectedSourceSnapshot(),prepared=(source04?.physicsResults||[]).filter(row=>row.method===prefs.sourceMethod&&row.targetPreparation?.status==='prepared_geometry_only').at(-1);
    if(prepared&&prefs.robot==='fr3_sharpa_right'){const card=el('article','pipeline-output-card'),p=prepared.targetPreparation;card.appendChild(el('h3',null,'05 · 已处理04实际执行候选'));card.appendChild(el('p',null,`04任务 ${prepared.jobID} → ${p.frames}帧／${p.outputHz}Hz FR3＋Sharpa右手命名29维目标。`));card.appendChild(el('p','pipeline-completion-note','源失败仍保留；当前只完成目标几何重定向，目标物理执行与训练资格未通过。'));fileLinks(card,[{url:new URL('../'+p.manifestUrl,document.baseURI).href,label:'05处理报告'},{url:new URL('../'+p.referenceUrl,document.baseURI).href,label:'30Hz命名29维目标'},{url:new URL('../'+p.archiveUrl,document.baseURI).href,label:'05开发候选 ZIP'}]);extra.appendChild(card);}
    const records=currentRetargets(),record=records.find(r=>r.id===prefs.retargetPreview)||(prefs.robot==='fr3_sharpa_right'&&prefs.retargetPreview==='current'?records.at(-1):null);
    const appendTraceCard=()=>{const card=target05TraceCard();if(card)extra.appendChild(card);};
    if(prefs.retargetPreview==='current'&&!record){
      const box=el('div','pipeline-empty');box.appendChild(el('strong',null,records.length?'当前输入的结果见下方同帧分窗':'当前输入尚无已保存的重定向画面'));
      extra.appendChild(box);appendTraceCard();return;
    }
    if(!record){const box=el('div','pipeline-empty');box.appendChild(el('strong',null,'此录制尚无该重定向画面缓存'));box.appendChild(el('p',null,'请选择“当前输入”检查求解状态，或选已有缓存。'));extra.appendChild(box);appendTraceCard();return;}
    const article=el('article','pipeline-retarget-preview');article.appendChild(el('h3',null,retargetLabel(record)+' · '+retargetCount(record)+'帧'));
    article.appendChild(el('p','pipeline-video-caption',`${robotLabel(record.embodiment)} · ${sourceLabel(record.sourceHand)} · ${sourceLabel(record.sourceTracking)}。`+(record.embodiment==='fr3_sharpa_right'?'目标几何功能重求解；命名关节参考与实际执行画面按产物分别标记。':'已保存关节的运动学渲染，无新求解／物理执行。')));
    article.appendChild(el('p','pipeline-breadcrumb',(record.sourceBundle===snapshot?.sourceBundle?'当前来源：':'保存来源（与当前包不同）：')+record.sourceBundle));
    if(record.previewVideo){const video=el('video');video.src=record.previewVideo;video.controls=true;video.preload='metadata';video.playsInline=true;video.style.width='100%';video.style.maxHeight='75vh';article.appendChild(video);}
    else if(record.frameSequence?.length)sequencePlayer(article,record.frameSequence);
    else article.appendChild(el('p',null,'目标动作已保存；本次尚未输出预览视频，命名关节参考可从下方读取。'));
    if(record.mappingVersion||record.mapping_version)article.appendChild(el('p',null,'映射版本：'+(record.mappingVersion||record.mapping_version)));
    if(record.targetExecutionStatus){
      const status=record.targetExecutionStatus==='failed_physical'?'目标PhysX执行：未通过（无接触／无抬升）':
        record.targetExecutionStatus==='complete'?'目标PhysX执行：完成':'目标PhysX执行：'+record.targetExecutionStatus;
      article.appendChild(el('p','pipeline-completion-note',status+'；targetPhysicsExecuted='+String(record.targetPhysicsExecuted)+'；targetObjectInteractionConfirmed='+String(record.targetObjectInteractionConfirmed)));
      if(record.metrics)article.appendChild(el('p',null,'几何p95掌残差 '+String(record.metrics.p95PalmPositionResidualM)+' m；关节速度界 '+String(record.metrics.jointVelocityBoundsPassed)));
      if(record.sourceSceneContract)article.appendChild(el('p',null,'04实际场景：'+record.sourceSceneContract+'（object='+String(record.sourceObjectMode)+'）；04门：'+String(record.sourceGateStatus)+
        '；双向触觉 '+String(record.sourceBidirectionalPassed)+'／波形 '+String(record.sourceWaveformPassed)));
      const t=record.targetExecutionMetrics;
      if(t)article.appendChild(el('p',null,`目标执行：物理步 ${t.physicsSteps}，物位姿写入 ${t.objectPoseWritesAfterInitialization}，最大抬升 ${t.maximumLiftM==null?'n/a':Number(t.maximumLiftM).toFixed(4)} m，持物样本 ${t.liftedContactSamples}，手-物接触 ${t.handObjectContacts}／支撑接触 ${t.contactSamples}，腕-杯 ${t.wristObjectDistanceM==null?'n/a':Number(t.wristObjectDistanceM).toFixed(3)} m`));
      if(record.acceptanceReason)article.appendChild(el('p','pipeline-completion-note','05验收：'+record.acceptanceReason));
    }
    fileLinks(article,[...(typeof record.metadata==='string'?[{url:record.metadata,label:'关节来源与核验'}]:[]),...(record.referenceFile?[{url:record.referenceFile,label:'命名29维目标参考'}]:[]),...(record.artifacts||[])]);extra.appendChild(article);
    appendTraceCard();
  }
  function renderNodeCatalog(){
    const host=$('pipelineNodeCatalog'),registry=window.EgoWorkflowMethods;
    host.hidden=true;return;   // 2026-11-30: removed from the inspector (method lists live in the method panel)
    const key=JSON.stringify([stage,currentClip,snapshot?.sourceBundle,snapshot?.targetRevision]);
    if(host.hidden||host.dataset.stage===key)return;
    host.dataset.stage=key;host.replaceChildren();
    for(const [key,title] of registry.channels){
      const panel=el('fieldset','method-family'),rows=registry.methods(stage).filter(([,m])=>m.channel===key);
      panel.appendChild(el('legend',null,title));
      for(const [id,m] of rows){
        const row=el('div','method-contract-row',m.label);row.dataset.method=id;row.title=registry.metadata(stage,id);
        registry.appendResult(row,m,snapshot);
        if(m.note)row.appendChild(el('small',null,m.note));panel.appendChild(row);
      }
      if(!rows.length)panel.appendChild(el('small',null,'暂无登记方法'));
      host.appendChild(panel);
    }
  }
  window.addEventListener?.('ego-methods-ready',()=>renderInspector());
  // Registry node files that failed the check run on their last passing version: mark those nodes red.
  function markRejectedNodes(){
    const rows=window.EgoWorkflowMethods?.rejectedNodes||[];
    for(const s of stages){
      const node=$('pipelineNode-'+s.id);if(!node)continue;
      const row=rows.find(r=>r.node===s.id);
      node.classList.toggle('registry-rejected',Boolean(row));
      let badge=node.querySelector('.registry-rejected-badge');
      if(row){
        if(!badge){badge=el('span','registry-rejected-badge','方法清单已退回上一版');node.querySelector('.pipeline-node-title')?.appendChild(badge);}
        node.title=s.hint+'\n'+row.file+' 未通过校验，当前使用上一版：'+row.problem;
      }else{badge?.remove();node.title=s.hint;}
    }
  }
  window.addEventListener?.('ego-methods-ready',markRejectedNodes);
  // Segment results arrive after the clip loads: refresh the node labels (缓存 / 可计算 / 无当前结果) then.
  window.addEventListener?.('review-segment-results',()=>{lastSignature='';void sync(true);});
  function renderInspector(){
    methodChoice=null;overviewQuality=[];
    mountSourceInputs();renderNodeCatalog();
    syncSource30Output();
    renderTrackingNotice();
    window.BatchClipSelection?.updateWorkflow?.();
    renderNodeActions();
    document.body.classList.toggle('pipeline-incompatible',stage==='retarget'&&Boolean(
      prefs.robot!=='wujihand2_left'||snapshot?.trackId!==prefs.tracking||
      snapshot?.handSource!==prefs.skeleton||prefs.skeleton==='human_emf'&&prefs.retarget==='robot_direction'));
    const s=stages.find(s=>s.id===stage);$('pipelineStageTitle').textContent=STAGE_NUMBER[s.id]+' · '+s.title;
    $('pipelineRun').hidden=stage==='object_model';
    if(stage==='object_model'){renderObjectModelNode();return;}
    $('pipelinePlan').hidden=stage==='source_physics'||stage==='input';
    if(stage==='source_physics'){renderSourceInspector();return;}
    const busy=submitting||Boolean(source30Job)||['queued','running'].includes(dependencyBatch?.status),scope=$('pipelineRunScope');scope.hidden=stage!=='improve';scope.disabled=busy;scope.value=prefs.improveScope;const allMethods=stage==='improve'&&prefs.improveScope==='all';
    const block=executionBlock(allMethods),offer=executionOffer(allMethods),run=$('pipelineRun');run.disabled=Boolean(offer.block)||busy;run.title=offer.note||(allMethods?'按依赖计算全部已接入方法并复用缓存':'复用匹配缓存，按依赖补齐缺失结果');run.textContent=busy?'计算中…':Object.keys(offer.changes).length?'使用V6＋Topo计算':stage==='input'?'重新读取片段':(stage==='objects'||stage==='scene'&&!['deployment','native_local'].includes(prefs.sceneSet))?'计算待接入':'一键计算';if(stage==='improve'&&!prefs.augmentationEnabled){run.disabled=true;run.textContent='本轮关闭 · 沿用05';}if(['objects','scene'].includes(stage)&&window.EgoSegmentReference?.(currentClip)&&!busy)run.textContent='校验并保存配置';if(stage==='output'&&window.EgoSegmentReference?.(currentClip)&&!busy)run.textContent='检查并导出所选产物';
    if(stage==='input'){
      run.disabled=Boolean(!currentClip||snapshot?.loading||readingInput);
      run.textContent=readingInput?'正在读取…':'重新读取片段';
      run.title='重新读取当前片段的录制观测';
    }
    showCompatibility(stage==='input'?'':block);
    const planButton=$('pipelinePlan'),planOpen=!$('pipelinePackagePlan').hidden;planButton.textContent=planOpen?'收起计算包':'查看计算包';planButton.setAttribute('aria-expanded',String(planOpen));
    const form=$('pipelineStageForm');form.replaceChildren();
    if(stage==='improve')addSelect(form,'动作增广',[['off','关闭 · 本轮沿用05结果'],['on','启用 · 另行计算并验收']],prefs.augmentationEnabled?'on':'off',v=>choose('augmentationEnabled',v==='on'));
    if(stage==='tracking'){
      methodChoice=[optionsFor('tracking'),selectedInput('tracking'),v=>choose('tracking',v)];   // shown in the status line
      if(snapshot?.externalTrackingReport)fileLinks(form,[{url:snapshot.externalTrackingReport,label:'查看动捕对照结果'}]);
    }
    if(stage==='skeleton')methodChoice=[optionsFor('skeleton'),selectedInput('skeleton'),v=>choose('skeleton',v)];   // shown in the status line
    if(['tracking','skeleton'].includes(stage))renderSource30(form);
    if(stage==='tracking'&&!imported()){
      // 02's layer card (02 agreed, 2026-11-30): in the debug fold; FOLD_UPSTREAM_LAYERS=false puts it back in the form
      let layers=form;
      if(FOLD_UPSTREAM_LAYERS){layers=$('pipelineDebugBody').querySelector('.pipeline-debug-layers')||el('div','pipeline-debug-layers');layers.replaceChildren();$('pipelineDebugBody').appendChild(layers);}
      window.EgoUpstreamMethods?.render(layers,'tracking',currentClip,snapshot?.targetRevision);
    }
    if(stage==='retarget'){
      addSelect(form,'重定向方法',optionsFor('retarget'),prefs.retarget,v=>choose('retarget',v));
      addSelect(form,'目标本体',[['fr3_sharpa_right','FR3＋Sharpa右手 · 命名29维 · Isaac'],['wujihand2_left','左WujiHand2 · 26维 · MuJoCo'],['ur5_rh5dg2','UR5＋RH5DG2 · 尚未接通本来源']],prefs.robot,v=>choose('robot',v));
      const upstream=el('details','pipeline-upstream-summary pipeline-lineage');upstream.appendChild(el('summary',null,'02／03 输入'));
      for(const [node,key,label] of [['skeleton','skeleton','03 · 骨架与手型拟合'],['tracking','tracking','02 · 物体追踪候选']]){
        const row=el('div','pipeline-upstream-row'),caption=el('p',null,label+'：'+sourceLabel(prefs[key]));caption.dataset.sourceMethodId=prefs[key];
        const jump=el('button','small','前往 '+label.slice(0,2));jump.type='button';jump.setAttribute('aria-label','前往 '+label);jump.onclick=()=>activate(node);row.append(caption,jump);upstream.appendChild(row);
      }
      form.appendChild(upstream);
      addSelect(form,'已算画面',[['current',prefs.robot==='fr3_sharpa_right'?'当前来源 · 原生目标动作':'当前输入 · 同帧对照'],...currentRetargets().map(r=>[r.id,`${retargetLabel(r)} · ${retargetCount(r)}帧`])],prefs.retargetPreview,v=>{prefs.retargetPreview=v;persist();renderRetarget();});
    }
    if(stage==='improve'&&prefs.augmentationEnabled&&localPlacementTarget(stage,prefs)){
      const variants=[['near-left','小幅侧移与转向'],['near-tilt','倾斜支撑与转向']];
      if(prefs.sceneSet==='native_local'&&variants.some(([id])=>id===prefs.scene))
        form.appendChild(el('p','pipeline-settings-note','07 目标场景 · '+variants.find(([id])=>id===prefs.scene)[1]));
      else addSelect(form,'08 增广方法',variants,prefs.augmentationVariant,v=>choose('augmentationVariant',v));
    }
    if(['physics','improve'].includes(stage)&&!(stage==='improve'&&(!prefs.augmentationEnabled||localPlacementTarget(stage,prefs)))){
      let execution=form,display=form;
      if(stage==='improve'){
        const solve=settingsGroup(form,'求解方法',isIsaac(prefs)?'Isaac 仅支持 R0。':null);
        addSelect(solve,allMethods?'当前预览方法':'求解方法',optionsFor('improve').filter(([id])=>id!=='__all__'),prefs.improve,v=>choose('improve',v));
        const reference=addSelect(solve,'缺帧参考',referencePolicies,prefs.referencePolicy,v=>choose('referencePolicy',v));
        reference.disabled=isIsaac(prefs)||!allMethods&&prefs.improve==='R0';
        if(!reference.disabled)solve.appendChild(el('p','pipeline-settings-note pipeline-reference-note',referenceNotes[prefs.referencePolicy]||''));
        const correction=addSelect(solve,'动作修正范围',[['fidelity','保真范围 · 20mm／10°／20°'],['expanded','扩大范围 · 40mm／20°／30°']],prefs.correctionProfile,v=>choose('correctionProfile',v));correction.disabled=isIsaac(prefs);
        const search=settingsGroup(form,'物理搜索');
        const proposal=addSelect(search,'搜索提案',[['none','CEM · 直接物理试算'],['local_proxy','CEM＋局部线性动力学提案 · GPU']],prefs.proposal,v=>choose('proposal',v));
        proposal.disabled=isIsaac(prefs)||!allMethods&&prefs.improve!=='cem';
        if(!proposal.disabled&&prefs.proposal==='local_proxy')search.appendChild(el('p','pipeline-settings-note','代理提案仍需物理回放验证。'));
        execution=settingsGroup(form,'执行环境');
        display=settingsGroup(form,'预览');
      }else{addSelect(form,'回放版本',optionsFor(stage),prefs.physics,v=>choose('physics',v));form.appendChild(el('p','pipeline-settings-note pipeline-r0-reference-note','R0只按原始目标直接回放；08的稀疏锚点与条件补全选项不放宽此基线的输入要求。'));}
      addBackendChoice(execution);
      addSelect(display,'显示图层',[['clean','纯物理'],['diagnostic','触觉／来源诊断']],prefs.layer||'clean',v=>{prefs.layer=v;persist();renderPhysics(true);});
      addSelect(display,'比较方式',[['selected','只看所选版本'],['all','并排当前版本']],prefs.physicsCompare,v=>{prefs.physicsCompare=v;persist();renderPhysics(true);});
      if(stage==='improve')renderSolverHelp(form);
    }
    if(stage==='objects'){
      window.EgoObjectModelNode?.renderLibrary(form,{request,rerender:renderInspector});   // 06 模型库 (2026-12-01)
      // 2026-12-01 (owner): 交互物体 = 1.5 节点输出 | 模型库 (then the model); the library list arrives with renderLibrary above,
      // which re-renders this card when it has loaded
      const libOpts=optionsFor('objects').filter(([id])=>id!=='recorded'),fromLib=prefs.object!=='recorded';
      addSelect(form,'交互物体',[['recorded','1.5 节点输出（本片段的物体模型）'],...(libOpts.length||fromLib?[['library','模型库']]:[])],fromLib?'library':'recorded',
        v=>{if(v==='recorded')choose('object','recorded');else if(!fromLib&&libOpts[0])choose('object',libOpts[0][0]);});
      if(fromLib)addSelect(form,'模型库中的模型',libOpts,prefs.object,v=>choose('object',v));
      for(const [key,label] of [['sizeMin','尺寸缩放倍数 · 下限'],['sizeMax','尺寸缩放倍数 · 上限']])addNumber(form,key,label,.1,3,.05,renderObjects);
      form.appendChild(el('p','pipeline-object-size-note','1.0 为原尺寸。当前仅保存范围，尚未生成新尺寸。'));
    }
    if(stage==='input'&&currentClip&&!snapshot?.loading&&!imported()){
      addDownloadAction(form,'ego','下载 Ego 数据');
    }
    if(stage==='scene'){
      addSelect(form,'场景来源',optionsFor('scene'),prefs.sceneSet,v=>choose('sceneSet',v));
      if(prefs.sceneSet==='native_local')addSelect(form,'本地场景',window.EgoNativeScene?.cases||[],prefs.scene,v=>choose('scene',v));
      else if(prefs.sceneSet!=='deployment'){
      addSelect(form,'已存场景',(data.scenes||[]).map(c=>[c.id,`${c.id} · ${c.pose==='side'?'侧躺':'正立'} · ${c.clutter}`]),prefs.scene,v=>{prefs.scene=v;persist();renderScenes();});
      addSelect(form,'审阅视角',[['close','近景'],['overview','全景'],['top','俯视']],prefs.sceneView,v=>{prefs.sceneView=v;persist();renderScenes();});
      }
      addSelect(form,'观测／动态条件',[['normal','正常'],['occlusion','交互区域遮挡 · 尚未接通'],['dark','预览后黑暗 · 尚未接通'],['moving','合理范围的物体运动 · 尚未接通']],prefs.environment,v=>choose('environment',v));
      addNumber(form,'seed','新实验种子',0,2147483647,1,()=>{renderScenes();renderNodes();renderInspector();});
    }
    if(stage==='output'){
      addSelect(form,'输出类型',optionsFor('output'),prefs.output,v=>choose('output',v));
      if(prefs.output==='robot_episode'&&prefs.augmentationEnabled&&localPlacementTarget('improve',prefs))addSelect(form,'08 产物场景',[['near-left','小幅侧移与转向'],['near-tilt','倾斜支撑与转向']],prefs.augmentationVariant,v=>choose('augmentationVariant',v));
      if(prefs.output==='robot_episode'&&prefs.augmentationEnabled&&!localPlacementTarget('improve',prefs))addSelect(form,'物理产物来源',[['R0','08 · R0 目标动作物理对照'],['contact','08 · 有界接触修正'],['cem','08 · 有界物理搜索']],prefs.improve,v=>chooseImprovement(v));
    }
    if(['retarget','improve'].includes(stage))renderCompletionPlan(form);
    renderLineage();renderOverview();$('pipelineMessage').textContent=stage==='input'?inputMessage:message;renderDependencies();
    window.EgoInteractionEvidence?.render({host:root,clip:currentClip,stage,snapshot,selection:{...prefs},physicalMethods:currentPhysicalMethods(),sourceRecord:selectedPhysical()});
  }
  function openInput(){
    activate('input');
    $('pipelineInspector').scrollIntoView({block:'start'});
  }
  function activate(id){
    if(id!==stage){$('pipelinePackagePlan').hidden=true;completionDetailsOpen=null;}
    id=aliasStage(id);
    if(!releasedStages.has(id))return;
    if(stage!==id)clearSource30Output();
    if(api.getState().clip!==currentClip)sync(true);
    else snapshot=api.getPipelineSnapshot();
    if(stage!==id){api.pausePlayback();for(const stop of sequenceStops)stop();for(const video of extra.querySelectorAll('video'))video.pause();}
    const inputViewChanged=(stage==='input')!==(id==='input');
    stage=id;document.body.dataset.pipelineStage=id;
    if(inputViewChanged)api.refreshInputLibrary?.();
    layoutInput(id);refreshInputEvents();refreshSourceComparison();bindNodePreview();api.showPipelineFrames();
    document.body.classList.toggle('pipeline-later',['source_physics','physics','improve','objects','scene','output'].includes(id));
    extra.hidden=!['retarget','source_physics','physics','improve','objects','scene','output'].includes(id);
    if(!extra.hidden){if(id==='source_physics')renderSourcePhysics();else if(id==='retarget')renderRetarget();else if(['physics','improve'].includes(id))renderPhysics();else if(id==='objects')renderObjects();else if(id==='scene')renderScenes();else renderOutput();}
    if(['input','tracking','skeleton','retarget'].includes(id)){api.showPipelineFrames();const mid=chosenMethod();if(mid)api.selectPipelineMethod(mid);api.setGroup(id==='tracking'?'tracking':id==='skeleton'?'hand':id==='retarget'?'retarget':'all');}
    try{const u=new URL(location.href);u.searchParams.set('stage',id);history.replaceState(null,'',u);}catch{}
    persist();renderNodes();renderInspector();void inspectCurrentPlan();
  }
  function fileLinks(parent,entries){for(const a of entries||[]){const link=el('a',null,a.label);link.href=a.url;link.target='_blank';link.rel='noopener';if(/\.mp4(?:$|[?#])/i.test(a.url)){let name=a.url.split(/[?#]/)[0].split('/').pop()||'video.mp4';try{name=decodeURIComponent(name);}catch{}link.download=name;}parent.appendChild(link);}}
  function physicalTaskOutcome(m){return m.sourceFinalGoalObserved===false?'终点未观测 · 任务状态未知':m.physicalPass===true?'拿放验收通过':m.physicalPass===false?'拿放验收未通过':'拿放判定见报告';}
  function renderLineage(){
    const host=$('pipelineLineage'),reference=window.EgoSegmentReference?.(currentClip);
    const input=stage==='input';
    const recordingDetails=input&&Boolean(inputRecording&&api.getInputReviewScope());
    $('pipelineDebug').querySelector('summary').textContent=input?'录制与标定详情':'详细信息 / 调试';
    host.hidden=$('pipelineLineageHeading').hidden=recordingDetails;
    const values=[
      ['录制',reference?.recordingId||api.getPreparedRecordingId?.()],
      ['片段',reference?.segmentId||currentClip],
      ...(stage==='input'?[]:[
      ['源物体',snapshot?.targetModel],
      ['02 物体追踪',sourceLabel(prefs.tracking)],
      ['03 手型',sourceLabel(prefs.skeleton)],
      ['04 原动作还原',sourceMethodLabel(prefs.sourceMethod)],
      ['08 交互泛化',prefs.augmentationEnabled?'已启用':'沿用 05'],
      ['04 仿真引擎','Isaac Sim '+sourceRuntime.isaacVersion],
      ['04 输出','30 Hz · 视频 30 FPS'],
      ['05 目标本体',robotLabel(prefs.robot)],
      ['06 目标物体',optionsFor('objects').find(([id])=>id===prefs.object)?.[1]],
      ['07 目标场景',optionsFor('scene').find(([id])=>id===prefs.sceneSet)?.[1]]
      ])
    ];
    host.replaceChildren();
    for(const [label,value] of values){
      if(!value)continue;
      const row=el('div');row.append(el('dt',null,label),el('dd',null,value));host.appendChild(row);
    }
  }
  function renderSourceInspector(){
    $('pipelineRunScope').hidden=true;
    const run=$('pipelineRun');
    const busy=submitting||['queued','running'].includes(dependencyBatch?.status);
    const block=executionBlock(false,'source_physics');
    run.disabled=busy||Boolean(block);run.textContent=busy?'计算中…':prefs.sourceMethod===abcMethod?'计算 ABC':'一键计算';
    if(!busy&&prefs.sourceMethod===abcMethod&&prefs.executionLocation==='local')run.textContent='计算 ABC · 原生最多 30 分钟';
    run.title=block||(prefs.sourceMethod===abcMethod?'从 A 自动交接到 B、C；每段录制的原生阶段共用 30 分钟':'补齐02／03依赖并执行04原动作还原');
    showCompatibility(block);
    const form=$('pipelineStageForm');form.replaceChildren();
    addSelect(form,'04 方法',sourceMethodOptions(),prefs.sourceMethod,v=>choose('sourceMethod',v));
    if(canReplayArchive())addSelect(form,'ABC 执行版本',[['current','当前版本'],['patch_b23','历史 A · 面片 B-23 · 同期 C']],archivedReplayClip===currentClip?'patch_b23':'current',value=>{archivedReplayClip=value==='patch_b23'?currentClip:null;const u=new URL(location.href);if(archivedReplayClip){u.searchParams.set('abcReplay','patch_b23');}else{u.searchParams.delete('abcReplay');u.searchParams.delete('abcBatch');}history.replaceState(null,'',u);bindNodePreview();renderSourcePhysics();if(archivedReplayClip&&!['queued','running'].includes(dependencyBatch?.status))restoreArchiveView();});
    addSelect(form,'04 仿真引擎',[['isaac-6.1.0','Isaac Sim 6.1']], 'isaac-6.1.0',()=>{}).disabled=true;
    if(prefs.sourceMethod===placementMethod){
      addSelect(form,'放置版本',placementVersions,placementVersion,setPlacementVersion);
      const rows=historicalPlacementRows();
      if(historicalPlacement()&&rows.length>1)addSelect(form,'历史执行',rows.map(row=>[row.jobID,row.jobID+(row.completed?' · 完整运行':' · 部分执行')]),
        historicalPlacementRow()?.jobID,id=>{placementRun=id;renderSourcePhysics();bindNodePreview();});
    }
    const methods=el('details','pipeline-upstream-summary pipeline-lineage');
    methods.append(el('summary',null,'其他历史方法'),el('p',null,'R0 原动作回放、有界源动作修复、杯沿转动、腕部保持、双指接触、杯壁对齐、去噪搬运、抓持权重、支撑进入、平滑进入、标注接触区、多指接触、触觉事件和实际杯位闭合均为历史实验或对照。'),
      el('p',null,'滚动 Policy／CEM 与固定平面分支仍用于内部实验。这里仅列出，尚无独立公开计算入口。'));
    form.append(methods);
    // 04 输入: shown with freshness in the overview (pipelineInputs)
    renderLineage();renderOverview();$('pipelineMessage').textContent=message!==block?humanize(message):'';renderDependencies();
  }
  window.addEventListener('message',event=>{
    const frame=extra.querySelector('iframe'),value=event.data;
    if(frame&&event.source===frame.contentWindow&&['null',new URL(document.baseURI).origin].includes(event.origin)&&value?.type==='ego-source-runtime'){
      if(value.clip!==currentClip||value.tracking!==prefs.tracking||value.skeleton!==prefs.skeleton||value.engine!==sourceRuntime.engine||value.isaacVersion!==sourceRuntime.isaacVersion)return;
      if(!/^[a-f0-9]{64}$/i.test(value.runtime?.executorFingerprint||''))return;
      const index=window.SOURCE_PHYSICS_INDEX||(window.SOURCE_PHYSICS_INDEX={schema:'source-physics-index-v1',clips:{}});
      index.runtimeAdapters={...(index.runtimeAdapters||{}),isaac61:{...value.runtime}};
      const source=selectedSourceSnapshot(),job=value.job;
      if(source&&job?.status==='complete'&&job.actualExecuted===true&&job.sourceID===source.sourceID&&job.sourceManifestSha256===source.sourceManifestSha256&&job.method===prefs.sourceMethod&&job.engine===sourceRuntime.engine&&job.isaacVersion===sourceRuntime.isaacVersion&&(job.executorBinding?.executorFingerprint===value.runtime.executorFingerprint||value.runtime.physicsFingerprint&&job.physicsFingerprint===value.runtime.physicsFingerprint))source.physicsResults=[...(source.physicsResults||[]).filter(row=>row.jobID!==job.jobID),job];
      bindNodePreview();return;
    }
    if(frame&&event.source===frame.contentWindow&&event.origin===new URL(document.baseURI).origin&&value?.type==='ego-source04-continue'){
      const source=selectedSourceSnapshot(),reply=(accepted,reason)=>event.source.postMessage(
        {type:'ego-source04-continue-result',jobID:value.jobID,accepted,message:reason},event.origin==='null'?'*':event.origin);
      if(stage!=='source_physics'||!source||value.clip!==currentClip||value.sourceID!==source.sourceID||
         value.sourceManifestSha256!==source.sourceManifestSha256){
        reply(false,'当前片段或冻结源已改变。');return;
      }
      void runPipeline(false,value.jobID,reply);
      return;
    }
    if(frame&&event.source===frame.contentWindow&&['null',new URL(document.baseURI).origin].includes(event.origin)&&value?.type==='ego-source-comparison-changed'){
      const source=selectedSourceSnapshot();
      if(value.clip===currentClip&&value.sourceID===source?.sourceID&&value.sourceManifestSha256===source?.sourceManifestSha256)refreshSourceComparison(true);
    }
  });
  const abcCheckLabels={
    source_binding:'输入来源',source_clock:'时间轴',complete_geometry_path:'路径覆盖',observation_fidelity:'观测保真',
    contact_correspondence:'接触对应',nonpenetration:'净空与穿透',temporal_continuity:'运动连续性',
    geometric_events:'几何事件',object_motion_causality:'物体运动依据',bound_A_geometry:'A 路径绑定',
    complete_native_execution:'完整原生执行',physical_constraints:'动力学约束',physical_events:'物理事件',
    tactile_consistency:'触觉一致性',bound_B_force_plan:'B 面力绑定',
    hand_command_feasibility:'腕指指令可行性',actual_contact_correspondence:'实际接触对应'
  };
  let abcPanelKey='';
  function abcKey(source,key){return source.sourceID+'|'+source.sourceManifestSha256+'|'+key;}
  function loadABC(source,key){
    const recordKey=abcKey(source,key);
    if(abcRows.has(recordKey)||abcLoading.has(recordKey))return;
    abcLoading.add(recordKey);
    const address=new URL('../source-physics-20261031/abc-workbench/'+source.sourceID+'/'+key+'.json',document.baseURI);
    void fetch(address,{cache:'no-store'}).then(r=>{if(r.status===404)return null;if(!r.ok)throw Error('无法读取 04 阶段回执');return r.json();})
      .then(row=>{abcRows.set(recordKey,row?.sourceID===source.sourceID&&row?.sourceManifestSha256===source.sourceManifestSha256&&row?.trackingGridSha256===source.sourceBinding?.trackingComponent?.gridSha256&&row?.abcStage===key?row:null);})
      .catch(err=>abcRows.set(recordKey,{message:err.message}))
      .finally(()=>{abcLoading.delete(recordKey);abcPanelKey='';if(stage==='source_physics'&&prefs.sourceMethod===abcMethod){renderSourcePhysics();bindNodePreview();}});
  }
  const abcGeometryMetrics=new Map();
  function readABCGeometry(row){
    const key=row.reportSha256;
    if(abcGeometryMetrics.has(key))return abcGeometryMetrics.get(key);
    const loading=(async()=>{
      try{
        const response=await fetch(new URL('../'+row.reportUrl,document.baseURI),{cache:'no-store'});
        if(!response.ok)throw Error('几何报告读取失败');
        const bytes=await response.arrayBuffer();
        const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');
        if(digest!==key)throw Error('几何报告与阶段回执不一致');
        const report=JSON.parse(new TextDecoder().decode(bytes)),audit=report.audit;
        if(report.stage!=='A'||!audit)throw Error('缺少几何检查记录');
        return {evidence:report.trackingEvidence,exposure:audit.observation?.originalExposureFidelity,site:audit.observation?.sourceSiteMaxM,
          contact:audit.contact?.maximumGapM,contactLimit:audit.contact?.gapLimitM,
          sweep:audit.swept?.minimumGapM,self:audit.selfCollision?.minimumGapM};
      }catch(error){abcGeometryMetrics.delete(key);return {error:error.message};}
    })();
    abcGeometryMetrics.set(key,loading);
    return loading;
  }
  function abcReceiptStale(letter,rows){
    const row=rows[letter];
    if(!row||letter==='A')return false;
    const parent=letter==='C'?'B':'A';
    return !row.predecessorSha256||row.predecessorSha256!==rows[parent]?.reportSha256||abcReceiptStale(parent,rows);
  }
  function abcAllocationBlocked(row){
    return row?.progressPhase==='allocation_blocked'||(row?.status==='needs_input'&&row.actualExecuted===false&&
      ['B','C'].includes(row.abcStage)&&row.physicsSteps===0&&/没有可用的本地 Isaac 6\.1 ABC 执行额度/.test(row.message||''));
  }
  function abcGeometryBlocker(row){
    if(row?.resultKind!=='geometry'||row.handoffReady!==false||['running','queued'].includes(row.status))return '';
    const failed=row.qualification?.failed||[];
    if(failed.length)return 'A 未通过'+failed.map(key=>abcCheckLabels[key]||key).join('、')+'检查';
    return row.handoffReason||'A 尚无可交接的几何候选';
  }
  function abcStageState(letter,row,records){
    if(abcAllocationBlocked(row))return ['原生计算额度不足 · 未启动','warn'];
    if(row?.status==='running')return ['计算中','active'];
    if(row?.status==='queued')return ['排队中','active'];
    if(row?.reportUrl&&abcReceiptStale(letter,records))return ['上游版本已变','warn'];
    if(letter==='B'&&row?.archiveReplay&&row?.frozenReplayMatched)return ['面片复算一致 · 旧 C 验证','ok'];
    if(row?.cached&&row?.handoffReady)return ['复用合格结果','ok'];
    if(letter==='B'&&row?.handoffReady===true&&(row.handoffMode==='conditional_hand_validation'||row.interactionSummary?.handoffState==='conditional_validation'))return ['有条件进入 C 验证','ok'];
    if(row?.handoffReady===true)return [letter==='C'?'整段验收通过':'可交给 '+(letter==='A'?'B':'C'),'ok'];
    if(row?.resultKind==='event_evidence')return ['已提取事件 · 待匹配求解器','warn'];
    if(row?.resultKind==='input_diagnostic')return ['输入诊断已完成','warn'];
    if(row?.status==='cancelled')return ['已取消','warn'];
    if(row?.resultKind==='native_initialization'||(row?.resultKind==='native_force'&&row?.nativeResultUrl&&row?.physicsSteps===0))return ['原生初始化停止 · 0 步','warn'];
    if(row?.status==='partial')return ['已执行部分时段','warn'];
    if(row?.status==='failed')return ['执行失败','warn'];
    if(letter==='A'&&row?.resultKind==='geometry'&&!row.handoffReady)return ['几何已计算 · 尚未交接','warn'];
    if(row?.resultKind||row?.actualExecuted)return ['已计算 · 未通过交接','warn'];
    if(row?.status==='needs_input')return ['输入待补齐','warn'];
    if(row?.message)return ['回执读取异常','warn'];
    if(letter!=='A'&&!row&&abcGeometryBlocker(records.A))return ['未启动 · A 未交接','warn'];
    return [letter==='A'?'待计算':'等待 '+(letter==='B'?'A':'B')+' 交接','pending'];
  }
  function abcProcessRecords(source){
    const binding=sourceBindingFor04(),letters=Object.keys(abcMethods);
    const selection=dependencyBatch?.pipeline?.selection;
    const entry=dependencyBatch?.entries?.find(item=>item.clip===currentClip&&item.sourceMethod===abcMethod);
    const grid=entry?.trackingGridSha256||selection?.trackingGridSha256;
    const sameSource=!source||[entry,entry?.abcCurrentStep,...(entry?.abcSteps||[])].every(r=>
      (!r?.sourceID||r.sourceID===source.sourceID)&&(!r?.sourceManifestSha256||r.sourceManifestSha256===source.sourceManifestSha256));
    const matchingVersion=archiveSelected()?selection?.abcArchiveReplay==='patch_b23'&&Boolean(source):!selection?.abcArchiveReplay;
    const batch=matchingVersion&&sameSource&&selection?.tracking===prefs.tracking&&selection.skeleton===prefs.skeleton&&selection.executionLocation===prefs.executionLocation&&
      selection.engine===sourceRuntime.engine&&selection.isaacVersion===sourceRuntime.isaacVersion&&(!grid||grid===binding.trackingGridSha256)
      ?entry:null;
    const records={};
    for(const letter of letters){
      const receipt=!archiveSelected()&&source&&abcRows.get(abcKey(source,letter));
      const step=batch?.abcSteps?.find(item=>item.abcStage===letter);
      const job=step||((batch?.abcStage||'A')===letter?(batch?.abcCurrentStep||batch):null);
      records[letter]=batch?(window.Source04InteractionSummary?.mergeReceipt(job,receipt)||job):receipt;
    }
    return {records,batch,binding,letters};
  }
  function renderABC(method){
    const source=abcDisplaySource(selectedSourceSnapshot());
    const {records,batch,binding,letters}=abcProcessRecords(source);
    const letter=method.stage,previous=letter==='C'?'B':letter==='B'?'A':null;
    const formal=records[letter],stale=abcReceiptStale(letter,records);
    const canCompare=letter==='A'&&formal?.candidateSearchSha256&&formal.reportSha256&&source&&
      formal.sourceID===source.sourceID&&formal.sourceManifestSha256===source.sourceManifestSha256;
    const candidateKey=canCompare?[formal.runUrl,formal.reportSha256,formal.candidateSearchSha256].join('|'):null;
    const viewState=candidateKey&&abcCandidateViews.get(candidateKey),catalog=viewState?.catalog;
    const params=new URLSearchParams(location.search);
    const candidates=catalog?.candidates||[];
    const displayed=window.Source04FrameReview?.displayedCandidate(catalog,currentClip,params);
    const row=displayed?.row||formal;
    const alternate=Boolean(displayed&&displayed.id!==catalog.selected);
    const key=JSON.stringify([currentClip,letter,binding.trackingGridSha256,source?.sourceID,displayed?.id,viewState?.error,
      letters.map(s=>records[s]?.status==='running'?[s,'running',records[s].progressPhase]:records[s]),batch?.status]);
    function updateBars(){
      for(const bar of extra.querySelectorAll('progress[data-abc-stage]')){
        const item=records[bar.dataset.abcStage];if(!item)continue;
        bar.value=Math.min(100,Math.max(0,item.progress||0));
        const detail=item.message||'正在核对来源';
        bar.nextElementSibling.textContent=detail;
        bar.setAttribute('aria-valuetext',detail);
      }
    }
    if(key===abcPanelKey&&extra.querySelector('[data-abc-panel]')){updateBars();return;}
    abcPanelKey=key;clearExtra();
    const board=el('section','pipeline-abc-board');board.dataset.abcPanel=letter;
    const header=el('header','pipeline-abc-heading');
    header.append(el('h2',null,'ABC 计算过程'),el('span',null,[currentClip,archiveSelected()?'历史 A · B-23 · 同期 C':(source?.sourceBinding?.trackingComponent?.gridSha256?'02 · 30 Hz':null)].filter(Boolean).join('  ·  ')));
    const matched=Object.fromEntries(Object.entries(records).map(([id,receipt])=>[id,
      !abcReceiptStale(id,records)&&receipt?.sourceID===source?.sourceID&&receipt?.sourceManifestSha256===source?.sourceManifestSha256?receipt:null]));
    if(displayed){
      matched.A=displayed.row;
      if(alternate){matched.B=null;matched.C=null;}
    }
    const nav=el('nav','pipeline-abc-nav');nav.setAttribute('aria-label','ABC 阶段');
    for(const stage of letters){
      const reading=!batch&&!records[stage]&&((source&&!abcRows.has(abcKey(source,stage)))||source30Loading[currentClip]);
      const [label,tone]=reading?['读取回执','pending']:abcStageState(stage,records[stage],records);
      const button=el('button','pipeline-abc-tab');button.type='button';button.setAttribute('aria-pressed',String(stage===letter));
      const card=el('article','abc-stage-card');card.dataset.stage=stage;
      card.dataset.selected=String(stage===letter);
      const status=el('span','abc-card-status');
      status.append(el('small','pipeline-abc-tone '+tone,label));
      const title=el('strong',null,abcMethods[stage].label.split(' · ')[1]);
      if(stage==='A'&&displayed)title.append(document.createTextNode(' · '+(alternate?'对照':'本次选用')+' / '+(displayed.label||displayed.id)));
      button.append(el('b','pipeline-abc-letter',stage),title,status);
      if(records[stage]?.status==='running'){
        const bar=el('progress','pipeline-abc-progress');bar.max=100;bar.value=records[stage].progress||0;
        bar.dataset.abcStage=stage;bar.setAttribute('aria-label',stage+' 阶段进度');
        const detail=el('small','pipeline-abc-progress-detail',records[stage].message||'正在核对来源');
        bar.setAttribute('aria-valuetext',detail.textContent);status.append(bar,detail);
      }
      button.onclick=()=>{abcActiveStage=stage;renderSourcePhysics();bindNodePreview();extra.querySelector('[aria-pressed="true"]')?.focus({preventScroll:true});};
      card.append(button);
      const item=matched[stage];
      // Older B receipts published the comparison alongside its native-only input.
      let movie=item?.resultVideo;
      if(stage==='B'&&movie?.endsWith('/AB-geometry-vs-native.mp4'))
        movie=movie.slice(0,movie.lastIndexOf('/')+1)+'B-native.mp4';
      if(stage==='C')movie=item?.cleanVideo?.url;
      if(movie){
        const media=el('div','abc-stage-media');
        const video=el('video');video.muted=true;video.playsInline=true;video.preload='auto';
        const original=new URL('../'+movie,document.baseURI).href;
        if(stage==='A'){
          geometryMovie(item,original).then(url=>{
            if(!video.isConnected)return;
            video.src=url;
            window.ReviewVideoDownloads?.attach(video);
          });
        }else video.src=original;
        video.addEventListener('error',()=>{notice.textContent=stage+' 独立视频无法读取';});
        video.setAttribute('aria-label',stage+' 阶段同步画面');media.append(video);
        const bar=el('div','abc-playback-bar'),notice=el('span','abc-playback-status','对齐源时钟');bar.append(notice);
        if(media.requestFullscreen){
          const expand=el('button','small','全屏');expand.type='button';expand.onclick=()=>media.requestFullscreen().catch(()=>{});bar.append(expand);
        }
        const download=window.ReviewVideoDownloads?.attach(video);
        if(download)bar.insertBefore(download,bar.lastElementChild===notice?null:bar.lastElementChild);
        media.onclick=()=>{if(stage!==letter)button.click();};
        if(stage==='A'){
          // Optional: the same A geometry over the recorded CAM0 picture (rendered next to the A movie).
          const recording=new URL('recording-overlay.mp4',original).href;
          fetch(recording,{method:'HEAD'}).then(r=>{
            if(!r.ok||!video.isConnected)return;
            const toggle=el('button','small','叠加原始画面');toggle.type='button';toggle.setAttribute('aria-pressed','false');
            let plain=null;
            toggle.onclick=event=>{
              event.stopPropagation();
              const on=toggle.getAttribute('aria-pressed')!=='true',at=video.currentTime,playing=!video.paused;
              if(on)plain=video.currentSrc||video.src;
              video.src=on?recording:(plain||original);
              video.addEventListener('loadedmetadata',()=>{video.currentTime=at;if(playing)video.play().catch(()=>{});},{once:true});
              toggle.setAttribute('aria-pressed',on?'true':'false');toggle.textContent=on?'关闭原始画面':'叠加原始画面';
            };
            bar.insertBefore(toggle,notice.nextSibling);
          }).catch(()=>{});
        }
        card.append(media,bar);
      }else{
        const stopReason=!records[stage]&&stage!=='A'&&abcGeometryBlocker(records.A);
        const blank=el('div','abc-stage-empty',reading?'正在读取':records[stage]?.actualExecuted?'暂无同步视频':stopReason||label);
        blank.onclick=()=>button.click();card.append(blank);
      }
      nav.append(card);
    }
    const body=el('div','pipeline-abc-body'),process=el('article','pipeline-abc-process'),output=el('aside','pipeline-abc-output');
    process.append(el('h3',null,letter+' · 过程数据'));
    const hint=el('p','pipeline-abc-description',method.process);
    process.append(hint);
    const metrics=el('dl','pipeline-abc-metrics');
    function metric(label,value){
      if(value==null||value==='')return;
      const cell=el('div');cell.append(el('dt',null,label),el('dd',null,String(value)));metrics.append(cell);
    }
    function measure(value,unit,digits=0){return Number.isFinite(value)?value.toFixed(digits)+' '+unit:null;}
    function ratio(a,b){return Number.isFinite(a)&&Number.isFinite(b)?a+' / '+b:null;}
    const details=el('div','pipeline-abc-details');
    if(stale&&row?.reportUrl){
      details.append(el('p',null,'该回执使用了较早的上游版本。当前来源需要重新计算。'));
    }else if(row){
      const motion=row.motionEvidence;
      if(motion?.segments){
        const names={rising:'上行',descending:'下行',lateral:'侧移',axis_rotation:'轴向改变',translation:'位移',within_resolution:'变化在分辨率内',single_observation:'孤立观测',unknown:'观测缺口'};
        const timeline=el('details','pipeline-abc-timeline');
        timeline.append(el('summary',null,'源物体运动 · '+motion.segments.length+' 个观测时段'));
        const list=el('ol');
        for(const interval of motion.segments)list.append(el('li',null,interval.startS.toFixed(3)+'–'+interval.endS.toFixed(3)+' s · '+(names[interval.kind]||interval.kind)));
        timeline.append(list);details.append(timeline);
        const tactile=motion.tactileActivity;
        if(tactile?.status==='observed'){
          const tactilePanel=el('details','pipeline-abc-timeline'),periods=tactile.activeIntervals||[];
          tactilePanel.append(el('summary',null,'原始逐指触觉 · '+tactile.receiptCount+' 次采样'));
          const bands=el('ul'),names={thumb:'拇指',index:'食指',middle:'中指',ring:'无名指',little:'小指'};
          for(const item of periods)bands.append(el('li',null,(names[item.finger]||item.finger)+' · '+item.startS.toFixed(3)+'–'+item.endS.toFixed(3)+' s'));
          tactilePanel.append(periods.length?bands:el('p',null,'有效采样中没有匹配到活动区间。'));details.append(tactilePanel);
        }else if(tactile)details.append(el('p',null,'逐指触觉时段未知。'));
        details.append(el('p','pipeline-abc-description','时段使用源时钟；物理接触和支撑交接由后续仿真核验。'));
      }
      const e=row.eventEvidence;
      if(e){
        metric('有效物体位姿 / 02 采样',ratio(e.validTrajectorySamples,e.trajectorySamples));
        metric('采纳的相机曝光',measure(e.acceptedExposures,'帧'));
        metric('有效手型 / 对齐采样',ratio(e.handObservations,e.alignedSamples));
        metric('已关联触觉 / 对齐采样',ratio(e.pressureAssociations,e.alignedSamples));
        const names={thumb:'拇指',index:'食指',middle:'中指',ring:'无名指',little:'小指'};
        for(const pair of e.pairs||[]){
          const title=(pair.fingers||[]).map(f=>names[f]||f).join('、');
          const section=el('section','pipeline-abc-pair');
          section.append(el('strong',null,title+' · 事件证据'));
          const items=[];
          if(Number.isFinite(pair.simultaneousContactS))items.push('源触觉重叠 '+measure(pair.simultaneousContactS,'s',3));
          if(Number.isFinite(pair.airborneVisualFrames))items.push('加载后至卸载前 '+pair.airborneVisualFrames+' 帧曝光');
          if(Number.isFinite(pair.settledVisualFrames))items.push('释放后低位 '+pair.settledVisualFrames+' 帧曝光');
          if(Number.isFinite(pair.maxObservedLiftM))items.push('窗口内最高观测增高 '+measure(pair.maxObservedLiftM*1000,'mm',1));
          section.append(el('p',null,items.join('  ·  ')));
          if(pair.rejected)section.append(el('p','pipeline-abc-reason',pair.rejected==='Source cup waypoint order is incompatible with a continuous carry'?'未通过 · 抬升起点、最高点、落位的时间顺序不满足连续搬运检查。':pair.rejected));
          if(pair.riseCrossingBracketS) section.append(el('p',null,'候选上升时刻的片段时间范围 '+pair.riseCrossingBracketS.map(n=>n.toFixed(3)).join('–')+' s · 区间内时刻为推断'));
          if(pair.accepted===true)section.append(el('p',null,'单次搬运候选与证据相容'));
          details.append(section);
        }
        if(e.rejectedApproachSeed?.failedChecks?.includes('wrist_acceleration')){
          const audit=e.rejectedApproachSeed;const rejected=el('p','pipeline-abc-description');
          rejected.textContent='初始腕部提案加速度 '+measure(audit.command?.peakAccelMps2,'m/s²',1)+'，规划限值 '+measure(audit.limits?.peakAccelMps2,'m/s²',1)+'。已改用源手姿初始化几何求解。';details.append(rejected);
        }
        if(e.eventTimingS)for(const [field,label] of [['liftS','候选上升'],['apexS','候选高位'],['placeS','候选落位']])metric(label+' · 片段时间',measure(e.eventTimingS[field],'s',3));
      }
      metric('阶段耗时',measure(row.elapsedSeconds,'s',1));
      if(letter!=='A'&&row.actualExecuted===true&&Number.isInteger(row.physicsSteps)&&row.physicsSteps>0)metric('原生物理步',Number.isFinite(row.physicsTotal)?ratio(row.physicsSteps,row.physicsTotal):row.physicsSteps);
      if(Number.isFinite(row.frames??row.frameCurrent))metric('输出帧',row.frames??row.frameCurrent);
      const checks=row.qualification?.checks||row.assessment?.checks;
      if(checks){
        const list=el('ul','pipeline-abc-checks');
        for(const [name,value] of Object.entries(checks))if(value==null||typeof value==='boolean')list.append(el('li',value==null?'pending':value?'ok':'warn',(abcCheckLabels[name]||name)+' · '+(value==null?'未知':value?'通过':'未通过')));
        if(list.childElementCount)details.append(list);
      }
      const result=row.assessment;
      if(result&&row.actualExecuted===true&&Number.isInteger(row.physicsSteps)&&row.physicsSteps>0){
        if(Number.isFinite(result.maximumLiftOverSettledSupportM))metric('实际最大抬升',measure(result.maximumLiftOverSettledSupportM*1000,'mm',1));
        if(letter==='C')metric('修复段目标区双指共同带载',measure(result.regionalTwoFingerLongestS,'s',3));
        if(Number.isFinite(result.finalCommandVsActualRmsM))metric('指令与实测姿态偏差',measure(result.finalCommandVsActualRmsM*1000,'mm',1));
      }
    }
    const chartPanel=el('div','abc-frame-review');
    process.replaceChildren(chartPanel);
    const archive=el('details','abc-process-archive');archive.append(el('summary',null,'阶段来源、数值与原验收记录'));
    archive.append(hint);
    if(metrics.childElementCount)archive.append(metrics);
    archive.append(details);process.append(archive);
    if(!stale&&letter==='A'&&row?.resultKind==='geometry'&&row.reportSha256){
      let reading=false;
      archive.addEventListener('toggle',async()=>{
        if(!archive.open||reading)return;
        reading=true;
        const geometry=await readABCGeometry(row);
        if(!archive.isConnected)return;
        if(geometry.evidence?.status==='bound'){
          const q=geometry.evidence;
          metric('02 原始位置 · 未知 / 弱 / 有支持 / 较强',q.originalObjectPositionTiers?.join(' / '));
          metric('02 已纳入的视觉更新',ratio(geometry.exposure?.acceptedObjectExposures,q.acceptedVisualExposures));
          metric('03 原始腕位 · 未知 / 弱 / 有支持 / 较强',q.originalWristPositionTiers?.join(' / '));
          for(const [finger,tiers] of Object.entries(q.originalFingerTiers||{})){
            const name={thumb:'拇指',index:'食指',middle:'中指',ring:'无名指',little:'小指'}[finger]||finger;
            metric('03 '+name+' · 未知 / 弱 / 有支持 / 较强',tiers.join(' / '));
          }
          metric('控制时钟上的插值采样',q.interpolatedControlSamples);
        }
        for(const [label,value] of [['最大手节点偏差',geometry.site],['接触区域最大间隙',geometry.contact],['接触间隙上限',geometry.contactLimit],['手物扫掠最小净空',geometry.sweep],['自碰撞最小净空',geometry.self]]){
          if(Number.isFinite(value))metric(label,measure(value*1000,'mm',2));
        }
        if(geometry.error)details.append(el('p',null,geometry.error));
        if(geometry.error)reading=false;
      });
    }
    output.append(el('h3',null,'执行结果'));
    if(candidates.length>1){
      const group=el('div','abc-candidate-picker'),label=el('label',null,'当前查看');
      const select=el('select');select.setAttribute('aria-label','A 几何候选');
      for(const item of candidates){
        const option=el('option',null,item.label||item.id);option.value=item.id;select.append(option);
      }
      select.value=displayed.id;
      select.onchange=()=>{
        const transport=api.getABCTransport();
        abcCandidateFocus={key:candidateKey,focus:window.Source04FrameReview.focusTime(),master:transport.time};
        try{
          const address=new URL(location.href);address.searchParams.set('geometryCandidate',select.value);
          address.searchParams.set('geometrySearch',formal.candidateSearchSha256);
          history.replaceState(null,'',address);
        }catch{return;}
        renderSourcePhysics();
        extra.querySelector('.abc-candidate-picker select')?.focus({preventScroll:true});
      };
      label.append(select);group.append(label);output.append(group);
      const primary=candidates.find(c=>c.id===catalog.selected);
      const handoffLabel=primary?.row?.candidateReadyForPhysics===true?'正式交接依据':'当前诊断参考（尚未交接）';
      output.append(el('small','abc-candidate-handoff',handoffLabel+' · '+(primary.label||primary.id)));
    }else if(viewState?.error)output.append(el('p','abc-chart-note',viewState.error));
    const [state,tone]=abcStageState(letter,formal,records);
    output.append(el('strong','pipeline-abc-tone '+tone,state));
    if(!stale||!row?.reportUrl){
      for(const message of new Set([row?.message,row?.handoffReason,row?.fixtureReason,row?.exportMessage].filter(Boolean)))output.append(el('p',null,message));
      if(letter==='A'&&row?.qualification?.readyForNextStage===true&&row.handoffReady===false&&!row.fixtureUrl&&!row.handoffReason)
        output.append(el('p',null,'几何验收已通过。B 仍缺少与当前 02／03 来源匹配的物理场景包。'));
      if(letter==='A'&&row?.resultKind==='geometry'&&row.handoffReady===false&&!row.fixtureUrl&&row.qualification?.checks?.object_motion_causality==null)
        output.append(el('p',null,'初始运动状态待证，当前来源也没有绑定 B 的物理场景。'));
      if(row?.resultKind==='input_diagnostic')output.append(el('p',null,'尚未生成几何轨迹。'));
      if(row?.reportUrl){
        const links=[[row.reportUrl,row.resultKind==='input_diagnostic'?'查看输入诊断':'查看验收报告'],[row.candidateSearchUrl,'候选与失败时段'],[row.eventDiagnosticUrl,'事件诊断'],[row.motionEvidenceUrl!==row.reportUrl&&row.motionEvidenceUrl,'源运动时序'],[row.wholeHandTactileUrl,'全手触觉回放'],[row.wholeHandCurvesUrl,'逐指与掌部曲线'],[row.wholeHandDataUrl,'全手触觉数据'],[row.outputDataUrl,'轨迹数据']].filter(([url])=>url).map(([url,label])=>({url:'../'+url,label}));
        const group=el('div','pipeline-abc-links');fileLinks(group,links);output.append(group);
      }
    }else output.append(el('p',null,'上游版本已更新。'));
    if(!row&&source30Cache[currentClip]?.error){
      output.append(el('p',null,source30Cache[currentClip].error));
      const retry=el('button','small','重新读取 02／03');retry.type='button';retry.onclick=()=>loadSource30(currentClip,true);output.append(retry);
    }
    if(!row){
      const blocker=previous&&records[previous];
      const text=previous?(blocker?.handoffReady===true?'上游已交付，本阶段暂无执行回执。':previous+' 尚未交付合格结果，本阶段尚无执行数据。'):batch?.message||'当前来源暂无 A 的计算回执。';
      output.append(el('p',null,text));
      if(previous){const jump=el('button','small','查看 '+previous+' 的过程');jump.type='button';jump.onclick=()=>nav.querySelectorAll('.pipeline-abc-tab')[letters.indexOf(previous)].click();output.append(jump);}
    }
    const resultDetails=el('details','abc-result-details');
    resultDetails.append(el('summary',null,'执行详情与下载'));
    while(output.firstChild)resultDetails.append(output.firstChild);
    const space=el('section','abc-space-slot'),hand=el('section','abc-hand-slot');
    output.append(space,hand,resultDetails);
    body.append(process,output);board.append(header,nav);
    const summary=!stale&&source&&formal?.sourceID===source.sourceID&&formal?.sourceManifestSha256===source.sourceManifestSha256&&
      window.Source04InteractionSummary?.render(formal,letter,abcCheckLabels,candidates);
    if(summary)board.append(summary);
    board.append(body);extra.append(board);
    const retained=abcCandidateFocus?.key===candidateKey?abcCandidateFocus:null;
    abcCandidateFocus=null;
    void window.Source04FrameReview.mount(chartPanel,matched,letter,t=>api.seekABCSourceTime(t),api.getABCTransport,retained);
    if(candidateKey&&!viewState){
      const entry={catalog:null};abcCandidateViews.set(candidateKey,entry);
      window.Source04FrameReview.readCandidateViews(formal).then(value=>{entry.catalog=value;})
        .catch(err=>{entry.error=err.message||'候选预览暂不可读';})
        .finally(()=>{if(stage==='source_physics'&&prefs.sourceMethod===abcMethod&&abcActiveStage==='A'&&selectedSourceSnapshot()?.sourceID===formal.sourceID)renderSourcePhysics();});
    }
    if(source&&!archiveSelected())for(const stage of letters)loadABC(source,stage);
  }
  function renderPlacementHistory(){
    clearExtra();
    if(!placementHistory){extra.append(el('p','pipeline-settings-note','正在读取历史执行。'));void loadPlacementHistory();return;}
    const row=historicalPlacementRow(),panel=el('article','pipeline-evidence-card');
    panel.append(el('h3',null,'04 输出 · 放置 '+placementVersion));
    if(!row){panel.append(el('p',null,placementHistory.error||(placementVersion==='v3'?'保留旧兼容代码，当前片段没有核验通过的可回放档案。':'当前片段没有此版本的可核验回放。')));extra.append(panel);return;}
    panel.append(el('p',null,'原始来源 · '+sourceLabel(row.tracking)+' · '+sourceLabel(row.skeleton)+' · '+row.jobID));
    const metrics=[];
    if(Number.isFinite(row.liftM))metrics.push('最大抬升 '+(row.liftM*1000).toFixed(1)+' mm');
    if(Number.isFinite(row.carryS))metrics.push('连续离面搬运 '+row.carryS.toFixed(3)+' s');
    if(Number.isFinite(row.endpointM))metrics.push('候选终点误差 '+(row.endpointM*1000).toFixed(1)+' mm');
    if(metrics.length)panel.append(el('p',null,metrics.join(' · ')));
    if(!row.completed&&row.stopReason){
      const reason={final_command_clearance:'下发动作的净空检查未通过'}[row.stopReason]||row.stopReason;
      panel.append(el('p',null,'部分执行 · '+reason));
    }
    panel.append(el('p',null,(row.physicalPass?'物理通过':'整体验收未通过')+' · 历史回放 · 05 不接收'));
    fileLinks(panel,[[row.reportUrl,'物理报告'],[row.receiptUrl,'执行回执'],[row.nativeTraceUrl,'原生轨迹']].filter(([url])=>url).map(([url,label])=>({url:'../'+url,label})));
    extra.append(panel);
  }
  function renderSourcePhysics(){
    if(historicalPlacement()){renderPlacementHistory();return;}
    if(prefs.sourceMethod===abcMethod){renderABC(abcMethods[abcActiveStage]);return;}
    const upstream04=sourceBindingFor04();
    if(!upstream04.trackingGridSha256&&selectedSourceSnapshot()?.snapshotCache?.object?.geometry_m?.type!=='fixed_plane'){
      clearExtra();
      extra.append(el('p','pipeline-settings-note',currentClip in source30Cache?'请先计算 02 当前所选的 30 Hz 轨迹。':'正在读取 02 的 30 Hz 轨迹。'));
      return;
    }
    const address=new URL('source-workflow-v2.html',document.baseURI);address.searchParams.set('clip',currentClip);address.searchParams.set('stage','04');address.searchParams.set('embed','node');address.searchParams.set('tracking',prefs.tracking);address.searchParams.set('skeleton',prefs.skeleton);address.searchParams.set('sourceMethod',prefs.sourceMethod);address.searchParams.set('sourceOutput',prefs.sourceOutput);address.searchParams.set('outputHz','30');if(upstream04.sourceBundle)address.searchParams.set('sourceBundle',upstream04.sourceBundle);const sourceHash=upstream04.sourceManifestSha256;if(upstream04.trackingGridSha256)address.searchParams.set('trackingGridSha256',upstream04.trackingGridSha256);if(sourceHash)address.searchParams.set('sourceManifestSha256',sourceHash);address.searchParams.set('executionLocation',prefs.executionLocation);address.searchParams.set('engine',sourceRuntime.engine);address.searchParams.set('isaacVersion',sourceRuntime.isaacVersion);
    const existing=extra.querySelector('iframe');if(existing?.dataset.sourceAddress===address.href)return;
    clearExtra();const frame=el('iframe','pipeline-source-physics-frame');frame.title='04 · 原动作物理还原与真实源任务';frame.dataset.sourceAddress=address.href;frame.src=address.href;frame.setAttribute('loading','lazy');extra.appendChild(frame);
  }
  function renderPhysics(force=false){
    const record=selectedPhysical(),key=JSON.stringify([currentClip,prefs.tracking,prefs.skeleton,prefs.robot,prefs.retarget,prefs.object,prefs.sceneSet,prefs.scene,prefs.seed,prefs.environment,prefs.prefixPolicy,prefs.referencePolicy,prefs.correctionProfile,prefs.proposal,prefs.engine,prefs.executionLocation,prefs.isaacVersion,prefs.sourceMethod,prefs.layer,stage,prefs.augmentationEnabled,prefs.augmentationVariant,prefs.physics,prefs.improve,prefs.physicsCompare,snapshot?.sourceBundle,snapshot?.targetRevision]);
    if(!force&&physicsKey===key&&extra.childNodes.length)return;physicsKey=key;
    clearExtra();
    if(!(prefs.robot==='wujihand2_left'&&prefs.engine==='mujoco')&&!isIsaac(prefs)){extra.appendChild(el('div','pipeline-empty','本体与后端组合不匹配，请在05选择Wuji／MuJoCo或FR3＋Sharpa／Isaac。'));return;}
    const chosen=stage==='improve'?prefs.improve:prefs.physics;
    const methods=currentPhysicalMethods().filter(m=>prefs.physicsCompare==='all'||m.id===chosen);
    if(!methods.length){extra.appendChild(el('div','pipeline-empty',stage==='improve'&&!prefs.augmentationEnabled?'暂无可沿用的 05 回放':'暂无匹配回放'));return;}
    const exact=methods.every(m=>(m.sourceBundle||record.sourceBundle)===snapshot?.sourceBundle);
    if(!exact)extra.appendChild(el('p','pipeline-video-caption','包含历史回放，与当前来源不同。'));
    const tools=el('div','pipeline-media-tools'),play=el('button',null,'同步播放'),range=el('input'),clock=el('span','mono','0.00s');range.type='range';range.min='0';range.max='1';range.step='.01';range.value='0';tools.append(play,range,clock);extra.appendChild(tools);
    const identities=methods.map(m=>m.executionId).filter(Boolean);
    if(methods.length>1&&identities.length)extra.appendChild(el('p','pipeline-video-caption',methods.length+' 个结果 · '+new Set(identities).size+' 次独立执行'));
    const grid=el('div','pipeline-physical-grid'),videos=[];extra.appendChild(grid);
    const physicalLabels={R0:'R0 · 原目标直接回放',contact:'有界接触修正',cem:'有界物理搜索'};
    for(const m of methods){const card=el('article','pipeline-physical-card'+((stage==='improve'?prefs.improve:prefs.physics)===m.id?' selected':''));card.appendChild(el('h3',null,physicalLabels[m.id]||m.label));
      const url=prefs.layer==='diagnostic'?m.diagnostic:m.clean;
      if(m.engine==='isaac'&&prefs.layer==='diagnostic'&&m.diagnostic===m.clean&&m.clean)card.appendChild(el('p','pipeline-video-caption','当前视频为纯物理画面；对象接触力、接触点和有效掩码见下方NPZ，尚无触觉叠加视频。'));
      if(url){const video=el('video');video.controls=true;video.preload='metadata';video.playsInline=true;video.src=url;video.dataset.method=m.id;videos.push(video);card.appendChild(video);}
      else if(m.frameSequence?.length)sequencePlayer(card,m.frameSequence,prefs.layer==='diagnostic');
      else card.appendChild(el('p',null,'此版本未保存视频或逐帧图像。'));
      card.appendChild(el('p',null,`${m.embodiment} · ${sourceLabel(m.sourceHand)} · ${sourceLabel(m.sourceTracking)}`+(physicalCompatible(m)?' · 与所选方法一致':' · 查看保存输入，与当前节点选择不同')));
      card.appendChild(el('p','pipeline-breadcrumb','物理来源：'+(m.sourceBundle||record.sourceBundle||'未登记')));
      card.appendChild(el('p',null,(m.fullHorizon?'动力学回放完成':'动力学完整性见报告')+' · '+physicalTaskOutcome(m)+' · '+(m.qualified?'动作监督合格':'未获动作训练资格')));
      if(m.optimizerSummary?.reusedSameExecution)card.appendChild(el('p','pipeline-completion-note','本结果复用已有物理执行，未新增独立成功；提案与采用依据另行保留。'));
      if(m.contactEstablished!==undefined&&m.contactEstablished!==null)card.appendChild(el('p',null,(m.contactEstablished?'已建立实际手物接触':'尚未建立合格接触')+(Number.isFinite(m.contactDurationS)?` · 双指接触 ${m.contactDurationS.toFixed(2)}秒`:'')));
      if(m.completion){const p=m.completion.plan;card.appendChild(el('p','pipeline-completion-note',`仿真补全：保留源帧 ${p.firstRetainedSourceIndex}–${p.lastRetainedSourceIndex}；裁剪准备段 ${p.trimmedPrefixSeconds.toFixed(3)}秒；物体生成参考源帧 ${m.completion.generatedReferenceSourceIndices.join('、')||'无'}；手型生成参考源帧 ${m.completion.generatedHandReferenceSourceIndices?.join('、')||'无'}。视频和触觉来自实际动力学；生成段不是真人测量。初态采用首个可用候选，支撑为推断模型。`));}
      if(m.sparseReference){const p=m.sparseReference,objects=Array.isArray(p.objectObservedMask)?p.objectObservedMask.filter(Boolean).length:'未知',robots=Array.isArray(p.robotObservedMask)?p.robotObservedMask.filter(Boolean).length:'未知',generated=Array.isArray(p.generatedRobotSourceIndices)?p.generatedRobotSourceIndices.length:'未知',preserved=p.sourceObjectObservationsUnchanged===true&&p.sourceHandObservationsUnchanged===true;card.appendChild(el('p','pipeline-completion-note pipeline-sparse-reference-note',`稀疏观测：${objects}个物体锚点，${robots}个机器人锚点；${generated}帧机器人命令为生成种子，${preserved?'原观测未补造':'原观测保持状态见来源记录'}。物理输出非真人缺帧真值。`));}
      if(m.reconstructionAssessment){const a=m.reconstructionAssessment;card.appendChild(el('p','pipeline-completion-note',`重建一致性：${a.anchorCount}个视觉候选锚；位置RMS ${a.objectPositionRms_m===null?'未知':(a.objectPositionRms_m*1000).toFixed(1)+' mm'}；${a.passesDevelopmentResidualScreen?'通过开发残差筛查':'未通过／约束不足'}。独立人体精度未验收，任务成败另列。`));}
      if(m.initialStateBinding?.version==='current-coarse-plane-initial-v1')card.appendChild(el('p','pipeline-completion-note','支撑来源：当前片段的粗略参考平面与所选物体初态；碰撞垫的形状和厚度是推测，未独立测量。'));
      if(m.actionChanges)card.appendChild(el('p',null,`动作修正：腕位 ${(1000*m.actionChanges.wrist_translation_max_m).toFixed(1)}mm · 腕相对角 ${(m.actionChanges.wrist_rotation_geodesic_max_deg??m.actionChanges.wrist_euler_max_deg).toFixed(1)}° · 指关节 ${m.actionChanges.finger_joint_max_deg.toFixed(1)}°`));
      if(m.initialPose){const p=m.initialPose,tilt=Number.isFinite(p.original_axis_tilt_deg)&&Number.isFinite(p.corrected_axis_tilt_deg)?`倾角 ${p.original_axis_tilt_deg.toFixed(2)}° → ${p.corrected_axis_tilt_deg.toFixed(2)}°`:'采用当前所选追踪初态',settle=Number.isFinite(p.free_settle_translation_m)?`；自由落稳位移 ${(1000*p.free_settle_translation_m).toFixed(2)}mm`:'';card.appendChild(el('p',null,`原图初态：${p.source_clip} · ${tilt} · ${p.support_kind}${settle}`));}
      if(m.metrics){const fmt=v=>Number.isFinite(v)?(v*1000).toFixed(1)+'mm':'—';card.appendChild(el('p',null,`抬升 ${fmt(m.metrics.maximum_object_lift_m??m.metrics.maximumLiftM)} · 终点 ${fmt(m.metrics.final_reference_error_m??m.metrics.finalTargetErrorM)} · 穿入 ${fmt(m.metrics.maximum_penetration_m??m.metrics.maximumPenetrationM)}`));}
      const links=el('div','pipeline-file-links');fileLinks(links,m.artifacts);card.appendChild(links);grid.appendChild(card);
    }
    if(chosen==='R4'&&record?.initialReview){const card=el('article','pipeline-output-card');card.appendChild(el('h3',null,'同一原始双目首帧 · 初态纠错'));const image=el('img');image.src=record.initialReview;image.alt='normal-8同源首帧：上方旧V6，下方静止视觉重估；原物体与底座不替换';image.style.width='100%';card.appendChild(image);fileLinks(card,[{url:record.sourceIdentityReview,label:'录制／帧／目标身份及初态指标'}]);extra.appendChild(card);}
    if(!videos.length){tools.hidden=true;return;}
    let linked=false,playRequest=0,master=videos[videos.length-1];
    const stopLinked=()=>{linked=false;playRequest++;play.textContent='同步播放';play.setAttribute('aria-pressed','false');videos.forEach(v=>v.pause());};
    play.setAttribute('aria-pressed','false');
    const duration=()=>Math.max(...videos.map(v=>Number.isFinite(v.duration)?v.duration:0));
    const seek=t=>{for(const v of videos)if(Number.isFinite(v.duration))v.currentTime=Math.min(t,Math.max(0,v.duration-.01));clock.textContent=t.toFixed(2)+'s';};
    for(const v of videos){v.onloadedmetadata=()=>range.max=duration()||1;v.ontimeupdate=()=>{if(v!==master)return;const t=v.currentTime;range.value=t;clock.textContent=t.toFixed(2)+'s';if(linked)for(const other of videos)if(other!==v&&Number.isFinite(other.duration)&&Math.abs(other.currentTime-Math.min(t,other.duration))>.16)other.currentTime=Math.min(t,Math.max(0,other.duration-.01));};v.onpause=()=>{if(linked&&!v.ended)stopLinked();};v.onended=()=>{if(linked&&v===master)stopLinked();};}
    play.onclick=async()=>{if(linked){stopLinked();return;}linked=true;const request=++playRequest;play.textContent='暂停';play.setAttribute('aria-pressed','true');const results=await Promise.allSettled(videos.map(v=>v.play()));if(request===playRequest&&results.some(r=>r.status==='rejected'))stopLinked();};range.oninput=()=>seek(Number(range.value));
  }
  function replacementObject(){const id=imported()||prefs.object==='recorded'?snapshot?.targetModel:prefs.object;return {selection:prefs.object,model:(data.objects||[]).find(o=>o.id===id)||(snapshot?.externalObjectModel?.id===id?snapshot.externalObjectModel:{id}),physicsPrior:window.EGO_OBJECT_PRIORS?.[id]||null,sizeRange:[prefs.sizeMin,prefs.sizeMax],requiresNewContactSolve:prefs.object!=='recorded'};}
  const recordedTools=$('targetEditor')?.closest?.('.target-tools');
  const toolsHome=recordedTools?.parentNode,toolsNext=recordedTools?.nextSibling;
  const objectChoice=document.querySelector('#targetEditor #targetObjectModel'),choiceLabel=objectChoice?.previousElementSibling;
  const choiceHome=objectChoice?.parentNode,choiceNext=objectChoice?.nextSibling;
  objectChoice?.addEventListener('change',()=>{if(stage==='tracking'&&recordedTools)recordedTools.open=true;});
  let sourceInputsKey='';
  function mountSourceInputs(){
    const host=$('pipelineRecordedInputs'),active=stage==='tracking'&&currentClip&&!snapshot?.loading;
    host.hidden=!active;
    const editable=active&&!imported()&&!snapshot.externalTrackingReport;
    if(recordedTools)recordedTools.hidden=!editable;
    if(recordedTools&&editable&&recordedTools.parentNode!==host){
      host.appendChild(recordedTools);
      if(choiceLabel&&objectChoice)$('pipelineRecordedChoice').append(choiceLabel,objectChoice);
      // the pose editor's own model choice lives inside the folded editor (not a second top-level model selector)
      recordedTools.querySelector('summary').after($('pipelineRecordedChoice'));
      recordedTools.querySelector('summary').textContent='目标位姿编辑（录制交互物体与位姿）';
    }
    if(recordedTools&&!editable&&recordedTools.parentNode===host){
      if(choiceLabel&&objectChoice){choiceHome.insertBefore(choiceLabel,choiceNext);choiceHome.insertBefore(objectChoice,choiceNext);}
      toolsHome.insertBefore(recordedTools,toolsNext||null);
    }
    if(!active)return;
    const id=snapshot.targetModel,revision=snapshot.targetRevision||'default';
    const key=JSON.stringify([currentClip,revision,id,Boolean(editable)]);
    if(sourceInputsKey===key)return;
    sourceInputsKey=key;
    const model=(data.objects||[]).find(o=>o.id===id)||snapshot.externalObjectModel;
    $('pipelineRecordedObject').textContent='录制物体 · '+(model?.label||id||'待确认');
    $('pipelineRecordedObject').hidden=true;   // 2026-11-30: the 02 object model is chosen once (02 物体模型（整条录制）)
  }
  function renderObjects(){
    physicsKey='';clearExtra();const spec=replacementObject(),model=spec.model,panel=el('article','pipeline-output-card');
    panel.appendChild(el('h3',null,model.label||model.id||'物体待确认'));
    const illustration=el('div','pipeline-object-illustration');
    if(window.EgoObjectPreview)window.EgoObjectPreview.mount(illustration,model);
    else illustration.appendChild(el('p',null,'三维预览未能加载；对象配置仍可查看。'));
    panel.appendChild(illustration);
    const prior=spec.physicsPrior;
    panel.appendChild(el('p',null,Number.isFinite(prior?.massKg)?('质量 '+(prior.massKg*1000)+' g · 用户提供'):'当前物体尚无仿真物理配置。'));
    if(!model.meshAvailable)panel.appendChild(el('p',null,'此工作流暂无匹配的碰撞网格。'));
    else if(spec.requiresNewContactSolve)panel.appendChild(el('p',null,'替换后需重新求解接触。'));
    const details=el('details','pipeline-result-details');
    details.append(el('summary',null,'物体参数'),el('pre','pipeline-recipe',JSON.stringify(spec,null,2)));panel.appendChild(details);extra.appendChild(panel);
  }
  function renderScenes(){
    physicsKey='';clearExtra();
    if(prefs.sceneSet==='native_local'){if(window.EgoNativeScene)window.EgoNativeScene.render({host:extra,selection:prefs,methods:currentPhysicalMethods(),catalog:data.nativeSceneCatalog||window.EGO_NATIVE_SCENE_CATALOG});else extra.appendChild(el('p','pipeline-empty','本地场景模块尚未载入。'));return;}
    if(prefs.sceneSet==='deployment'&&isIsaac(prefs)&&window.EgoNativeScene){window.EgoNativeScene.render({host:extra,selection:prefs,methods:currentPhysicalMethods(),catalog:data.nativeSceneCatalog||window.EGO_NATIVE_SCENE_CATALOG});return;}
    if(prefs.sceneSet==='deployment'){
      const panel=el('article','pipeline-output-card'),physical=currentPhysicalMethods().find(m=>m.clean);
      panel.appendChild(el('h3',null,'目标本体默认仿真环境 · 08计算前使用'));
      panel.appendChild(el('p',null,'默认采用所选本体执行器的场景和录制原物体；新物体／新环境必须重解后才能输出为对应结果。当前历史回放绑定其报告中的实际场景，不证明真实部署环境已完成标定。'));
      if(physical){const video=el('video');video.src=physical.clean;video.controls=true;video.preload='metadata';panel.appendChild(video);fileLinks(panel,(physical.artifacts||[]).filter(a=>a.label.includes('报告')));}
      else panel.appendChild(el('p',null,'当前本体尚无同源场景回放；计算入口会检查其环境与模型支持。'));
      extra.appendChild(panel);return;
    }
    if(prefs.sceneSet==='source_scene'){const panel=el('article','pipeline-scene'),image=el('img');image.src=$('camera0').src||'';image.alt='当前录制场景';panel.appendChild(image);const info=el('div','pipeline-scene-info');info.appendChild(el('h3',null,'录制来源场景'));info.appendChild(el('p',null,'采用当前录制的场景参考。对象替换单独由“交互物体替换”节点管理；本图仍是原始记录。'));panel.appendChild(info);extra.appendChild(panel);return;}
    const scene=(data.scenes||[]).find(c=>c.id===prefs.scene);
    if(!scene){extra.appendChild(el('div','pipeline-empty','没有已保存场景预览；所选环境可保存为流程配置。'));return;}
    const panel=el('article','pipeline-scene'),image=el('img');image.src=scene.views[prefs.sceneView]||Object.values(scene.views)[0];image.alt=scene.id+' 已保存随机场景';const info=el('div','pipeline-scene-info');info.appendChild(el('h3',null,scene.id+' · 场景预览'));
    info.appendChild(el('p',null,'调用既有随机场景的布局、杂物和支撑配置。此图保留原场景的对象与本体；替换对象后的新执行需另算。机器人：'+scene.robot));
    info.appendChild(el('pre',null,JSON.stringify({观测与动态条件:prefs.environment,姿态:scene.pose,杂物:scene.clutter,初始XY:scene.sourceXY,目标XY:scene.goalXY,场景种子:scene.seed,新实验种子:prefs.seed,独立替换对象:replacementObject().model.id},null,2)));
    if(data.sceneManifest)fileLinks(info,[{url:data.sceneManifest,label:'原始场景参数与种子'}]);panel.append(image,info);extra.appendChild(panel);
  }
  function recipe(){const physical=selectedPhysical();return {schema:'ego-pipeline-workflow-v1',stageOrderVersion:3,clip:currentClip,segment:window.EgoSegmentReference?.(currentClip),selection:{...prefs},stage,
    source:{bundle:snapshot?.sourceBundle,targetRevision:snapshot?.targetRevision,targetModel:snapshot?.targetModel,
      indexedArtifactRecord:data.clips?.[currentClip]||null,indexMatchesCurrentSource:data.clips?.[currentClip]?.sourceBundle===snapshot?.sourceBundle},
    nodes:stages.map(s=>({id:s.id,position:positions[s.id],selection:keyFor(s.id)?prefs[keyFor(s.id)]:currentClip,...(s.id==='improve'?{methodScope:prefs.improveScope}:{})})),connections:edges.map(([from,to,role,label])=>({from,to,role:role||'trajectory',label,required:!['comparison','provenance','result'].includes(role),executionDependency:!['configuration','comparison','provenance'].includes(role),...(role==='result'?{alternativeGroup:'selected_physical_result'}:{})})),
    cachedPhysics:{status:physical?.status,sourceBundle:physical?.sourceBundle,matchesCurrentSource:sourceMatches(physical),methods:currentPhysicalMethods().map(m=>({id:m.id,physicalPass:m.physicalPass,trainingEligible:m.qualified,artifacts:m.artifacts}))},
    replacementObject:replacementObject(),scene:{source:prefs.sceneSet,condition:prefs.environment,case:prefs.sceneSet==='native_local'?window.EgoNativeScene?.describe(prefs):prefs.sceneSet==='random100'?(data.scenes||[]).find(s=>s.id===prefs.scene)||null:null},
    dependencyMeaning,execution:{automaticallyStarted:false,selectedStageComputable:!executionBlock(),requiresExplicitCompute:true},
    qualification:{humanMetricTruth:false,robotActionTrainingEligible:currentPhysicalMethods().some(m=>m.qualified)}};}
  function outputPhysicalRunMatches(run,selection){
    if(isIsaac(selection))return run.method==='pipeline_isaac_r0'&&selection.improve==='R0'&&run.selection?.engine==='isaac';
    const solver=selection.improve,proposal=solver==='cem'?(selection.proposal||'none'):'none';
    const method=solver==='cem'&&proposal==='local_proxy'?'pipeline_physics_world_model':'pipeline_physics_'+solver.toLowerCase();
    const actualProposal=run.method==='pipeline_physics_world_model'?'local_proxy':run.method==='pipeline_physics_cem'?(run.selection?.proposal||'none'):'none';
    return run.method===method&&actualProposal===proposal&&['correctionProfile','referencePolicy','prefixPolicy'].every(k=>run.selection?.[k]===selection[k]);
  }
  function renderOutput(){
    physicsKey='';clearExtra();
    const preview=el('section','pipeline-output-preview');preview.id='pipelineOutputPreview';extra.appendChild(preview);
    refreshOutputPreview();
    const grid=el('div','pipeline-output-grid');
    const source04=selectedSourceSnapshot();
    const nativeSource=source04?.physicsResults?.filter(row=>row.engine===sourceRuntime.engine&&(row.executionLocation||'remote')===prefs.executionLocation&&row.isaacVersion===sourceRuntime.isaacVersion&&row.method===placementMethod&&(row.sourceScene||'recorded')==='recorded'&&(row.algorithm||row.contactController)===placementAlgorithm&&row.actualExecuted===true).at(-1);
    if(nativeSource){const card=el('article','pipeline-output-card');card.style.gridColumn='1 / -1';const adapter=window.SOURCE_PHYSICS_INDEX?.runtimeAdapters?.isaac61, historical=adapter?.executorFingerprint!==nativeSource.executorBinding?.executorFingerprint&&(!adapter?.physicsFingerprint||adapter.physicsFingerprint!==nativeSource.physicsFingerprint);card.appendChild(el('h3',null,'04 · Isaac6.1源手'+(historical?'已有失败案例 · 当前修复待验证':'实际执行')));const state=nativeSource.source04Summary;card.appendChild(el('p',null,(state?[state.executionStatus,state.fidelityStatus,state.taskResult].join(' · '):'实际执行已记录')+'；未作为合格训练示范。'));if(nativeSource.videoUrl){const video=el('video');video.src=new URL('../'+nativeSource.videoUrl,document.baseURI).href;video.controls=true;video.preload='metadata';video.style.width='100%';card.appendChild(video);}fileLinks(card,[{label:'下载源物理执行完整包 ZIP',url:'../'+nativeSource.exportZipUrl},{label:'实际执行与接触报告',url:'../'+nativeSource.reportUrl},{label:'手指跟踪偏差诊断',url:'../'+nativeSource.nativeJointTrackingUrl}].filter(row=>!row.url.endsWith('undefined')));grid.appendChild(card);}
    if(source04?.outputContract?.outputHz===30){const card=el('article','pipeline-output-card');card.style.gridColumn='1 / -1';card.appendChild(el('h3',null,'04 · 当前源输入与30Hz参考'));card.appendChild(el('p',null,'与当前02／03方法、版本及时间轴匹配；参考重采样已标记。实际物理执行与训练资格仍分别记录。'));if(source04.geometryReplay?.videoUrl){const video=el('video');video.src=new URL('../'+source04.geometryReplay.videoUrl,document.baseURI).href;video.controls=true;video.preload='metadata';video.style.width='100%';card.appendChild(video);}fileLinks(card,[{label:'下载30Hz参考NPZ',url:'../'+source04.outputReferenceUrl},{label:'下载当前源输入包',url:'../'+source04.sourceArchiveUrl}]);grid.appendChild(card);}

    const source=data.clips?.[currentClip],matchedSource=source?.sourceBundle===snapshot?.sourceBundle;
    const runs=(data.pipelineRuns?.[currentClip]||[]).filter(r=>runtimeMatches(r)&&r.sourceBundle===snapshot?.sourceBundle&&r.sourceManifestSha256===source?.sourceManifestSha256&&['tracking','skeleton','robot','retarget','engine','isaacVersion'].every(k=>r.selection?.[k]===prefs[k])&&sceneSelectionMatches(r.selection)&&(!r.method.startsWith('pipeline_physics_')&&r.method!=='pipeline_isaac_r0'||outputPhysicalRunMatches(r,prefs))&&(!['pipeline_export','pipeline_isaac_export'].includes(r.method)||['improve','object','sceneSet','environment'].every(k=>r.selection?.[k]===prefs[k])));
    const entries=[['来源与追踪',matchedSource?(source.artifacts||[]):[],'这些文件保留候选状态与原始传感来源。'],['机器人动作与模拟触觉',currentPhysicalMethods().flatMap(m=>(m.artifacts||[]).map(a=>({...a,label:m.id+' · '+a.label}))),'仅列出当前选择与有效初态匹配的结果；训练资格见物理报告。'],['节点计算产物',runs.map(r=>({label:r.method,url:r.url})),'包含逐步输入版本、关节解与导出索引。']];
    const logs=el('details','pipeline-output-raw'),summary=el('summary',null,'原始文件与数据日志');logs.appendChild(summary);const rawGrid=el('div','pipeline-output-grid');
    for(const [title,files,note] of entries){const card=el('article','pipeline-output-card');card.appendChild(el('h3',null,title));const ul=el('ul');for(const file of files){const li=el('li');fileLinks(li,[file]);ul.appendChild(li);}card.appendChild(ul);if(!files.length)card.appendChild(el('p',null,'当前选择无匹配文件'));card.appendChild(el('p',null,note));rawGrid.appendChild(card);}logs.appendChild(rawGrid);
    const delivery=el('article','pipeline-output-card');delivery.appendChild(el('h3',null,'已选片段下载'));window.BatchClipSelection?.mountSelectedDownload?.(delivery,'ego');window.BatchClipSelection?.mountSelectedDownload?.(delivery,'episode',()=>({...prefs}));grid.appendChild(delivery);
    const spec=el('article','pipeline-output-card');spec.appendChild(el('h3',null,'流程配置'));const save=el('button',null,'下载流程 JSON');save.onclick=download;spec.appendChild(save);grid.appendChild(spec);extra.appendChild(grid);
    const pre=el('pre','pipeline-recipe',JSON.stringify(recipe(),null,2));logs.appendChild(pre);extra.appendChild(logs);
  }
  function refreshOutputPreview(){
    const container=$('pipelineOutputPreview');if(!container)return;container.replaceChildren();
    const view=api.getOutputPreviewData?.(prefs)||{clip:currentClip,frames:[],source:{bundle:snapshot?.sourceBundle}};
    view.sourceRaw=view.source;view.sourceSummary={'片段':currentClip,'录制':view.source.session||'未绑定','源手':'左手','分析帧':view.source.frameCount||0,'物体追踪':sourceLabel(prefs.tracking),'所选手型':sourceLabel(prefs.skeleton),'时间范围':view.frames.length?view.frames[0].time_s.toFixed(3)+'–'+view.frames.at(-1).time_s.toFixed(3)+' s':'暂无','物理同步标定':view.source.physicalSyncVerified?'已通过':'尚未核验'};
    const keys=['tracking','skeleton','robot','retarget','improve','correctionProfile','proposal','referencePolicy','prefixPolicy','engine','isaacVersion','object','sceneSet','environment'];
    view.packages=(window.EGO_DOWNLOAD_PACKAGES?.packages||[]).filter(p=>p.clip===currentClip&&(!p.segmentRevision||p.segmentRevision===window.EgoSegmentReference?.(currentClip)?.segmentRevision)&&(p.kind==='ego'||keys.every(k=>p.selection?.[k]===prefs[k])&&sceneSelectionMatches(p.selection)&&p.sourceManifestSha256===data.clips?.[currentClip]?.sourceManifestSha256)).map(p=>({label:p.kind==='ego'?'对齐 Ego 数据包':'所选最终产物包',manifest:p.preview||{},downloadUrl:p.downloadUrl,filename:p.filename}));
    const physical=currentPhysicalMethods().filter(m=>m.id===(prefs.augmentationEnabled?prefs.improve:'R0'));
    view.videos=[...(view.videos||[]),...physical.filter(m=>m.clean).map(m=>({label:'机器人动作与模拟触觉 · '+m.id,url:m.clean}))];
    view.finalStatus=physical.length?'当前物理结果：'+physicalTaskOutcome(physical[0])+'；训练资格：'+(physical[0].qualified?'通过':'未通过'):'当前选择尚无匹配的机器人动作／物理产物。';
    view.onFrameChange=(_,frame)=>{if(Number.isInteger(frame?.index))api.setFrame(frame.index);};
    if(window.EgoOutputPreview)window.EgoOutputPreview.mount(container,view);
    else container.appendChild(el('p',null,'数据预览模块尚未加载，请刷新页面。'));
  }
  function download(){const payload=recipe(),blob=new Blob([JSON.stringify(payload,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=el('a');a.href=url;a.download=(currentClip||'ego')+'-workflow.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
  function addDownloadAction(parent,kind,label){
    const row=el('div','pipeline-download-action'),button=el('button',null,label),status=el('span'),link=el('a');
    link.hidden=true;row.append(button,status,link);parent.appendChild(row);
    const keys=['tracking','skeleton','robot','retarget','improve','correctionProfile','proposal','referencePolicy','prefixPolicy','engine','isaacVersion','object','sceneSet','environment'];
    const cached=(window.EGO_DOWNLOAD_PACKAGES?.packages||[]).filter(p=>p.clip===currentClip&&p.kind===kind&&(kind==='ego'||keys.every(k=>p.selection?.[k]===prefs[k])&&sceneSelectionMatches(p.selection)&&p.sourceManifestSha256===data.clips?.[currentClip]?.sourceManifestSha256)).at(-1);
    if(cached){
      link.href=cached.downloadUrl;link.download=cached.filename;link.textContent='下载 '+currentClip+' ZIP';link.hidden=false;
      if(stage==='input'&&kind==='ego'){button.textContent='重新打包';row.prepend(link);}
      else status.textContent='已有导出包，可直接下载。';
    }
    button.onclick=async()=>{const clip=currentClip,selection={...prefs};button.disabled=true;status.textContent='正在核对并打包 '+clip+'…';link.hidden=true;
      try{const segment=window.EgoSegmentReference?.(clip);const result=await request('/api/downloads',{clip,kind,selection,...(segment?{segment}:{})});if(!result.downloadUrl)throw Error('未返回下载文件');link.href=result.downloadUrl;link.download=result.filename||clip+'-'+kind+'.zip';link.textContent='下载 '+clip+' ZIP';link.hidden=false;status.textContent=stage==='input'?'Ego 数据已打包。':'文件已准备；下方预览显示内容、完整性和资格。';
        const catalog=window.EGO_DOWNLOAD_PACKAGES||{packages:[]},m=result.manifest||{};
        const entry={clip,kind,selection,downloadUrl:result.downloadUrl,filename:result.filename,preview:result.preview||m,sourceManifestSha256:m.sourceManifestSha256||m.source?.manifest_sha256};
        catalog.packages=catalog.packages.filter(p=>!(p.clip===clip&&p.kind===kind&&JSON.stringify(p.selection)===JSON.stringify(selection))).concat(entry);window.EGO_DOWNLOAD_PACKAGES=catalog;
        if(stage==='output'&&clip===currentClip)refreshOutputPreview();link.click();}
      catch(error){status.textContent=error.message;}finally{button.disabled=false;}
    };
  }
  window.addEventListener('review-v7-ready',event=>{if(event.detail?.clip===currentClip&&stage==='tracking')void sync(true);});
  window.addEventListener('review-target-ready',event=>{if(event.detail?.clip===currentClip)void sync(true);});
  // 04 default on registered seg- segments comes from the registry (workflow-methods.json segmentDefaults); the
  // selection made on canonical clips is kept and restored when the page returns to one.
  let canonicalSourceMethod=null,canonicalSkeleton=null;
  function applySegmentSourceDefault(){
    const defaults=window.EgoWorkflowMethods?.catalog?.segmentDefaults||{},seg=/^seg-[0-9a-f]{32}$/.test(currentClip||'');
    let changed=false;
    const wanted=defaults.source_physics?.sourceMethod;
    if(wanted&&validSourceMethod(wanted)){
      if(seg){if(prefs.sourceMethod!==wanted){canonicalSourceMethod=prefs.sourceMethod;prefs.sourceMethod=wanted;changed=true;}}
      else if(canonicalSourceMethod&&prefs.sourceMethod===wanted){prefs.sourceMethod=canonicalSourceMethod;canonicalSourceMethod=null;changed=true;}
    }
    // 03 default on seg- segments (segmentDefaults.skeleton): applied once per visit, a choice made on the segment stays.
    const hand=defaults.skeleton?.skeleton;
    if(hand&&window.EgoWorkflowMethods?.entry?.('skeleton',hand)){
      if(seg){if(canonicalSkeleton===null&&prefs.skeleton!==hand){canonicalSkeleton=prefs.skeleton;prefs.skeleton=hand;changed=true;}}
      else if(canonicalSkeleton!==null){if(prefs.skeleton===hand)prefs.skeleton=canonicalSkeleton;canonicalSkeleton=null;changed=true;}
    }
    return changed;
  }
  window.addEventListener?.('ego-methods-ready',()=>{if(applySegmentSourceDefault()){lastSignature='';void sync(true);}});
  async function sync(force=false){
    const basic=api.getState(),target=api.getTarget?.().preview?.targetRevision;
    const sig=JSON.stringify([basic.clip,basic.frames,basic.trackId,basic.handSource,basic.computeStatus,basic.activeMethod,basic.methods,basic.dirtyMethods,target,!$('loading').hidden]);
    if(!force&&sig===lastSignature)return;lastSignature=sig;snapshot=api.getPipelineSnapshot();
    if(snapshot.clip&&currentClip!==snapshot.clip){
      if(dependencyBatch&&!dependencyBatch.clips?.includes(snapshot.clip)&&!['queued','running'].includes(dependencyBatch.status))dependencyBatch=null;
      if(archivedReplayClip && (archivedReplayClip!==snapshot.clip || snapshot.clip!=='normal-5')){
        archivedReplayClip=null;
        lastArchiveLookup=null;
        const url=new URL(location.href);
        url.searchParams.delete('abcReplay');url.searchParams.delete('abcBatch');
        history.replaceState(null,'',url);
      }
      currentClip=snapshot.clip;
      inputMessage='';
      if(!workflowSelectionLoaded){
        const stored={...(saved.workflowSelection||saved.clips?.[currentClip]||{})},linked=new URLSearchParams(location.search);prefs={...defaults};
        for(const [key,allowed]of Object.entries({executionLocation:['local','remote'],skeleton:['human_sdk','human_emf',source8Skeleton,...hand03Skeletons]}))if(allowed.includes(linked.get(key)))stored[key]=linked.get(key);
        for(const key of Object.keys(defaults))if(typeof stored[key]===typeof defaults[key])prefs[key]=stored[key];
        if([...tracking30Ids,importedMethods.tracking].includes(linked.get('tracking')))prefs.tracking=linked.get('tracking');
        if(['human_sdk','human_emf',source8Skeleton,...hand03Skeletons,importedMethods.skeleton].includes(linked.get('skeleton')))prefs.skeleton=linked.get('skeleton');
        const linkedMethod=linked.get('sourceMethod');
        if(placementVersions.some(([id])=>id===linked.get('placementVersion')))placementVersion=linked.get('placementVersion');
        if(validSourceMethod(linkedMethod))prefs.sourceMethod=linkedMethod;
        else if(Object.hasOwn(oldABCStages,linkedMethod)){
          prefs.sourceMethod=abcMethod;abcActiveStage=oldABCStages[linkedMethod];
          linked.set('sourceMethod',abcMethod);
          try{history.replaceState(null,'',location.pathname+'?'+linked.toString());}catch{}
        }
        prefs=normalizeMethodSelection(prefs,stored);
        if(prefs.isaacVersion==='5.1.0')prefs.isaacVersion='6.1.0';   // a stored 5.1 choice: 5.1 retired 2026-11-30
        prefs.executionLocation=['local','remote'].includes(prefs.executionLocation)?prefs.executionLocation:'local';$('pipelineExecutionLocation').value=prefs.executionLocation;
        if(saved.sceneDefaultsVersion!==1){prefs.sceneSet='deployment';prefs.object='recorded';saved.sceneDefaultsVersion=1;}
        if(prefs.environment==='size')prefs.environment='normal';
        prefs.improveScope=['selected','all'].includes(prefs.improveScope)?prefs.improveScope:'selected';
        workflowSelectionLoaded=true;
      }
      message='';physicsKey='';completionDetailsOpen=null;
      applySegmentSourceDefault();
    }
    if(!snapshot.loading){
      if(snapshot.handSource!==prefs.skeleton&&['human_sdk','human_emf'].includes(prefs.skeleton))api.selectHandSource(prefs.skeleton);
      if(snapshot.tracks.some(t=>t.id===prefs.tracking)&&snapshot.trackId!==prefs.tracking)api.selectRetargetTrack(prefs.tracking);
      snapshot=api.getPipelineSnapshot();
    }
    const indexedBatch=data.latestPipelineBatches?.[currentClip],batchSelection=indexedBatch?.pipeline?.selection;
    const wantedPhysics=stage==='source_physics'?'pipeline_source_physics':isIsaac(prefs)?'pipeline_isaac_r0':'pipeline_physics_'+(stage==='improve'?prefs.improve:prefs.physics).toLowerCase();
    const newerIndexedBatch=!dependencyBatch||(
      indexedBatch?.id!==dependencyBatch.id&&(indexedBatch?.createdAt??0)>(dependencyBatch.createdAt??0));
    if(!submitting&&indexedBatch&&newerIndexedBatch&&indexedBatch.sourceBundle===snapshot.sourceBundle&&
       !['queued','running'].includes(dependencyBatch?.status)&&
       (stage==='source_physics'?['tracking','skeleton','engine','isaacVersion','sourceMethod','executionLocation']:
         ['tracking','skeleton','robot','retarget','engine','isaacVersion','sourceMethod','executionLocation']).every(k=>batchSelection?.[k]===pipelineSelection()[k])&&
       (stage==='source_physics'||sceneSelectionMatches(batchSelection))&&
       indexedBatch.methodIds.includes(wantedPhysics)){
      dependencyBatch=indexedBatch;
      if(!message)message=indexedBatch.status==='complete'?'当前选择的计算已结束；实际任务及保真结果见各节点。':'当前选择的批量已结束，含未完成项；原因见计算明细。';
    }
    const previews=currentRetargets();
    if(prefs.retargetPreview!=='current'&&!previews.some(r=>r.id===prefs.retargetPreview)){
      const latest=previews.filter(r=>r.method===retargetId()&&r.sourceTracking===prefs.tracking&&r.sourceHand===prefs.skeleton).at(-1);
      prefs.retargetPreview=latest?latest.id:'current';persist();
    }
    layoutInput(stage);refreshInputEvents();refreshSourceComparison();bindNodePreview();
    if(!snapshot.loading&&['input','tracking','skeleton','retarget'].includes(stage)){
      api.showPipelineFrames();const mid=chosenMethod();if(mid)api.selectPipelineMethod(mid);
      api.setGroup(stage==='tracking'?'tracking':stage==='skeleton'?'hand':stage==='retarget'?'retarget':'all');
    }
    renderNodes();renderInspector();void inspectCurrentPlan();if(stage==='source_physics')renderSourcePhysics();else if(stage==='retarget')renderRetarget();else if(['physics','improve'].includes(stage))renderPhysics();
    else if(stage==='objects'&&snapshot.externalObjectModel)renderObjects();
    else if(stage==='output')renderOutput();
  }
  async function inspectCurrentPlan(){
    const segment=window.EgoSegmentReference?.(currentClip);
    if(stage==='input'||stage==='object_model'||source8Selected()||!segment||!window.REVIEW_COMPUTE_API?.baseUrl||snapshot?.loading||snapshot?.externalTrackingReport)return;
    const key=planKey(stage,prefs);
    if(inspectedPlan?.key===key)return;
    inspectedPlan={key};
    const pipeline={stage,methodScope:stage==='improve'&&prefs.improveScope==='all'?'all':'selected',selection:{...pipelineSelection()}};
    let reason=null;
    try{
      const plan=await request('/api/pipeline/plan',{segment,pipeline});
      if(plan.capability==='missing_input')reason=plan.reason;
    }catch(error){reason=error.message;}
    if(inspectedPlan?.key!==key||planKey(stage,prefs)!==key)return;
    inspectedPlan={key,reason};renderNodeActions();renderInspector();
  }
  // 1.5 物体模型 inspector (object-model-node.js): no method choice and no run button; the card writes via 8796.
  function renderObjectModelNode(){
    for(const id of ['pipelinePlan','pipelineRunScope','pipelineCompatibility','pipelineInputs','pipelineQuality','pipelinePackagePlan','pipelineDependencies'])$(id).hidden=true;
    const form=$('pipelineStageForm');form.replaceChildren();
    const ref=window.EgoSegmentReference?.(currentClip);
    if(!window.EgoObjectModelNode){form.appendChild(el('p','pipeline-settings-note','1.5 物体模型界面未加载，请刷新页面。'));return;}
    window.EgoObjectModelNode.renderCard(form,{clip:ref?.clip||currentClip,recordingId:ref?.recordingId,
      range:[snapshot?.clipStart,snapshot?.clipEnd],request,rerender:renderInspector});
  }
  async function request(path,body){
    const config=window.REVIEW_COMPUTE_API;if(!config?.baseUrl||!config?.token)throw Error('本地计算服务未连接');
    const options={headers:{Authorization:'Bearer '+config.token},cache:'no-store'};
    if(body){options.method='POST';options.headers['Content-Type']='application/json';options.body=JSON.stringify(body);}
    let response;
    // A refused / reset connection while 8796 is busy (a long /api/queue, a batch starting) is retried twice before
    // it is reported (2026-12-01: 'Failed to fetch' while 8796 was alive and answering in ~5 s).
    for(let attempt=0;;attempt++){
      try{response=await fetch(config.baseUrl+path,options);break;}
      catch(error){
        if(attempt<3&&!body){await new Promise(r=>setTimeout(r,1000*2**attempt));continue;}   // retry reads only: a POST (import, delete) may have reached the service
        throw Error(`本机计算服务（${new URL(config.baseUrl).host}）暂时没有响应，可能正忙或正在重启。${error.message||"浏览器未返回请求详情"}。稍后会自动重试；持续出现请告诉我们。`);
      }
    }
    const value=await response.json();
    if(!response.ok)throw Error(value.error||value.message||'节点请求失败');return value;
  }
  const dependencyLabels={partial:'提前停止',queued:'等待',running:'计算中',complete:'完成',needs_input:'缺少输入',failed:'失败',cancelled:'停止',complete_with_errors:'结束（含未完成项）',interrupted:'已中断'};
  const dependencyPhases={source_binding:'核对输入与缓存',preparing_reference:'准备腕指轨迹与接触路径',initializing_native_runtime:'启动 Isaac',allocation_blocked:'本地原生计算额度不足',rolling_search:'滚动 CEM 搜索',rolling_replay:'Isaac 连续复跑',placement_native_repair:'04 原生候选对照',placement_native_replay:'04 从初态连续复跑',native_scene_bound:'场景已就绪',native_physics:'物理执行',reference_physics:'原始手姿原生复跑',native_complete:'物理执行结束',exporting_output:'导出视频与报告'};
  const dependencyFailures=new Set(['failed','needs_input','cancelled','interrupted','partial']);
  const dependencyMethodLabels={pipeline_recording_inputs:'片段输入核对',pipeline_object_config:'对象配置',pipeline_scene_config:'环境与初态配置',pipeline_bound_export:'所选产物导出',pipeline_source_physics:'04 · 原动作物理还原',pipeline_isaac_retarget:'FR3＋Sharpa功能重求解 · 命名29维',pipeline_isaac_r0:'Isaac原生R0＋接触记录',pipeline_isaac_export:'Isaac命名动作与物理产物导出',pipeline_retarget_v6:'所选来源重定向',pipeline_preview:'重定向模型画面',pipeline_complete_motion:'08缺帧参考与连续重定向',pipeline_physics_c1:'历史C1兼容入口',pipeline_physics_r0:'R0原目标直接回放',pipeline_physics_contact:'统一有界接触修正',pipeline_physics_r3:'历史R3兼容入口',pipeline_physics_r4:'历史扩大范围兼容入口',pipeline_physics_r3f:'历史R3F兼容入口',pipeline_physics_cem:'有界物理搜索',pipeline_physics_world_model:'搜索内部代理提案＋物理复核',pipeline_export:'产物索引导出'};
  function dependencyProgress(current,total){
    if(!Number.isFinite(current)||!Number.isFinite(total)||total<=0)return null;
    return Math.max(0,Math.min(100,100*current/total));
  }
  function dependencyPercent(value){
    return value===null?'':(Math.floor(value*10)/10).toLocaleString('zh-CN')+'%';
  }
  function dependencyPhase(row){
    return dependencyPhases[row.progressPhase]||(row.progressPhase||'');
  }
  function sourceProgressRow(row){
    if(row.methodId==='pipeline_source_physics'&&['B','C'].includes(row.abcStage)&&abcAllocationBlocked(row))
      return {...row,progressPhase:'allocation_blocked'};
    const last=row.abcSteps?.at(-1);
    if(row.status==='needs_input' && last?.status==='complete' && last.handoffReady===false && ['A','B'].includes(last.abcStage))
      return {...row,statusLabel:last.abcStage+' 已计算 · 未通过交接'};
    if(row.status==='needs_input'&&row.actualExecuted===true&&row.executionStatus==='partial')return {...row,status:'partial'};
    if(row.methodId!=='pipeline_source_physics'||row.progressPhase==='allocation_blocked'||
      !/finite implementation allocation exhausted; no execution dispatched/i.test(row.message||''))return row;
    return {...row,progressPhase:'allocation_blocked',status:'needs_input',actualExecuted:false,
      physicsSteps:0,message:'原生计算额度已用完，Isaac 未启动。'};
  }
  function sourcePhysicsProgress(batch){
    if(batch.pipeline?.stage!=='source_physics')return null;
    const rows=(batch.entries||[]).filter(row=>row.methodId==='pipeline_source_physics').map(sourceProgressRow);
    if(rows.length&&batch.pipeline.selection?.sourceMethod===abcMethod){
      let done=0,total=0;
      for(const row of rows){
        const weights=row.abcStageWeights||{A:480,B:170,C:1000};
        const weight=Object.values(weights).reduce((s,v)=>s+v,0);
        total+=weight;done+=weight*(Number.isFinite(row.progress)?row.progress:0);
      }
      return {kind:'abc_estimate',percent:total?done/total:0};
    }
    const measures=rows.map(row=>{
      const steps=row.physicsSteps,total=row.physicsTotal;
      if(dependencyProgress(steps,total)!==null)return {steps:Math.max(0,Math.min(steps,total)),total};
      if(steps===0||row.actualExecuted===false||row.progressPhase==='allocation_blocked')return {percent:0};
      if(row.status==='complete')return {percent:100};
      return {};
    });
    if(measures.length&&measures.every(row=>row.total>0)){
      const steps=measures.reduce((sum,row)=>sum+row.steps,0),total=measures.reduce((sum,row)=>sum+row.total,0);
      return {percent:dependencyProgress(steps,total),steps,total};
    }
    const rolling=rows.some(row=>row.algorithm===rollingAlgorithm||['rolling_search','rolling_replay'].includes(row.progressPhase));
    if(rolling){
      const coverage=rows.map(row=>[row.committedSourceS,row.sourceDurationS]);
      if(coverage.length&&coverage.every(([committed,duration])=>dependencyProgress(committed,duration)!==null)){
        const committed=coverage.reduce((sum,[value,duration])=>sum+Math.max(0,Math.min(value,duration)),0);
        const duration=coverage.reduce((sum,[,value])=>sum+value,0);
        return {percent:dependencyProgress(committed,duration),kind:'committed_source'};
      }
    }
    if(measures.length&&measures.every(row=>row.percent===0))return {percent:0};
    if(measures.length&&rows.every(row=>row.status==='complete'))return {percent:100};
    return {percent:null};
  }
  function dependencyItemLabel(row){
    if(row.methodId==='pipeline_source_physics'){
      return (sourceMethodLabel(row.sourceMethod)||placementLabel)+(row.sourceScene==='fixed_plane'?' · 固定平面':'');
    }
    return row.packageLabel||window.ReviewModel?.definitions?.[row.methodId]?.label||dependencyMethodLabels[row.methodId]||row.methodId;
  }
  function dependencyDetails(row){
    const fields=[dependencyPhase(row)];
    if(Number.isFinite(row.phaseElapsedSeconds)&&row.status==='running')
      fields.push('本阶段已用 '+Math.floor(row.phaseElapsedSeconds)+' 秒');
    if(row.algorithm)fields.push('算法 '+row.algorithm);
    if(dependencyProgress(row.committedSourceS,row.sourceDurationS)!==null)
      fields.push('已提交源时长 '+row.committedSourceS.toFixed(2)+' / '+row.sourceDurationS.toFixed(2)+' 秒');
    if(dependencyProgress(row.physicsSteps,row.physicsTotal)!==null)fields.push('物理步 '+row.physicsSteps+' / '+row.physicsTotal);
    if(dependencyProgress(row.frameCurrent,row.frameTotal)!==null)fields.push('输出帧 '+row.frameCurrent+' / '+row.frameTotal);
    else if(Number.isFinite(row.frameCurrent))fields.push('输出帧 '+row.frameCurrent);
    if(Number.isFinite(row.elapsedSeconds))fields.push('耗时 '+Math.round(row.elapsedSeconds)+' 秒');
    if(Number.isFinite(row.physicsEtaSeconds)&&row.physicsEtaSeconds>0&&row.status==='running'&&row.progressPhase==='native_physics')
      fields.push('按当前步速估算，物理剩余约 '+Math.ceil(row.physicsEtaSeconds)+' 秒');
    if(row.message)fields.push(row.message);
    return fields.filter(Boolean).join(' · ');
  }
  function renderDependencies(){
    const panel=$('pipelineDependencies');panel.hidden=stage==='input'||!dependencyBatch;panel.replaceChildren();if(panel.hidden)return;
    const b=dependencyBatch,rows=(b.entries||[]).map(sourceProgressRow),busy=['queued','running'].includes(b.status);
    const failures=rows.filter(row=>dependencyFailures.has(row.status));
    const successful=b.successfulEntries??rows.filter(row=>row.status==='complete').length;
    const processed=b.processedEntries??b.completedEntries??successful+failures.length;
    const cached=b.cachedEntries??rows.filter(row=>row.status==='complete'&&row.cached).length;
    const total=b.totalEntries??rows.length,physical=sourcePhysicsProgress(b);
    const completion=physical?physical.percent:dependencyProgress(successful,total)??0;
    if(dependencyDetailsBatch!==b.id){dependencyDetailsBatch=b.id;dependencyDetailsOpen=null;}
    const heading=el('div','pipeline-result-heading');
    const caption=el('div'),batchStage=stages.find(item=>item.id===b.pipeline?.stage);
    caption.appendChild(el('span','pipeline-section-kicker','最近一次计算'+(batchStage?' · '+batchStage.title:'')));
    caption.appendChild(el('strong',null,(b.clips?.join('、')||'')+' · '+(dependencyLabels[b.status]||b.status)));
    const abcGeometry=physical?.kind==='abc_estimate';
    const progressLabel=abcGeometry?'ABC 预计工作进度':physical?(physical.kind==='committed_source'?'04 已提交源时段':'04 实际物理进度'):'队列完成率';
    const count=el('span','pipeline-result-count',abcGeometry?(busy?progressLabel:(failures.length?'ABC · 已停止':'ABC · 已结束')):physical
      ?progressLabel+(completion===null?(busy?' · 等待步数回报':' · 无已记录步数'):' · '+dependencyPercent(completion))
      :'已完成 '+successful+' / '+total+' 项 · '+dependencyPercent(completion));
    heading.append(caption,count);panel.appendChild(heading);
    if(busy||completion!==null){
      const progress=el('progress');progress.max=100;
      if(completion!==null)progress.value=completion;
      progress.setAttribute('aria-label',progressLabel);panel.appendChild(progress);
    }
    panel.appendChild(el('small','pipeline-result-count',(physical?'已完成 '+successful+' / '+total+' 项 · ':'')+'已处理 '+processed+' / '+total+' 项 · 复用缓存 '+cached+' 项'));
    for(const row of rows.filter(entry=>entry.methodId==='pipeline_source_physics'&&entry.status==='running')){
      const phase=el('div','pipeline-active-progress');
      const steps=dependencyProgress(row.physicsSteps,row.physicsTotal);
      const stepLabel=physical&&rows.filter(entry=>entry.methodId==='pipeline_source_physics').length===1?'':' · 物理推进 '+dependencyPercent(steps);
      phase.appendChild(el('strong',null,dependencyItemLabel(row)+(steps===null?'':stepLabel)));
      if(steps!==null&&stepLabel){
        const bar=el('progress');bar.max=100;bar.value=steps;bar.setAttribute('aria-label','04 物理步进度');phase.appendChild(bar);
      }
      phase.appendChild(el('small',null,dependencyDetails(row)||'等待阶段回报'));
      panel.appendChild(phase);
    }
    if(b.taskSummary){const t=b.taskSummary;panel.appendChild(el('p',null,'04 拿放通过 '+t.sourceTaskPassed+'/'+t.total+'（实际执行 '+t.sourceExecuted+'） · 05 拿放通过 '+t.targetTaskPassed+'/'+t.total+'（实际执行 '+t.targetExecuted+'）'));}
    if(failures.length){
      const first=failures[0],phase=dependencyPhase(first);
      panel.appendChild(el('p','pipeline-result-warning',failures.length+' 项未完成 · '+(phase?phase+' · ':'')+(first.message||dependencyLabels[first.status]||first.status)));
    }
    const details=el('details','pipeline-result-details');details.open=dependencyDetailsOpen===null?failures.length>0:dependencyDetailsOpen;
    if(rows.some(row=>row.downloadUrl))details.open=true;
    details.ontoggle=()=>{dependencyDetailsOpen=details.open;};
    details.appendChild(el('summary',null,'计算明细 · '+rows.length+' 项'));
    const list=el('ol');
    for(const row of rows){
      const li=el('li');
      const label=(b.clips?.length>1?row.clip+' / ':'')+dependencyItemLabel(row);
      const statusText=row.progressPhase==='allocation_blocked'?'未启动':row.statusLabel||dependencyLabels[row.status]||row.status;
      li.appendChild(el('span',null,label+' · '+statusText+(row.cached?' · 复用缓存':'')));
      const detailsText=dependencyDetails(row);
      if(detailsText)li.appendChild(el('small',null,detailsText));
      if(row.downloadUrl){const link=el('a',null,'下载产物');link.href=row.downloadUrl;link.download='';li.appendChild(link);}
      list.appendChild(li);
    }
    details.appendChild(list);panel.appendChild(details);
    if(busy){const cancel=el('button',null,'停止队列');cancel.onclick=async()=>{try{dependencyBatch=await request('/api/batches/'+b.id+'/cancel',{});renderDependencies();}catch(e){message=e.message;renderInspector();}};panel.appendChild(cancel);}
  }
  async function reloadIndex(){
    await new Promise((resolve,reject)=>{const script=el('script');script.src=new URL('viewer/pipeline-data.js?refresh='+Date.now(),document.baseURI).href;script.onload=()=>{Object.assign(data,window.EGO_PIPELINE_DATA);window.REVIEW_SAVED_RESULTS=window.REVIEW_SAVED_RESULTS||{};for(const [clip,entry]of Object.entries(data.clips||{}))if(entry.sourceBundle)window.REVIEW_SAVED_RESULTS[clip]={clip,status:'complete',resultBundleUrl:entry.sourceBundle,targetRevision:entry.targetRevision||'default'};script.remove?.();resolve();};script.onerror=()=>reject(Error('产物索引刷新失败'));document.body.appendChild(script);});
  }
  async function refreshSourceBatch(){
    abcRows.clear();abcPanelKey='';
    await new Promise((resolve,reject)=>{
      const script=el('script');script.src=new URL('../source-physics-20261031/index.js?refresh='+Date.now(),document.baseURI).href;
      script.onload=()=>{script.remove();resolve();};script.onerror=()=>{script.remove();reject(Error('04来源索引刷新失败'));};
      document.body.appendChild(script);
    });
    if(stage==='source_physics')extra.querySelector('iframe')?.remove();
    await refreshSourceComparison(true);
    if(stage==='source_physics')renderSourcePhysics();
  }
  async function pollBatch(){
    if(!dependencyBatch?.id)return;const id=dependencyBatch.id;
    try{
      const value=await request('/api/batches/'+id);if(dependencyBatch?.id!==id)return;dependencyBatch=value;if(archiveSelected())rememberArchiveBatch(value);renderInspector();
      if(stage==='source_physics'&&prefs.sourceMethod===abcMethod){renderSourcePhysics();bindNodePreview();}
      if(['queued','running'].includes(value.status)){pollTimer=setTimeout(pollBatch,1000);return;}
      try{localStorage.setItem(batchKey,'');}catch{}
      await reloadIndex();await api.selectClip(api.getState().clip);await sync(true);
      if(value.pipeline?.stage==='source_physics'||value.pipeline?.chainedTargetTask)await refreshSourceBatch();
      const latest=(data.retargets?.[currentClip]||[]).filter(r=>r.method===retargetId()&&r.sourceBundle===snapshot?.sourceBundle&&r.sourceTracking===prefs.tracking&&r.sourceHand===prefs.skeleton).at(-1);
      if(latest){prefs.retargetPreview=latest.id;persist();}physicsKey='';activate(stage);
      message=value.status==='complete'?'所选节点与依赖已完成；已刷新同源缓存。':'队列已结束；未完成的依赖及原因见下方。';renderInspector();
    }catch(e){message=e.message+'；可点击刷新缓存重新读取队列。';renderInspector();}
  }
  // One 02 / 03 method of a registered segment from the review page: select it on its node and run that node's
  // batch (/api/batches), the same path as the node's own run button.
  // 「设为当前」 in the method panel (#methodToggles, review.js): the same selection as the inspector status line, choose().
  api.pipelineSelection=()=>({tracking:prefs.tracking,skeleton:prefs.skeleton});
  api.choosePipelineMethod=(key,id)=>{if(['tracking','skeleton'].includes(key))choose(key,id);};
  api.runSegmentMethod=id=>{
    if(!registeredClip())return false;
    const node=['tracking','skeleton'].find(n=>window.EgoWorkflowMethods?.entry(n,id));
    if(!node||window.EgoWorkflowMethods.entry(node,id).legacy)return false;
    choose(node,id);activate(node);void runPipeline();return true;
  };
  api.runImportedMethod=id=>{
    const target=Object.keys(importedMethods).find(key=>importedMethods[key]===id);
    if(imported()&&target){choose(target,id);activate(target);return runPipeline();}
  };
  async function runPipeline(allMethods=false,continueJobID=null,reply=null){
    const registered=window.EgoSegmentReference?.(currentClip)?.clip.startsWith('seg-');
    if(!registered&&!imported()&&!reply&&stage==='tracking'&&isV7(prefs.tracking)){await runSource30(prefs.tracking);return;}
    if(!registered&&!imported()&&!reply&&source8Selected()){await runSource8();return;}
    if(!registered&&!imported()&&!reply&&((stage==='tracking'&&prefs.tracking==='object_contact_v6_fused')||(stage==='skeleton'&&prefs.skeleton==='human_emf'))){await runSource30();return;}
    if(stage==='input'&&!reply){
      if(!currentClip||snapshot?.loading||readingInput)return;
      const clip=currentClip;
      readingInput=true;inputMessage='';renderInspector();
      try{
        await api.selectClip(clip);await sync(true);
        if(currentClip!==clip||stage!=='input')return;
        if(!snapshot?.frames)throw Error('当前片段没有可读取的录制帧');
        refreshInputEvents(true);
        inputMessage='已重新读取当前片段。';
      }catch(error){if(stage==='input'&&currentClip===clip)inputMessage=error.message;}
      finally{readingInput=false;renderInspector();}
      return;
    }
    if(reply){
      const row=currentComparisonRows()[0],continuation=row?.rollingContinuation;
      if(stage!=='source_physics'||typeof continueJobID!=='string'||continueJobID!==row?.jobID||
         continueJobID!==continuation?.jobID||continuation.available!==true){
        reply(false,'当前执行没有可继续的滚动修复。');return;
      }
    }
    if(stage==='retarget'&&prefs.robot==='fr3_sharpa_right'&&prefs.engine==='isaac'&&prefs.isaacVersion==='6.1.0'&&!localPlacementTarget(stage,prefs)){
      const source=selectedSourceSnapshot(),job=(source?.physicsResults||[]).filter(row=>row.method===prefs.sourceMethod&&row.status==='complete'&&row.actualExecuted===true&&row.completedFullSource).at(-1);
      if(!job){message='当前04方法尚无完整实际执行；请先完成04，05不会改用02／03旧候选。';renderInspector();return;}
    }
    if(allMethods&&stage!=='improve')return;
    const offer=executionOffer(allMethods),reason=offer.block;
    if(reason||submitting||['queued','running'].includes(dependencyBatch?.status)){
      if(reason)message=reason;
      reply?.(false,reason||'当前已有计算正在执行。');renderInspector();return;
    }
    for(const [key,value] of Object.entries(offer.changes))choose(key,value);
    submitting=true;message='正在检查上游缓存并建立依赖队列。';renderInspector();
    const pipeline={stage,methodScope:allMethods?'all':'selected',selection:{...pipelineSelection(),scene:pipelineSelection().sceneSet==='native_local'?prefs.scene:undefined}};
    if(['source_physics','retarget','improve'].includes(stage)){
      const grid=sourceBindingFor04().trackingGridSha256;
      if(grid)pipeline.selection.trackingGridSha256=grid;
      if(prefs.sourceMethod===placementMethod)pipeline.selection.placementVersion=placementVersion;
    }
    if(stage==='source_physics'&&prefs.sourceMethod===abcMethod&&prefs.executionLocation==='local')pipeline.selection.abcNativeMinutes=30;
    if(stage==='source_physics'&&canReplayArchive()&&archivedReplayClip===currentClip)pipeline.selection.abcArchiveReplay='patch_b23';
    if(reply)pipeline.continueSource04JobID=continueJobID;
    try{const segment=window.EgoSegmentReference?.(currentClip);dependencyBatch=await request('/api/batches',{clips:[currentClip],...(segment?{segments:[segment]}:{}),objectProfileId:'per_clip',pipeline});reply?.(true);try{localStorage.setItem(batchKey,dependencyBatch.id);}catch{}message=allMethods?(isIsaac(prefs)?'正在计算Isaac已接通的R0；接触修正和CEM尚未接通，未提交这些任务。':'正在计算R0、有界接触修正和物理搜索；补全参考与相同数值任务只计算一次。'):'按依赖顺序执行；匹配缓存直接复用。';if(pollTimer)clearTimeout(pollTimer);await pollBatch();}
    catch(e){message=e.message;reply?.(false,e.message);}finally{submitting=false;renderInspector();}
  }
  $('pipelineRun').onclick=()=>runPipeline(stage==='improve'&&prefs.improveScope==='all');
  $('pipelineRunScope').onchange=()=>choose('improveScope',$('pipelineRunScope').value);
  $('pipelinePlan').onclick=async()=>{
    const panel=$('pipelinePackagePlan'),button=$('pipelinePlan');if(!panel.hidden){panel.hidden=true;renderInspector();return;}if(source8Selected()){
      panel.replaceChildren(el('p','','8 Hz 手型对照已随 V6 退役（2026-11-30），不再提交计算；已有结果仍可查看。'));
      panel.hidden=false;renderInspector();return;
    }const requestedStage=stage,requestedSelection=JSON.stringify(prefs);button.disabled=true;
    try{
      const segment=window.EgoSegmentReference?.(currentClip);const plan=await request('/api/pipeline/plan',{...(segment?{segment}:{}),pipeline:{stage,methodScope:stage==='improve'?prefs.improveScope:'selected',selection:{...pipelineSelection(),scene:pipelineSelection().sceneSet==='native_local'?prefs.scene:undefined}}});if(stage!==requestedStage||JSON.stringify(prefs)!==requestedSelection)return;panel.replaceChildren();panel.hidden=false;
      panel.appendChild(el('strong',null,'所选节点的计算包依赖（未启动计算）'));
      const list=el('ol');for(const row of plan.packagePlan||[]){const item=el('li',null,row.packageId);item.appendChild(el('small',null,'依赖：'+(row.dependsOn.join('、')||'来源输入')+'；使用方：'+row.consumers.map(sourceLabel).join('、')));list.appendChild(item);}panel.appendChild(list);
      if(plan.legacyBundledExecutor)panel.appendChild(el('p',null,'现有输入执行器仍合并产出：'+plan.legacyBundledExecutor.outputs.join('、')+'。实际打包产出已列明，不等同于选择这些方法。'));
      renderInspector();
    }catch(e){message=e.message;renderInspector();}finally{button.disabled=false;}
  };
  $('pipelineExecutionLocation').onchange=()=>choose('executionLocation',$('pipelineExecutionLocation').value);
  $('pipelineSave').onclick=download;$('pipelineLoad').onclick=()=>$('pipelineImport').click();
  $('pipelineImport').onchange=async e=>{const file=e.target.files?.[0];if(!file)return;try{if(file.size>1000000)throw new Error('流程文件超过1MB');const r=JSON.parse(await file.text());if(r.schema!=='ego-pipeline-workflow-v1'||!r.selection||typeof r.selection!=='object'||Array.isArray(r.selection))throw new Error('不是此工作台支持的录制流程');const clean={};for(const [k,v]of Object.entries(defaults))if(typeof r.selection[k]===typeof v&&String(r.selection[k]).length<121)clean[k]=r.selection[k];prefs=normalizeMethodSelection({...defaults,...clean},clean);prefs.improveScope=['selected','all'].includes(prefs.improveScope)?prefs.improveScope:'selected';workflowSelectionLoaded=true;persist();for(const n of r.stageOrderVersion===3&&Array.isArray(r.nodes)?r.nodes:[])if(stages.some(s=>s.id===n.id)&&Array.isArray(n.position)&&n.position.length===2&&n.position.every(v=>Number.isFinite(v)&&v>=0&&v<10000))positions[n.id]=n.position.slice();await sync(true);drawPositions();if(r.stage==='physics'){prefs.improve='R0';prefs.improveScope='selected';}activate(r.stage==='physics'?'improve':stages.some(s=>s.id===aliasStage(r.stage))?aliasStage(r.stage):'input');fit();message='流程配置已应用到当前录制。';renderInspector();}catch(error){message=error.message;renderInspector();}};
  $('pipelineRefresh').onclick=async()=>{if(['queued','running'].includes(dependencyBatch?.status)){if(pollTimer)clearTimeout(pollTimer);await pollBatch();return;}const actual=api.getState();if(actual.computeStatus==='running'||actual.computeStatus==='queued'){message='当前节点仍在计算，请等待完成。';renderInspector();return;}await reloadIndex();await api.selectClip(actual.clip);await sync(true);activate(stage);refreshSourceComparison(true);};
  buildNodes();transform();activate(stage);sync(true).then(()=>{activate(stage);document.documentElement?.classList.remove('workbench-booting');}).catch(()=>{const message=$('workbenchBootMessage'),retry=$('workbenchBootRetry');if(message)message.textContent='工作流未能完成初始化，请重新加载。';if(retry)retry.hidden=false;});setTimeout(fit,100);
  setInterval(()=>sync(),900);
  setInterval(refreshSource30Status,2500);
  window.EGO_PIPELINE_UI={observeABCBatch:(batch)=>{
    if(stage!=='source_physics'||prefs.sourceMethod!==abcMethod||batch?.pipeline?.selection?.sourceMethod!==abcMethod||
       !batch.clips?.includes(currentClip)||(dependencyBatch?.id!==batch.id&&dependencyBatch?.createdAt>batch.createdAt))return;
    dependencyBatch=batch;renderDependencies();renderSourcePhysics();
  },getSourcePhysicsProgress:sourcePhysicsProgress,formatSourceProgressRow:sourceProgressRow,getRecipe:recipe,getSourceMethodLabel:sourceMethodLabel,refreshSourceBatch,setStage:activate,openInput,choose,getSnapshot:()=>snapshot,getGraphState:()=>({rects:graphRects(),routes:routeDiagnostics}),fit,exportWorkflow:download,checkBatch:(node,all,override={})=>{const selection={...pipelineSelection(node,{...prefs,...override})};if(selection.sourceMethod===placementMethod)selection.placementVersion=placementVersion;if(node==='source_physics'&&selection.sourceMethod===abcMethod&&selection.executionLocation==='local')selection.abcNativeMinutes=30;delete selection.sourceScene;return {block:node==='source_physics'?sourceMethodBlock(selection):'',selection};}};
  async function restoreArchiveView(){
    const params=new URLSearchParams(location.search), clip=params.get('clip');
    if(!clip||params.get('abcReplay')!=='patch_b23')return;
    const id=params.get('abcBatch')||localStorage.getItem(batchKey+'.patch_b23.'+clip);
    if(!/^[a-f0-9]{16}$/.test(id||''))return;
    try{
      const batch=await request('/api/batches/'+id);
      if(archivedReplayClip!==clip||!batch.clips?.includes(clip)||batch.pipeline?.selection?.abcArchiveReplay!=='patch_b23'||
         ['queued','running'].includes(dependencyBatch?.status)||submitting)return;
      dependencyBatch=batch;
      if(currentClip===clip){rememberArchiveBatch(batch);renderInspector();bindNodePreview();renderSourcePhysics();}
    }catch(error){message='读取历史复算回执失败。'+error.message;renderInspector();}
  }
  try{const id=localStorage.getItem(batchKey);if(/^[a-f0-9]{16}$/.test(id||'')){dependencyBatch={id,status:'running'};setTimeout(pollBatch,100);}}catch{}
})();
