/* File-compatible synchronized review; optional authenticated local compute API. */
(function(){
  'use strict';
  const M=window.ReviewModel, $=id=>document.getElementById(id), esc=M.escape;
  const preparedSourceOnly=document.body?.hasAttribute?.('data-ego-workbench')===true;
  const state={clips:[],clip:null,bundle:null,source:null,resultBundleUrl:null,frames:[],frame:0,playing:false,group:'all',selected:new Set(),tab:'frames',baseFrames:[],retarget:null,trackId:'object_historical',handSource:'human_sdk',computeJob:null,computePoll:null,computeEpoch:0,trackSelectionExplicit:false,loadToken:0,paintToken:0,playClock:0,playSourceTime:0,targetPreview:null,targetPreviewToken:0,targetDraft:null,targetDragging:false,targetJobMethods:[],targetPaintToken:0,targetProfileSaved:'white_cup_2',targetProfileDraft:'white_cup_2',targetProfileEditEpoch:0,activeMethod:null,methodJobs:{},methodSnapshots:new Map(),dirtyMethods:new Set(),targetSaving:false};
  let methodVisibility=M.normalizeMethodVisibility(null);
  try{methodVisibility=M.normalizeMethodVisibility(window.localStorage.getItem(M.methodVisibilityStorageKey));}catch{/* File origins/privacy policies may deny storage; retain in-page preferences. */}
  // The manual workflow opens only explicitly selected windows. Existing
  // per-method choices survive; newly encountered methods stay unchecked.
  methodVisibility.showNewCore=false;
  let pendingFrameRequest=null,alignmentIdentity='',alignmentDisplayedFrame=null;
  let sourcePlayer=null,nativeSourceTime=null,beforeFirstMethodFrame=false;
  // The high-rate method clock is only a view. The legacy source bundle,
  // retarget selections and downstream input snapshots keep their own clock.
  let source30View=null,source30Index=0,source30Pinned=false,comparisonClockIndex=-1;
  const openMethodFrameData=new Set();
  const v7Id='object_contact_v7';
  const newV7Id='object_contact_v7_new';
  const s1Id='object_contact_s1_sam2gd';
  const v7PointerNames={[v7Id]:'/manifest-v7-30hz.json',[newV7Id]:'/manifest-v7-new-30hz.json',[s1Id]:'/manifest-s1-sam2gd-30hz.json',object_contact_s2_fpose:'/manifest-s2-fpose-30hz.json',object_contact_s12_fused:'/manifest-s12-fused-30hz.json'};
  const isV7=id=>Object.hasOwn(v7PointerNames,id);
  const tracking30Ids=new Set(['object_contact_v6_fused',...Object.keys(v7PointerNames)]);
  // Further 02 30 Hz methods come from the registry: compute rows that output object30 and name a pointer.
  function mergeRegisteredPointers(){
    for(const [id,row] of window.EgoWorkflowMethods?.methods?.('tracking')||[]){
      if(id==='object_contact_v6_fused'||Object.hasOwn(v7PointerNames,id)||row.mode!=='compute'||
         !row.outputs?.includes('object30')||!/^[A-Za-z0-9._-]+\.json$/.test(row.pointer||''))continue;
      v7PointerNames[id]='/'+row.pointer;tracking30Ids.add(id);
    }
  }
  window.addEventListener?.('ego-methods-ready',mergeRegisteredPointers);
  window.EgoWorkflowMethods?.ready?.then(mergeRegisteredPointers);
  const sourceV7Views=new Map(),v7LoadKeys=new Map();
  let pendingV7Frame=null;
  const v7Jobs=new Map();
  const v7BusyStages=['submitting','queued','running','loading'];
  function activeV7Job(id){return v7Jobs.get(state.clip?.id+'|'+id+'|'+currentTargetRevision());}
  const touchMethods={tracking:'object_rgbd_mesh',skeleton:'human_rgbd_landmarks'};
  const touchscale=()=>state.clip?.recording_format==='touchscale_rgbd';
  const importedCameraOrder=[
    ['rgb_head','头部彩色'],['depth_head','头部深度'],
    ['wrist_left','左腕彩色'],['wrist_right','右腕彩色']
  ];
  const importedCameraCards=new Map();
  function mountImportedCameras(){
    const grid=$('importedCameraGrid');
    if(!grid||importedCameraCards.size)return;
    for(const [stream,label] of importedCameraOrder){
      const card=document.createElement('article');
      const title=document.createElement('h3');
      const header=document.createElement('div');
      const image=document.createElement('img');
      const missing=document.createElement('div');
      const footer=document.createElement('div');
      const index=document.createElement('span');
      const timing=document.createElement('span');
      header.className='card-top';
      card.className='source-card imported-camera-card';
      card.dataset.stream=stream;
      title.textContent=label;
      image.alt=label+'当前帧';
      image.hidden=true;
      missing.className='imported-camera-missing';
      missing.textContent='当前时刻无可用画面';
      footer.className='card-bottom';
      index.className='mono';
      timing.className='mono';
      image.addEventListener('error',()=>{image.hidden=true;missing.hidden=false;});
      header.appendChild(title);
      footer.append(index,timing);
      card.append(header,image,missing,footer);
      if(stream==='depth_head'){
        const scale=document.createElement('span');
        scale.className='imported-depth-scale';
        scale.textContent='近 0.2 m → 远 1.5 m · 黑色为缺测';
        footer.appendChild(scale);
      }
      grid.appendChild(card);
      importedCameraCards.set(stream,{image,missing,index,timing});
    }
  }
  function paintImportedCameras(frame){
    mountImportedCameras();
    const rgb=frame.cameras?.find(camera=>camera.stream==='rgb_head');
    for(const [stream,card] of importedCameraCards){
      const observation=frame.sourceStreams?.[stream];
      let media=frame.cameras?.find(camera=>camera.stream===stream)?.rawUrl;
      if(stream==='depth_head'&&observation?.available&&Number.isInteger(observation.index)&&rgb?.rawUrl){
        const root=rgb.rawUrl.replace(/\/rgb_head\/\d+\.jpg$/,'/depth_head/');
        if(root!==rgb.rawUrl)media=root+String(observation.index).padStart(6,'0')+'.jpg';
      }
      const path=observation?.available&&media?asset(media,state.source):'';
      if(path!==card.image.dataset.preview){
        card.image.dataset.preview=path;
        if(path)card.image.src=path;
        else card.image.removeAttribute('src');
        card.image.hidden=!path;
        card.missing.hidden=Boolean(path);
      }
      card.index.textContent=observation?.available?'源帧 '+(observation.index+1):'无配对帧';
      const offset=observation?.deltaMs;
      card.timing.textContent=stream==='rgb_head'?'时间基准':
        observation?.available&&Number.isFinite(offset)?'相对头部彩色 '+(offset>0?'+':'')+M.fmt(offset,Math.abs(offset)<.01?3:1)+' ms':'';
    }
  }
  const clipName=c=>c?.recording_format==='touchscale_rgbd'
    ? (c.segmentId==='mug-pick-place'&&c.label==='Move the mug holding a small amount of water onto the coaster'
        ? 'TouchScale · 白杯拿放' : c.label||c.display_id)
    : (c?.display_id||c?.id)+(c?.label?' · '+c.label:'');   // optional operator segment label (2026-12-01), display only
  const source30Methods={tracking:'object_contact_v6_fused',skeleton:'human_emf'};
  function comparisonSource30(){
    const view=source30View;
    return view&&view.clip===state.clip?.id&&view.method===source30Methods[pipelinePreview?.stage]&&
      view.revision===currentTargetRevision()&&!state.dirtyMethods.has(view.method)?view:null;
  }
  function comparisonV7(id){
    const v6=comparisonSource30(),v7=sourceV7Views.get(id);
    if(state.clip?.externalPreviewUrl&&id===newV7Id&&v7?.clip===state.clip.id)return v7;
    return v6?.method==='object_contact_v6_fused'&&v7?.clip===state.clip?.id&&v7.revision===currentTargetRevision()&&
      v7.index.v6ObjectBundleSha256===v6.index.objectBundleSha256&&
      v7.index.v6ObjectSidecarSha256===v6.index.objectSidecarSha256&&
      v7.index.samplingIdentitySha256===v6.index.samplingIdentitySha256?v7:null;
  }
  function activeSource30(){
    const view=isV7(pipelinePreview?.method)?comparisonV7(pipelinePreview.method):comparisonSource30();
    return view&&view.method===pipelinePreview?.method?view:null;
  }
  function source30AtTime(view,time){return M.frameAtTime(view.entries,time+1e-7);}
  function comparisonClockMoved(time){
    const view=comparisonSource30(),next=view?source30AtTime(view,time):-1;
    if(next===comparisonClockIndex)return false;
    comparisonClockIndex=next;return true;
  }
  function restoreV7Frame(){
    if(pendingV7Frame?.clip!==state.clip?.id||!isV7(activeSource30()?.method))return false;
    const index=pendingV7Frame.index;pendingV7Frame=null;
    setReviewFrame(index);
    return true;
  }
  function source30Entry(){return activeSource30()?.entries[source30Index]||null;}
  function displayedFrame(){return source30Entry()?.frame||state.frames[state.frame];}
  function setTimelineBounds(){
    const n=activeSource30()?.entries.length??state.frames.length;
    $('frameRange').max=String(Math.max(0,n-1));$('frameRange').disabled=n<2;
    for(const id of ['play','previousFrame','nextFrame'])$(id).disabled=!n;
  }
  async function loadV7Comparison(v6,id,force=false){
    const {clip,index:base}=v6,key=clip+'|'+base.objectBundleSha256+'|'+base.objectSidecarSha256+'|'+base.targetRevision;
    if(force){v7LoadKeys.delete(id);sourceV7Views.delete(id);}
    if(v7LoadKeys.get(id)===key&&sourceV7Views.has(id)){
      window.dispatchEvent(new CustomEvent('review-v7-ready',{detail:{clip}}));
      return;
    }
    if(v7LoadKeys.get(id)===key)return;
    v7LoadKeys.set(id,key);
    try{
      const response=await fetch(new URL('viewer/computed/'+clip+v7PointerNames[id],document.baseURI),{cache:'no-store'});
      if(!response.ok)return;
      const index=await response.json();
      if((index.methodId||v7Id)!==id||index.clip!==clip||index.status!=='complete'||index.outputHz!==30||index.targetRevision!==base.targetRevision||
        index.samplingIdentitySha256!==base.samplingIdentitySha256||index.v6ObjectBundleSha256!==base.objectBundleSha256||index.v6ObjectSidecarSha256!==base.objectSidecarSha256)return;
      const {bundle,sidecar}=await window.Source30Preview.loadVerified(index,clip,'object');
      if(v7LoadKeys.get(id)!==key||state.clip?.id!==clip||currentTargetRevision()!==index.targetRevision||
        sidecar.frames.length!==v6.entries.length||bundle.frames.length!==base.sourceExposureFrames)return;
      const entries=sidecar.frames.map((sample,i)=>{
        if(Math.abs(sample.time_s-v6.entries[i].time_s)>1e-7)return null;
        const j=window.Source30Preview.selection(sidecar,sample,bundle),frame=bundle.frames[j];
        return frame?.overlays?.[id]?{time_s:sample.time_s,frame}:null;
      });
      if(entries.some(x=>!x))return;
      sourceV7Views.set(id,{clip,method:id,bundle,sidecar,index,entries,frames:new Set(entries.map(x=>x.frame)),revision:index.targetRevision});
      if(!Object.hasOwn(methodVisibility.methods,id))setMethodVisible(id,true);
      else{renderMethodControls();renderCards();paintFrame();}
      restoreV7Frame();
      window.dispatchEvent(new CustomEvent('review-v7-ready',{detail:{clip}}));
    }catch{/* Optional diagnostic output is unavailable; retain V6. */}
  }
  function setSource30MethodOutput(data){
    if(!data){
      if(!source30View)return;
      source30View=null;source30Index=0;source30Pinned=false;comparisonClockIndex=-1;
      setTimelineBounds();renderCards();void paintFrame();return;
    }
    const {clip,method,bundle,sidecar,index}=data;
    const expectedKind=method===source30Methods.tracking?'object':method===source30Methods.skeleton?'hand':null;
    if(!expectedKind||clip!==state.clip?.id||bundle?.clip!==clip||sidecar?.clip!==clip||
       sidecar.sourceKind!==expectedKind||sidecar.outputHz!==30||index?.clip!==clip||index.outputHz!==30||
       index.targetRevision!==currentTargetRevision()||!index.samplingIdentitySha256||
       bundle.samplingIdentitySha256!==index.samplingIdentitySha256||sidecar.samplingIdentitySha256!==index.samplingIdentitySha256||
       !Array.isArray(sidecar.frames)||sidecar.frames.length!==index.outputFrames||!sidecar.frames.length||
       !Array.isArray(bundle.frames)||bundle.frames.length!==index.sourceExposureFrames)return;
    if(source30View?.bundle===bundle&&source30View?.sidecar===sidecar&&source30View?.method===method)return;
    const start=sidecar.frames[0].time_s;
    const entries=sidecar.frames.map((sample,i)=>{
      const l=bundle.frames[sample.source_left_index],r=bundle.frames[sample.source_right_index];
      if(!l||!r||![sample.time_s,sample.source_left_time_s,sample.source_right_time_s].every(Number.isFinite)||Math.abs(sample.time_s-(start+i/30))>1e-7||
         Math.abs(M.frameTime(l)-sample.source_left_time_s)>1e-6||Math.abs(M.frameTime(r)-sample.source_right_time_s)>1e-6)
        return null;
      const frame=Math.abs(M.frameTime(l)-sample.time_s)<=Math.abs(M.frameTime(r)-sample.time_s)?l:r;
      return {time_s:sample.time_s,frame};
    });
    if(entries.some(x=>!x))return;
    const time=source30Entry()?.time_s??nativeSourceTime??M.frameTime(state.frames[state.frame]||{});
    comparisonClockIndex=-1;
    source30View={clip,method,bundle,sidecar,index,entries,frames:new Set(entries.map(x=>x.frame)),revision:index.targetRevision};
    source30Index=Number.isFinite(time)?source30AtTime(source30View,time):0;
    source30Pinned=false;
    setTimelineBounds();renderCards();void paintFrame();
    if(method==='object_contact_v6_fused')for(const id of Object.keys(v7PointerNames))void loadV7Comparison(source30View,id);
  }
  const imageCache=new Map(), scriptCache=new Map();
  // Separate read-only historical source bundles from the active algorithm.
  // The source remains untouched; a special alias is exposed only for the
  // recording in which that actual result was produced.
  const specialBundleCache=new Map();
  const specialSources={
    'normal-8':{
      object_special_normal8_v3:'object_v3',object_special_normal8_v4_tag:'object_v4_contact_tag',
      object_special_normal8_v4_emf:'object_v4_contact_proxy',object_special_normal8_v4_blind:'object_v4_blind_tag',
      object_special_normal8_v4_static:'object_v4_static',object_special_normal8_v5_contact:'object_v5_contact_only',
      object_special_normal8_v5_full:'object_v5_posterior'
    },
    'sync-7':{
      object_special_sync7_v11:'object_v5_posterior',object_special_sync7_v9:'object_v5_offline_v9',
      object_special_sync7_pinch:'object_v5_contact_repair',object_special_sync7_oldv5:'object_v5_previous'
    }
  };
  function physicsBundle(){
    const d=window.REVIEW_PHYSICS?.[state.clip?.id];
    const source=d?.sourceBundleUrl??null,active=state.resultBundleUrl??null;
    return d&&source===active&&(d.targetRevision||'default')===currentTargetRevision()&&d.sourceTrack===state.trackId&&d.sourceHand===state.handSource?d:null;
  }
  function physicsIds(){return Object.keys(physicsBundle()?.methods||{});}
  async function loadPhysicsResults(id,token){
    await script('viewer/physics-index.js?refresh='+token);if(token!==state.loadToken)return;
    const path=window.REVIEW_PHYSICS_INDEX?.[id];if(path)await script(path+(path.includes('?')?'&':'?')+'refresh='+token);
  }
  function learningBundle(){return window.REVIEW_EGO_LEARNING?.[state.clip?.id]||null;}
  function learningIds(){return Object.keys(learningBundle()?.methods||{});}
  async function loadLearningResults(id,token){
    try{
      await script('viewer/ego-learning-index.js');
      if(token!==state.loadToken)return;
      const path=window.REVIEW_EGO_LEARNING_INDEX?.[id];
      if(path)await script(path);
    }catch{/* The optional learning archive must never block the current recording. */}
  }
  // These are display variants of saved robot motions, not extra algorithms.
  const cleanSceneParents={robot_direction_clean:'robot_direction',robot_topo_clean:'robot_topo',robot_topo_emf_clean:'robot_topo_emf'};
  function cleanSceneBundle(){
    const d=window.REVIEW_CLEAN_SCENES?.[state.clip?.id];
    if(!d||!state.bundle||d.clip!==state.clip?.id||d.sourceBundleUrl!==state.resultBundleUrl||
       (d.targetRevision||'default')!==currentTargetRevision()||
       (state.bundle.targetRevision||'default')!==(d.targetRevision||'default')||!Array.isArray(d.frames))return null;
    return d;
  }
  async function loadCleanScenes(id,token){
    await script('viewer/clean-scene-index.js');
    if(token!==state.loadToken||state.clip?.id!==id)return;
    const path=window.REVIEW_CLEAN_SCENE_INDEX?.[id];if(path)await script(path);
  }
  const v2DiagnosticIds=['object_shared_v2','object_v2_temporal_hypothesis','object_v2_unconfirmed_visual','object_v2_if_grasped','object_v2_if_stationary'];
  function v2DiagnosticBundle(){
    const d=window.REVIEW_V2_DIAGNOSTICS?.[state.clip?.id];
    if(!d||d.clip!==state.clip?.id||d.source_clip!==state.clip?.id||d.diagnosticOnly!==true||d.qualifiedForPreciseRetargeting!==false||d.fitStride!==1)return null;
    if(!state.bundle||state.bundle.clip!==d.clip||state.resultBundleUrl!==d.sourceBundleUrl||state.bundle.trackingMethodId!=='shared-contact-visual-v1')return null;
    const revision=state.targetPreview?.targetRevision||state.bundle.targetRevision||'default';
    if(revision!==d.targetRevision||(state.bundle.targetRevision||'default')!==d.targetRevision||!Array.isArray(d.frames)||d.frames.length!==state.baseFrames.length)return null;
    return d;
  }
  async function loadV2Diagnostics(id,token){
    await script('viewer/v2-diagnostic-index.js');
    if(token!==state.loadToken||state.clip?.id!==id)return;
    const path=window.REVIEW_V2_DIAGNOSTIC_INDEX?.[id];
    if(path)await script(path);
  }
  // Old visibility preferences did not delete data and must not silently
  // become deletions. The shared historical artifact cannot be removed here.
  function specialMethod(id){
    const clip=state.clip?.id,sourceId=specialSources[clip]?.[id],bundle=specialBundleCache.get(clip);
    if(!sourceId||!bundle?.frames||bundle.methods?.[sourceId]?.available!==true)return null;
    if(!bundle.frames.some(f=>f.overlays?.[sourceId]?.available))return null;
    return {sourceId,bundle};
  }
  async function loadSpecialBundle(id,token){
    if(!specialSources[id]||specialBundleCache.has(id))return;
    if(id==='normal-8'){
      const bundle=window.REVIEW_CLIPS?.[id];if(bundle?.clip===id)specialBundleCache.set(id,bundle);
      return;
    }
    if(id==='sync-7'){
      if(isSync7Special()&&state.bundle?.clip===id){specialBundleCache.set(id,state.bundle);return;}
      // The old classic script writes its usual global. Capture it separately
      // and restore the current result so an archive cannot replace the user’s
      // selected candidate or be mistaken for a new calculation.
      const table=window.REVIEW_COMPUTED_CLIPS||(window.REVIEW_COMPUTED_CLIPS={});
      const previous=table[id];
      try{
        await script('viewer/computed/sync-7/versions/sync7-offline-joint-v11/v5.js?historical-special-v11');
        const historical=table[id];
        if(historical?.clip===id&&historical.methods?.object_v5_offline_v9?.status==='saved_prior_version')specialBundleCache.set(id,historical);
      }finally{
        if(token===state.loadToken&&state.clip?.id===id&&state.bundle?.clip===id)table[id]=state.bundle;
        else if(previous)table[id]=previous;else delete table[id];
      }
    }
  }
  const rootBase=new URL('.',document.baseURI).href;
  const categories=['normal','miss','adjust','abort','reference','ace'];
  const removedMethods=new Set(['object_cad_silhouette_8hz','object_contact_v6','object_generic_stationary','object_generic_tag_touch_gated','object_generic_tag_ungated']);
  // v6 remains a backend dependency of fused; it is no longer a selectable method.
  const recomputableMethods=['object_contact_v6_fused','object_v5_posterior','object_v5_forward','object_generic_contact_motion','human_emf','robot_direction','robot_topo','robot_topo_emf'];
  const stateNames={no_contact:'当前无加载接触证据',contact_forming:'接触形成',stable_grasp_candidate:'稳定抓持候选',contact_changed_or_slip_risk:'接触变化／滑移风险',contact_lost:'接触已退出',contact_gated_tag_no_slip_prediction:'触觉门控 · 无滑移候选',contact_proxy_rigid_candidate:'指端代理 · 刚体运动候选',contact_changed_or_slip_candidate_unknown_motion:'接触改变，运动不确定',contact_gated_tag_prediction:'接触门控运动候选',visible_reacquired_static_candidate:'可见静止位置估计',reviewed_static_block_estimate:'人工复核静止段估计',visible_and_contact_updated:'视觉与接触更新',visual_updated_no_hand_coupling:'视觉已更新，未绑手',contact_constrained_prediction:'接触约束运动候选',contact_motion_hypothesis_weak_constraint:'弱接触运动候选',contact_lost_motion_and_support_unconfirmed:'接触退出，运动与支撑待确认',initial_visual_block:'离线初始化展示',last_seen_static_hypothesis:'保持最后已知位置假设',tactile_stale_contact_constraint_disabled:'触觉过期，已停用接触约束',contact_present_hand_pose_missing_unknown_motion:'有接触，手位姿缺失'};
  function readable(value){return ({v7_joint_window_refit:'短窗口联合优化',v7_joint_window_inferred:'短窗口推断 · 原追踪缺失',v7_stereo_checked_identity_refit:'杯身分离 · 双目核验候选',v7_motion_gated_conditional_recovery:'运动门控条件恢复',offline_static_multiview:'多视角共享静止位姿',offline_identity_gated_stereo:'当帧双目校正',offline_anchored_contact_prediction:'条件运动／记忆预测',v7_tactile_two_sided_prediction:'触觉约束 · 双向插值',v7_tactile_memory_prediction:'条件运动／记忆预测',v7_stationary_memory_prediction:'静止记忆 · 条件预测',v7_stationary_joint_candidate:'多帧双目静止拟合 · 条件估计',v7_forward_grasp_prediction:'随手运动 · 条件预测',v7_release_memory_prediction:'放手后位置记忆 · 条件预测',stationary_object_hypothesis:'静止物体候选',object_memory_hypothesis:'对象记忆候选',grasp_attachment_hypothesis:'抓持关系候选',no_opposed_contact_evidence:'未检出对指压力',opposed_contact_candidate:'对指接触候选',temporal_hypothesis:'视觉时序候选 · 身份未核验',visual_fit_identity_unverified:'视觉候选 · 身份未核验',conditional_if_grasped_and_no_slip:'条件假设：已抓住且无滑移',conditional_if_stationary:'条件假设：保持静止',unknown_object_pose:'当前物体位置未知',global_hand_unobserved:'当前无全局手位姿，保留腕局部手型',inherited_fitted_unqualified_bridge:'SDK形状＋候选安装关系（未独立标定）',visual_and_contact_updated:'视觉与接触共同更新',initialized_first_current_visual_candidate:'首个当前视觉观测初始化',stationary_hypothesis_from_first_visual:'保持初始位置的静止假设',contact_gated_tag_rigid_hypothesis:'接触门控随手运动候选',ungated_tag_rigid_hypothesis:'无接触门控的随手运动候选',outside_contact_stationary_hypothesis:'接触外静止假设',tag_missing_or_invalid_pose_unknown:'标签缺失，当前位姿未知',unobserved_last_known_only:'仅最后已知位置，当前位姿未知',initialization_seed_only:'预处理几何初值，非测量真值',saved_kinematic_replay_no_dynamics:'已求解 · 运动学显示',recomputed_kinematic_retarget_no_dynamics:'已重算 · 运动学显示',not_solved_source_pose_unknown:'物体位姿未知 · 本帧未求解',no_saved_retarget_for_source_frame:'当前帧没有已求解动作',offline_joint_estimate:'离线手物联合估计',holding_candidate:'持物候选',forming_candidate:'接触形成候选',no_rigid_grasp_evidence:'无稳定刚性抓持证据',inherited_observed_tag:'原有同帧标签',id2_board_cross_eye_decoded_candidate:'双目小标签＋固定板关系',not_run_for_this_clip:'此片段尚无该方法结果',not_requested_for_current_target:'本次未请求该方法',source_camera_unobserved_old_projection_hidden:'原版缺少当前相机定位，未显示旧投影',camera_reference_invalid:'当前相机参考位姿无效',pinch_rigid_motion_hypothesis:'捏持约束随手运动候选',short_last_seen_static_hypothesis:'短时保持最后位置假设',visual_and_pinch_updated:'视觉与捏持约束共同更新',visual_updated_no_hand_coupling:'视觉已更新，未绑定手部',persistent_opposed_pinch_hypothesis:'持续对指捏持候选',brief_contact_dropout_hypothesis:'接触短暂掉线候选',no_supported_grasp_hypothesis:'尚无可靠夹持证据',cam1_decoded:'右目标签识别',original_direct_CAM0_TAG1:'左目标签识别',pixel_tracked_tag_plane:'标签图案跟踪',none:'暂无有效标签位姿',strong_stereo_consistent_anchor_correction:'双目一致观测修正相对位置',recent_visual_pose_at_grasp_onset_candidate:'以夹持前的近期视觉位置建立关系'})[value]||stateNames[value]||value||'—';}
  function trackingEvidenceNote(overlay){if(!overlay?.graspHypothesis)return '';const g=overlay.fixedGeometryMm;const size=g?`；固定杯尺寸：口径${M.fmt(g.topDiameter,0)}／底径${M.fmt(g.bottomDiameter,0)}／高${M.fmt(g.height,0)}毫米，不逐帧缩放`:'';return '手背定位：'+readable(overlay.status==='v7_forward_grasp_prediction'?'手背标签记录':overlay.tagObservationSource)+(overlay.releaseEvidence?'；已检测到压力下降与张指释放证据':'')+(overlay.anchorUpdateReason?'；'+readable(overlay.anchorUpdateReason):'')+(overlay.usesFutureObservations?'；离线估计使用后续图像':'')+(overlay.cameraPoseObserved===false?'；当前相机参考位姿为模型估计':'')+(overlay.orientationAmbiguous?'；杯轴方向仍有歧义':'')+size+'。';}
  function url(path,base=rootBase){try{return new URL(path,base).href;}catch{return '';}}
  function script(path){const absolute=url(path);if(scriptCache.has(absolute))return scriptCache.get(absolute);const promise=new Promise((resolve,reject)=>{const el=document.createElement('script');el.src=absolute;el.onload=resolve;el.onerror=()=>reject(new Error('未找到本地数据：'+path));document.body.appendChild(el);});scriptCache.set(absolute,promise);return promise;}
  function asset(path,bundle=state.bundle||state.source){return path?url(path,bundle?.assetBaseUrl||rootBase):'';}
  const loadedImages=new Set();
  function loadImage(path){if(!path)return Promise.resolve(null);if(imageCache.has(path)){const hit=imageCache.get(path);imageCache.delete(path);imageCache.set(path,hit);return hit;}const promise=new Promise(resolve=>{const image=new Image();image.onload=()=>{loadedImages.add(path);if(loadedImages.size>400)loadedImages.delete(loadedImages.values().next().value);resolve(image);};image.onerror=()=>resolve(null);image.src=path;});imageCache.set(path,promise);if(imageCache.size>100){const first=imageCache.keys().next().value;imageCache.delete(first);}return promise;}
  function isPreparedClip(clip){
    return typeof clip.id==='string'&&clip.id.length>0&&
      typeof clip.session_id==='string'&&/^[A-Za-z0-9][A-Za-z0-9_.-]*$/.test(clip.session_id)&&
      clip.recorded_status==='recorded'&&!clip.deleted&&
      Number.isFinite(clip.start_s)&&Number.isFinite(clip.end_s)&&clip.start_s>=0&&clip.end_s>clip.start_s;
  }
  function listFromCatalog(){
    const catalog=window.REVIEW_CATALOG||{};
    const clips=catalog.clips||[];
    if(preparedSourceOnly){
      const counts=new Map();
      for(const clip of clips)counts.set(clip.id,(counts.get(clip.id)||0)+1);
      // Data bundles and compute routes address clips by ID, so an ambiguous ID cannot enter the workflow.
      return clips.filter(clip=>isPreparedClip(clip)&&counts.get(clip.id)===1).map(clip=>({...clip,isAce:false}));
    }
    const list=clips.map(clip=>({...clip,isAce:false}));
    for(const clip of catalog.ace_short_clips||[]){
      list.push({...clip,id:clip.id||clip.clip_id,isAce:true,category:'ace'});
    }
    return list;
  }
  function segmentReference(id){
    const clip=state.clips.find(row=>row.id===id ||
      (row.segmentRevision && row.recordingId+':'+row.segmentId===id));
    if(!clip?.segmentRevision)return null;
    return {clip:clip.id,recordingId:clip.recordingId,segmentId:clip.segmentId,segmentRevision:clip.segmentRevision};
  }
  function getPreparedRecordingId(){
    return state.clip&&!state.clip.isAce ? state.clip.session_id||null : null;
  }
  function getPreparedRecordings(){
    const counts=new Map(),labels=new Map();
    for(const clip of state.clips){
      if(!isPreparedClip(clip)||clip.isAce||unaligned(clip))continue;
      counts.set(clip.session_id,(counts.get(clip.session_id)||0)+1);
      if(clip.recording_format==='touchscale_rgbd')labels.set(clip.session_id,clipName(clip));
    }
    // One recording list for capture and 01: the registry's recordings, including ones without segments.
    const registry=window.REVIEW_CATALOG?.recordings;
    if(Array.isArray(registry))return registry.map(row=>({sessionId:row.recordingId,clipCount:counts.get(row.recordingId)||0,
      label:labels.get(row.recordingId)||row.label||row.recordingId,origin:row.origin}));
    return [...counts].map(([sessionId,clipCount])=>labels.has(sessionId)
      ? {sessionId,clipCount,label:labels.get(sessionId)} : {sessionId,clipCount});
  }
  function preparedClipsFor(sessionId){
    return state.clips.filter(clip=>clip.session_id===sessionId&&!clip.isAce&&isPreparedClip(clip));
  }
  const unaligned=clip=>preparedSourceOnly&&clip?.aligned===false&&!clip?.publication;
  const publicationLabel=job=>job?.state==='queued'||job?.state==='running'?'准备中':
    job?.state==='failed'?'交付失败':job?.state==='needs_input'?'缺少输入':'';
  const unalignedNote='录制空间坐标尚未就绪';
  function getPreparedClipIds(sessionId = getPreparedRecordingId()){
    return preparedClipsFor(sessionId).map(clip=>clip.id);
  }
  async function selectPreparedRecording(sessionId, clipId){
    const clips=preparedClipsFor(sessionId);
    if(!clips.length)return false;
    if(state.clip&&clips.some(clip=>clip.id===state.clip.id)&&(!clipId||state.clip.id===clipId))return true;
    for(const id of ['search','categoryFilter','coverageFilter'])$(id).value=id==='search'?'':'all';
    const ready=clips.filter(clip=>!unaligned(clip));
    if(!ready.length)return false;
    await selectClip(ready.find(clip => clip.id === clipId)?.id || ready[0].id);
    return getPreparedRecordingId()===sessionId;
  }
  function visibleClips(){
    const clips=preparedSourceOnly
      ? preparedClipsFor(getPreparedRecordingId())
      : state.clips.filter(clip=>(state.librarySource||'current')==='ace'?clip.isAce:!clip.isAce);
    const coverage=preparedSourceOnly&&isInputStage()?'all':$('coverageFilter').value;
    return M.filtered(clips,$('search').value,$('categoryFilter').value,coverage);
  }
  function renderLibrary(){
    const clips=visibleClips(),list=$('clipList');
    const rawOnly=preparedSourceOnly&&isInputStage();
    $('coverageFilter').hidden=rawOnly;
    $('filteredCount').textContent=clips.length+' 段';
    const previous=new Map([...list.children].map(row=>[row.dataset.clipKey,row]));
    let cursor=list.firstElementChild;
    for(const clip of clips){
      let row=previous.get(clip.id);
      let button=row?.classList.contains('clip-item')?row:row?.querySelector('.clip-item');
      if(!button){
        button=document.createElement('button');
        button.type='button';
        button.className='clip-item';
        button.onclick=()=>{
          if(state.clip?.id!==clip.id)void selectClip(clip.id);
        };
        if(preparedSourceOnly){
          button.ondblclick=()=>{
            if(state.clip?.id!==clip.id)void selectClip(clip.id);
            window.EGO_PIPELINE_UI?.openInput?.();
          };
        }
        row=window.BatchClipSelection?.decorate(button,clip)||button;
        row.dataset.clipKey=clip.id;
      }
      const active=state.clip?.id===clip.id,blocked=unaligned(clip),name=clipName(clip);
      button.classList.toggle('active',active);
      button.classList.toggle('unaligned',blocked);
      button.disabled=blocked;
      button.title=blocked?(clip.alignmentReason||unalignedNote):preparedSourceOnly?'双击打开 01 输入':'';
      button.setAttribute('aria-label',blocked?'片段 '+name+' · '+unalignedNote:'查看片段 '+name);
      button.setAttribute('aria-current',String(active));
      const tags=[];
      if(!rawOnly&&M.hasTracking(clip))tags.push('<span class="pill good">闭环</span>');
      if(!rawOnly&&M.hasHandComparison(clip))tags.push('<span class="pill">手型对照</span>');
      if(clip.isAce)tags.push('<span class="pill">ACE</span>');
      const status=publicationLabel(clip.publication);
      if(status)tags.push('<span class="pill">'+esc(status)+'</span>');
      if(blocked)tags.push('<span class="pill">未对齐</span>');
      const markup=`<span class="clip-line"><span class="clip-id">${esc(name)}</span></span><span class="clip-sub mono">${M.fmt(clip.start_s,1)}–${M.fmt(clip.end_s,1)} s</span><span class="clip-kind">${esc(M.categoryLabels[M.category(clip)])}</span>${tags.length?'<span class="clip-tags">'+tags.join('')+'</span>':''}`;
      // A click can cause multiple redraws. Keep the row and its pointer target until the second click arrives.
      if(button.dataset.markup!==markup){
        button.innerHTML=markup;
        button.dataset.markup=markup;
      }
      if(row!==cursor)list.insertBefore(row,cursor);
      cursor=row.nextElementSibling;
      previous.delete(clip.id);
    }
    for(const row of previous.values())row.remove();
    if(!clips.length&&preparedSourceOnly){
      const empty=document.createElement('p');
      empty.className='clip-list-empty';
      empty.textContent=getPreparedRecordingId()?'没有匹配的片段':'暂无片段';
      list.appendChild(empty);
    }
  }
  function setNotice(text,kind=''){const el=$('clipNotice');el.textContent=text;el.className='notice'+(kind?' '+kind:'');}
  function updateHeading(){const c=state.clip;$('clipTitle').textContent=clipName(c);$('sessionLabel').textContent='SESSION '+(c.session_id||window.REVIEW_CATALOG?.session?.id||window.REVIEW_CATALOG?.session_id||window.REVIEW_CATALOG?.primary_session||'未登记');$('clipInfo').innerHTML=`<span>${esc(M.categoryLabels[M.category(c)])}</span><span>·</span><span class="mono">${M.fmt(c.start_s)}–${M.fmt(c.end_s)} s</span><span>·</span><span>${esc(c.split||'未指定划分')}</span>`;renderLibrary();}
  const source8Ids=['human_emf_contact_8hz'];
  // 03 hand methods shown from their own 30 Hz pointers. Derived from the registry (skeleton methods run by the 03
  // segment runner that output hand30, without role prerequisite / legacy, and not the source30 / 8 Hz methods);
  // this list is the fallback until the catalog is loaded. [0] stays the legacy clean bundle method.
  const hand03Ids=['human_emf_clean_v2','human_sdk_raw30','human_emf_clean_v3'];
  function syncHand03Ids(){
    const registry=window.EgoWorkflowMethods;if(!registry?.catalog)return;
    const skip=new Set([...Object.values(source30Methods),...source8Ids]);
    const ids=registry.methods('skeleton').filter(([id,row])=>row.segRunner==='hand03_segment'&&!row.legacy&&(row.outputs||[]).includes('hand30')
      &&registry.kind?.('skeleton',row)!=='prerequisite'&&!row.hidden&&!skip.has(id)).map(([id])=>id);   // legacy rows stay comparable (folded group)
    if(!ids.length)return;
    const ordered=[...hand03Ids.filter(id=>ids.includes(id)),...ids.filter(id=>!hand03Ids.includes(id))];
    if(ordered[0]!=='human_emf_clean_v2'&&ids.includes('human_emf_clean_v2'))ordered.splice(ordered.indexOf('human_emf_clean_v2'),1),ordered.unshift('human_emf_clean_v2');
    hand03Ids.splice(0,hand03Ids.length,...ordered);
  }
  syncHand03Ids();window.addEventListener?.('ego-methods-ready',syncHand03Ids);
  function hand03Bundle(){
    const b=window.REVIEW_HAND03?.[state.clip?.id];
    return b&&b.clip===state.clip?.id&&b.fps===30&&b.methodId===hand03Ids[0]?b:null;
  }
  function hand03Row(clean,device,time){
    if(!clean.byDevice)clean.byDevice=new Map(clean.frames.filter(f=>f.deviceNs!=null).map(f=>[f.deviceNs,f]));
    const row=clean.byDevice.get(String(device));
    return row&&Math.abs(row.time_s-time)<1e-3?row:null;
  }
  // 03 rows are the 30 Hz hand exposures; their images and cameras come from
  // that same exposure bundle, not from the sparser legacy review bundle.
  const hand03Sources=new Map();
  function hand03Source(clip=state.clip?.id){
    const clean=window.REVIEW_HAND03?.[clip],hit=hand03Sources.get(clip);
    return clean&&hit?.url===clean.sourceBundleUrl?hit.bundle:null;
  }
  async function loadHand03Source(clip){
    const clean=window.REVIEW_HAND03?.[clip],path=clean?.sourceBundleUrl;
    if(!path||!path.startsWith('viewer/computed/'+clip+'/versions/')||path.includes('..')||hand03Source(clip))return;
    const table=window.REVIEW_COMPUTED_CLIPS||(window.REVIEW_COMPUTED_CLIPS={}),had=Object.hasOwn(table,clip),previous=table[clip];
    try{
      delete table[clip];
      await script(path+'?hand03-source');
      const b=table[clip];
      if(b?.clip===clip&&b.samplingIdentitySha256===clean.samplingIdentitySha256&&Array.isArray(b.frames))
        hand03Sources.set(clip,{url:path,bundle:b});
    }catch{/* Overlay rows stay unavailable without their exposure bundle. */}
    finally{if(had)table[clip]=previous;else delete table[clip];}
  }
  async function loadHand03(clip,force=false){
    if(!/^[a-z][a-z0-9_-]{0,47}$/.test(clip||''))return;
    try{await script('viewer/computed/'+clip+'/hand03-clean-v2.js'+(force?'?run='+Date.now():''));}catch{/* No 03 clean result for this clip. */}
    await loadHand03Source(clip);
    if(state.clip?.id!==clip)return;
    if(window.REVIEW_SOURCE8?.[clip]?.summary?.sourceIndexSha256){
      let digest=null;
      try{
        const response=await fetch('viewer/computed/'+clip+'/manifest-30hz.json',{cache:'no-store'});
        if(response.ok)digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await response.arrayBuffer())),x=>x.toString(16).padStart(2,'0')).join('');
      }catch{}
      if(state.clip?.id!==clip)return;
      state.source8IndexHash=digest;
    }
    if(force){renderMethodControls();renderCards();paintFrame();}
  }
  function source8Bundle(){
    const b=window.REVIEW_SOURCE8?.[state.clip?.id];
    return b&&b.clip===state.clip?.id&&
      b.targetRevision===currentTargetRevision()&&b.summary?.fps===8&&
      (b.summary.sourceIndexSha256?b.summary.sourceIndexSha256===state.source8IndexHash:b.sourceBundleUrl===state.resultBundleUrl&&b.summary.samplingIdentitySha256===state.bundle?.samplingIdentitySha256)?b:null;
  }
  async function loadSource8(clip,force=false){
    if(!/^[a-z][a-z0-9_-]{0,47}$/.test(clip||''))return;
    try{await script('viewer/computed/'+clip+'/source8-pilot.js'+(force?'?run='+Date.now():''));}catch{}
    if(state.clip?.id!==clip)return;
    if(window.REVIEW_SOURCE8?.[clip]?.summary?.sourceIndexSha256){
      let digest=null;
      try{
        const response=await fetch('viewer/computed/'+clip+'/manifest-30hz.json',{cache:'no-store'});
        if(response.ok)digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await response.arrayBuffer())),x=>x.toString(16).padStart(2,'0')).join('');
      }catch{}
      if(state.clip?.id!==clip)return;
      state.source8IndexHash=digest;
    }
    if(force){renderMethodControls();renderCards();paintFrame();}
  }
  function currentMethods(){return {...(state.bundle?.methods||{}),...(learningBundle()?.methods||{}),...(cleanSceneBundle()?.methods||{}),...(physicsBundle()?.methods||{})};}
  function computationBusy(){
    return ['queued','running'].includes(state.computeJob?.status)||Object.keys(v7PointerNames).some(id=>v7BusyStages.includes(activeV7Job(id)?.status));
  }
  function supportedRobotTrack(id,track=state.trackId){return id==='robot_topo_emf'?track==='object_v5_posterior':['robot_direction','robot_topo'].includes(id)&&['object_v5_posterior','object_v5_forward'].includes(track);}
  function robotHandSource(id){return id==='robot_topo_emf'?'human_emf':['robot_direction','robot_topo'].includes(id)?'human_sdk':null;}
  function displayOnlyMethod(id){
    const reg=window.EgoWorkflowMethods,group=M.methodGroup(id),node={tracking:'tracking',hand:'skeleton',retarget:'retarget'}[group];
    const row=reg?.entry(node,id);
    return Boolean(row&&(row.mode||'display')==='display');
  }
  // Registered segments: a 02/03 method can be computed when the registry declares its segment runner (batches
  // dispatch by it) and the compute service is connected; its result state comes from the segment data layer.
  function segmentRegistryEntry(id){const node=M.methodGroup(id)==='hand'?'skeleton':M.methodGroup(id)==='tracking'?'tracking':null;return node?window.EgoWorkflowMethods?.entry?.(node,id):null;}
  function canComputeMethod(id){if(displayOnlyMethod(id)||state.clip?.publication&&state.clip.publication.state!=='ready')return false;if(isRegisteredSegment()){const e=segmentRegistryEntry(id);if(e)return Boolean(e.segRunner&&!e.legacy&&window.REVIEW_COMPUTE_API?.baseUrl);}if(touchscale())return Object.values(touchMethods).includes(id)&&Boolean(window.REVIEW_COMPUTE_API?.baseUrl);if(isV7(id)||preparedSourceOnly&&id===source30Methods.tracking)return Boolean(window.REVIEW_SOURCE30_API?.baseUrl&&window.REVIEW_SOURCE30_API?.token&&state.clip&&!state.clip.isAce&&!state.clip.registered_capture);if(source8Ids.includes(id)){const c=window.REVIEW_COMPUTE_API;return Boolean(c?.baseUrl&&c?.token&&state.clip&&!state.clip.isAce&&!state.clip.registered_capture);}const c=window.REVIEW_COMPUTE_API;return (recomputableMethods.includes(id)||id==='object_contact_v6_fused')&&Boolean(c?.baseUrl&&c?.token)&&!state.clip?.isAce&&(!id.startsWith('robot_')||supportedRobotTrack(id)&&robotHandSource(id)===state.handSource)&&(state.targetProfileSaved!=='white_cup_1'||['object_v5_posterior','object_v5_forward'].includes(id));}
  function staleMethodCode(id){const entry=window.REVIEW_SAVED_RESULTS?.[state.clip?.id],source=state.methodSnapshots.get(id)?.resultBundleUrl||state.resultBundleUrl;return entry?.resultBundleUrl===source&&entry?.methodCodeCurrent?.[id]===false;}
  function unavailableReason(id,saved=false){if(isRegisteredSegment()&&segmentResult(id)){
      const r=segmentResult(id),entry=segmentRegistryEntry(id);
      if(r.status==='complete')return '已有与当前 01 交付一致的结果。';
      if(entry?.legacy)return '旧方法，仅旧片段可用。';
      const tail=canComputeMethod(id)?'可在本节点或批量工作流中计算。':entry&&!entry.segRunner?'注册表未声明登记片段执行器（segRunner），暂不能在登记片段上计算。':'本地计算服务未连接。';
      return (r.reason||r.status)+'；'+tail;
    }if(physicsIds().includes(id)){
      const bundle=physicsBundle(),rows=bundle?.frames||[],overlays=rows.map(f=>f.overlays?.[id]).filter(Boolean);
      if(!overlays.some(o=>o.valid===true))return bundle?.methods?.[id]?.unavailableReason||'当前录制有帧缺少可信的手、物体或相机输入，整段未生成物理回放。';
      if(overlays.some(o=>o.motionTargetFidelityPass))return '已缓存整段物理回放；动作目标保真，完整拿放未通过。';
      if(overlays.some(o=>o.physicalPass))return '已缓存整段物理回放；任务修复通过，包含动作改动。';
      return '已缓存整段物理回放；这是动力学诊断，不等同完整拿放成功。';
    }
    if(id==='object_contact_v6_fused')return saved?'同来源离线条件候选。':'点击标题计算；将复用来源一致的v6与全程候选。';
    if(cleanSceneParents[id])return saved?'已保存动作的纯场景显示；不重新求解。':'先计算对应机械手，再等待纯场景渲染。';
    if(learningIds().includes(id))return '本轮已保存产物';
    if(v2DiagnosticIds.includes(id))return '离线诊断候选，只读；不是已验收位姿或训练数据。';
    if(specialMethod(id))return '该方法是本片段已有的专项历史结果，只读；不调用统一计算器，也不是精确真值。';
    if(id.startsWith('robot_')&&robotHandSource(id)!==state.handSource)return id==='robot_topo_emf'?'此方法使用 EMF／FABRIK 派生手型；请在机械手输入中选择该手型。':'此方法使用原始 SDK 手型；请在机械手输入中选择 SDK。';
    if(id==='robot_topo_emf'&&!supportedRobotTrack(id))return 'EMF派生输入目前仅支持v5离线物体轨迹；请在机械手输入中选择v5离线轨迹。';
    if(id.startsWith('robot_')&&!supportedRobotTrack(id))return '所选物体轨迹尚不支持此机械手重算；请选v5离线或v5前向。历史结果仅可查看。';
    if(state.targetProfileSaved==='white_cup_1'&&recomputableMethods.includes(id)&&!['object_v5_posterior','object_v5_forward'].includes(id))return '白杯1当前仅接入v5物体追踪；该方法或机械手碰撞网格尚未接入白杯1，已有结果仍可查看。';
    if(recomputableMethods.includes(id))return canComputeMethod(id)?'当前片段尚未计算此方法；本地计算服务已连接，可按需计算。':'本地计算服务未连接；启动服务后可按需计算。';
    if(id==='human_sdk')return '原始SDK手型直接读取；相机定位仍取决于已有配准，不由该按钮重算。';
    if(id==='object_v5_contact_only')return saved?'该片段保存了旧版仅接触对照，当前新版没有按需计算入口。':'此片段没有仅接触对照；新版尚未接入该独立计算入口，不是缓存故障。';
    if(id.startsWith('object_v3')||id.startsWith('object_v4'))return saved?'旧版对照已有记录可查看；当前新版未开放此方法的按需计算。':'此片段没有该旧版对照；当前新版未开放此方法的按需计算。';
    return saved?'已有记录可查看；当前未开放此方法的按需计算。':'此片段尚无结果；当前未开放此方法的按需计算。';
  }
  const segmentViews=new Map();let segmentResults=null;
  // 2026-12-01 (load time): ONE segment-results request per clip, shared by review.js, the inspector and the 02 layer card
  // (the page asked 11x per load). review.js refreshes it (force) on clip change / after a run and announces it with
  // 'review-segment-results'; every other reader reuses the promise. Static pointer files share the same cache.
  const sharedResults=new Map(),sharedFiles=new Map();
  window.EgoSegmentResults=(clip,{force=false}={})=>{
    if(!clip)return Promise.resolve(null);
    if(force||!sharedResults.has(clip)){
      sharedResults.set(clip,fetch('/api/workflow/segment-results?'+new URLSearchParams({clip}),{cache:'no-store'})
        .then(r=>r.ok?r.json():null).catch(()=>null));
      for(const key of [...sharedFiles.keys()])if(key.startsWith(clip+'/'))sharedFiles.delete(key);
    }
    return sharedResults.get(clip);
  };
  window.addEventListener('object-models-applied',event=>{
    const keys=event.detail.keys;
    for(const key of keys)sharedResults.delete(key);
    if(keys.includes(state.clip?.id))void loadSegmentResults(state.clip);
  });
  window.EgoSegmentFile=(clip,name)=>{
    const key=clip+'/'+name;
    if(!sharedFiles.has(key))sharedFiles.set(key,fetch(new URL('viewer/computed/'+clip+'/'+name,document.baseURI),{cache:'no-store'})
      .then(r=>r.ok?r.json():null).catch(()=>null));
    return sharedFiles.get(key);
  };
  function isRegisteredSegment(clip=state.clip){return Boolean(clip?.segmentRevision&&/^seg-[0-9a-f]{32}$/.test(clip.id||''));}
  async function loadSegmentResults(clip){
    segmentViews.clear();segmentResults=null;renderDeliveryWarnings();
    if(!isRegisteredSegment(clip))return;
    try{
      const results=await window.EgoSegmentResults(clip.id,{force:true});
      if(!results||state.clip?.id!==clip.id)return;
      segmentResults=results;
      // 2026-12-01 (load time): only the methods on screen (selected track + shown cards); others load on demand
      // (ensureSegmentView) when they are shown -- each overlay view is 0.2-3 MB.
      const wanted=new Set([state.trackId,state.handSource,...activeMethodIds()]);
      await Promise.all(segmentResults.methods.filter(m=>wanted.has(m.method)&&viewable(m)).map(m=>fetchSegmentView(clip.id,m.method)));
    }catch{/* Results stay 未计算 when the segment status cannot be read. */}
    if(state.clip?.id===clip.id){renderDeliveryWarnings();renderMethodControls();renderCards();paintFrame();window.dispatchEvent(new CustomEvent('review-segment-results',{detail:{clip:clip.id}}));}
  }
  // 01 delivery warnings (e.g. exo_not_integrated → 「EXO 未接入」), shown above the method toggles; display only.
  function renderDeliveryWarnings(){
    const host=$('methodToggles');if(!host?.parentNode)return;
    let box=document.getElementById('deliveryWarnings');
    if(!box){box=document.createElement('div');box.id='deliveryWarnings';box.className='delivery-warnings';box.style.cssText='color:#b45309;font-size:12px;margin:4px 0;';host.parentNode.insertBefore(box,host);}
    const list=segmentResults?.warnings||[];
    box.replaceChildren(...list.map(w=>{const p=document.createElement('div');p.textContent='⚠ 01 交付：'+(w.message||w.code);p.title=w.code||'';return p;}));
    box.hidden=!list.length;
  }
  const viewable=m=>m&&m.status==='complete'&&(m.outputs.includes('object30')||m.outputs.includes('hand30'));
  const pendingViews=new Map();
  function fetchSegmentView(clipId,method){
    const key=clipId+'|'+method;
    if(!pendingViews.has(key))pendingViews.set(key,(async()=>{
      try{
        const r=await fetch('/api/workflow/segment-view?'+new URLSearchParams({clip:clipId,method}),{cache:'no-store'});
        if(!r.ok||state.clip?.id!==clipId)return false;
        const view=await r.json(),byDevice=new Map(view.frames.map(f=>[String(f.leftDeviceNs),f.overlay]));
        segmentViews.set(method,{...view,byDevice});return true;
      }finally{pendingViews.delete(key);}
    })());
    return pendingViews.get(key);
  }
  // A method shown later (card toggled / track switched): load its overlay view once, then redraw.
  // 2026-12-01 (lag fix): methodFrame / cardTimeline call this once per frame per card while a view is loading; each call
  // used to attach its own redraw, so one view arriving ran renderCards()+paintFrame() thousands of times (10+ s frozen
  // per view). Now one waiter per method, and the redraws of views arriving together coalesce into one.
  const ensuringViews=new Set();let ensureRedraw=null;
  function ensureSegmentView(id){
    if(!isRegisteredSegment()||segmentViews.has(id)||!viewable(segmentResult(id)))return false;
    const clipId=state.clip.id,key=clipId+'|'+id;
    if(ensuringViews.has(key))return true;
    ensuringViews.add(key);
    void fetchSegmentView(clipId,id).then(ok=>{
      ensuringViews.delete(key);
      if(!ok||state.clip?.id!==clipId||ensureRedraw)return;
      ensureRedraw=setTimeout(()=>{ensureRedraw=null;if(state.clip?.id===clipId){renderCards();paintFrame();}},0);
    },()=>ensuringViews.delete(key));
    return true;
  }
  function segmentRows(id){
    const view=segmentViews.get(id);if(!view)return null;
    if(!view.rows)view.rows=state.frames.map(f=>{const o=view.byDevice.get(String(f.cameras?.[0]?.deviceNs));return {...f,overlays:{...(f.overlays||{}),...(o?{[id]:o}:{})}};});
    return view.rows;
  }
  function segmentResult(id){return segmentResults?.methods?.find(m=>m.method===id)||null;}
  function hasSavedMethod(id){if(isRegisteredSegment()&&segmentResult(id))return segmentResult(id).status==='complete';if(touchscale())return state.source?.methods?.[id]?.available===true;if(isV7(id))return Boolean(comparisonV7(id));if(preparedSourceOnly&&id==='object_contact_v6_fused')return comparisonSource30()?.method===id;if(source8Ids.includes(id))return Boolean(source8Bundle()?.frames?.some(f=>f.overlays?.[id]?.valid));if(hand03Ids.includes(id))return Boolean(hand03Bundle()?.frames?.some(f=>f.overlays?.[id]?.valid));if(comparisonSource30()?.method===id)return true;if(id==="object_contact_v6_fused"&&isHistoricalMethod(id))return false;if(physicsIds().includes(id))return Boolean(physicsBundle()?.frames?.some(f=>f.overlays?.[id]?.valid===true));if(cleanSceneParents[id]){const parent=cleanSceneParents[id];return state.frames.some(f=>{const o=methodFrame(parent,f).frame?.overlays?.[parent];return M.savedRetarget(o)&&o.conditionedObjectMethodId===state.trackId;});}if(id==='human_emf'){const snapshot=state.methodSnapshots.get(id),bundle=snapshot?.bundle||state.bundle;return Boolean(bundle?.computedMethodIds?.includes('human_emf')&&!targetRevisionMismatch(id,bundle));}if(learningIds().includes(id))return true;if(v2DiagnosticIds.includes(id))return Boolean(v2DiagnosticBundle()?.methods?.[id]);if(specialMethod(id))return true;if(id==='object_v5_posterior'&&isSync7Special())return false;if(id==='human_sdk'&&state.frames.some(f=>Array.isArray(f.sdkLocalPoints)))return true;const snapshot=state.methodSnapshots.get(id);if(id.startsWith('robot_')){const matched=snapshot?.trackId===state.trackId&&[...snapshot.frames.values()].some(f=>M.savedRetarget(f.overlays?.[id]));return Boolean(matched||state.frames.some(f=>{const o=f.overlays?.[id];return M.savedRetarget(o)&&(o.conditionedObjectMethodId===state.trackId||!o.conditionedObjectMethodId&&state.trackId==='object_historical');}));}return Boolean(snapshot||currentMethods()[id]?.available!==false&&state.frames.some(f=>f.overlays?.[id]?.available));}
  function rememberMethod(id,frames,bundle,job={}){
    if(id==='object_v5_posterior'&&isSync7Special())return; // v11 has its own historical method ID.
    if(id==='robot_topo_emf'?!frames.some(f=>M.savedRetarget(f.overlays?.[id])&&f.overlays[id].conditionedObjectMethodId===state.trackId):!frames.some(f=>f.overlays?.[id]?.available))return;
    state.methodSnapshots.set(id,{meta:{...(bundle?.methods?.[id]||methodInfo(id))},bundle,jobId:job.id||'saved',resultBundleUrl:state.resultBundleUrl,resultTrackingMethodId:bundle?.trackingMethodId||null,
      trackId:frames.find(f=>f.overlays?.[id]?.conditionedObjectMethodId)?.overlays[id].conditionedObjectMethodId||state.trackId,
      frames:new Map(frames.map(f=>[String(f.cameras?.[0]?.deviceNs),f]))});
  }
  function targetDependent(id){return id.startsWith('object_')||id.startsWith('robot_');}
  function currentTargetRevision(){
    const saved=state.publishedTarget?.clip===state.clip?.id?state.publishedTarget:null;
    return state.targetPreview?.targetRevision||saved?.revision||state.bundle?.targetRevision||'default';
  }
  async function readPublishedTarget(clip){
    if(typeof clip!=='string'||!/^[a-z][a-z0-9_-]{0,47}$/.test(clip))return null;
    const get=async part=>{
      const response=await fetch(new URL('viewer/targets/'+clip+'/'+part,document.baseURI),{cache:'no-store'});
      return response.ok?response.json():null;
    };
    const pointer=await get('current.json'),revision=pointer?.revision;
    if(pointer?.clip!==clip||typeof revision!=='string'||!/^[a-f0-9]{16}$/.test(revision))return null;
    const local='selections/'+revision+'.json';
    if(!String(pointer.specPath||'').replaceAll('\\','/').endsWith('/targets/'+clip+'/'+local))return null;
    const selected=await get(local);
    return selected?.schema==='recorded-target-seed-v1'&&selected.clip===clip&&selected.revision===revision?selected:null;
  }
  function targetRevisionMismatch(id,bundle){return targetDependent(id)&&(bundle?.targetRevision||'default')!==currentTargetRevision();}
  function staleTargetMethod(id){const snapshot=state.methodSnapshots.get(id);return targetRevisionMismatch(id,snapshot?.bundle||state.bundle||state.source);}
  function objectMatchesSavedRobot(robot,object){
    const pose=robot?.objectPoseReference||robot?.objectPosesReference?.[0],c=object?.center_reference_m,a=object?.axis_reference;
    if(!object?.valid||!Array.isArray(object.cupLines2d)||!Array.isArray(pose)||pose.length!==7||!Array.isArray(c)||c.length!==3||!Array.isArray(a)||a.length!==3||![...pose,...c,...a].every(Number.isFinite))return false;
    if(Math.hypot(...c.map((x,i)=>x-pose[i]))>1e-4)return false;
    const [w,x,y,z]=pose.slice(3),qnorm=Math.hypot(w,x,y,z),anorm=Math.hypot(...a);if(qnorm<1e-8||anorm<1e-8)return false;
    const [qw,qx,qy,qz]=[w,x,y,z].map(v=>v/qnorm),axis=[2*(qx*qz+qw*qy),2*(qy*qz-qw*qx),1-2*(qx*qx+qy*qy)];
    return axis.reduce((sum,v,i)=>sum+v*a[i]/anorm,0)>.999;
  }
  function methodFrame(id,current){
    if(isRegisteredSegment()&&!segmentViews.has(id))ensureSegmentView(id);
    if(isRegisteredSegment()&&segmentViews.has(id)){
      const rows=segmentRows(id),i=state.frames.indexOf(current);
      return {frame:(i>=0?rows[i]:null)||current,bundle:state.source};
    }
    if(touchscale()&&Object.values(touchMethods).includes(id)){
      const result=current.recordedPerception?.[id];
      const pixels=points=>points?.map(([x,y])=>[x*.75,y*.75]);
      const overlay=result?.valid?{available:true,valid:true,status:'当前曝光估计',
        cupLines2d:result.previewLines?.map(pixels),handPoints2d:pixels(result.handPoints2d),
        handEdges:result.handEdges}:null;
      return {frame:{...current,overlays:overlay?{[id]:overlay}:{}},bundle:state.source};
    }
    // 03 clean hand is computed from the same 30 Hz hand exposures, so it is
    // matched by camera exposure in both the 30 Hz view and the legacy view.
    if(hand03Ids.includes(id)){
      const clean=hand03Bundle(),device=current.cameras?.[0]?.deviceNs,row=clean&&device!=null?hand03Row(clean,device,M.frameTime(current)):null;
      const o=row?.overlays?.[id],overlay=o?{...o,status:'03 清洗手型 · '+(o.kindLabel||o.kind)}:
        {available:true,valid:false,status:clean?'该曝光不在 03 清洗手型结果范围内':'该片段尚无 03 清洗手型结果'};
      return {frame:{...current,overlays:{...current.overlays,[id]:overlay}},bundle:hand03Source()||activeSource30()?.bundle||state.bundle||state.source};
    }
    const high=activeSource30();
    if(high?.frames.has(current)){
      if(id===high.method)return {frame:current,bundle:high.bundle};
      // The raw SDK record is an input carried unchanged in every 03 exposure bundle.
      if(id==='human_sdk'&&current.overlays?.[id])return {frame:current,bundle:high.bundle};
      // Other methods keep their own result version and are shown only for
      // a genuinely matching exposure, never from the high-rate bundle.
      const legacy=state.frames[M.frameAtTime(state.frames,M.frameTime(current)+1e-7)];
      if(legacy&&current.cameras?.[0]?.deviceNs!=null&&
         String(legacy.cameras?.[0]?.deviceNs)===String(current.cameras[0].deviceNs)&&
         Math.abs(M.frameTime(legacy)-M.frameTime(current))<1e-6)return methodFrame(id,legacy);
      return {frame:{...current,sdkLocalPoints:null,overlays:{}},bundle:high.bundle};
    }
    if(source8Ids.includes(id)){
      const pilot=source8Bundle(),row=pilot?.frames?.find(f=>f.deviceNs===String(current.cameras?.[0]?.deviceNs)
        &&Math.abs(f.time_s-M.frameTime(current))<1e-6);
      return {frame:{...current,overlays:{...current.overlays,[id]:row?.overlays?.[id]||
        {available:true,valid:false,status:'该真实曝光没有 8 Hz 对照结果'}}},bundle:state.bundle||state.source};
    }
    if(id==='object_contact_v6_fused'&&isHistoricalMethod(id))return {frame:{...current,overlays:{...current.overlays,[id]:{available:true,valid:false,status:'当前版本待计算',note:'历史版本保留；当前版本需要重新计算。'}}},bundle:state.bundle||state.source};
    if(cleanSceneParents[id]){
      const d=cleanSceneBundle(),parent=cleanSceneParents[id],base=methodFrame(parent,current),baseOverlay=base.frame?.overlays?.[parent];
      const deviceNs=current.cameras?.[0]?.deviceNs;
      const frame=deviceNs==null?null:d?.frames?.find(f=>f.cameras?.[0]?.deviceNs!=null&&String(f.cameras[0].deviceNs)===String(deviceNs)&&Math.abs(M.frameTime(f)-M.frameTime(current))<1e-6);
      const overlay=frame?.overlays?.[id],track=baseOverlay?.conditionedObjectMethodId;
      const matches=Boolean(frame&&overlay?.valid&&overlay.backgroundUrl&&M.savedRetarget(baseOverlay)&&track===state.trackId&&overlay.conditionedObjectMethodId===track&&(!overlay.sourceMethodId||overlay.sourceMethodId===parent));
      if(matches)return {frame:{...base.frame,...frame,overlays:{...base.frame.overlays,[id]:overlay}},bundle:d};
      if(M.savedRetarget(baseOverlay)&&track===state.trackId&&Array.isArray(baseOverlay.robotPoints2d)&&Array.isArray(baseOverlay.robotEdges)){
        const object=base.frame.overlays?.[track],objectKnown=objectMatchesSavedRobot(baseOverlay,object),plane=base.frame.context?.supportLines2d;
        const wire={available:true,valid:true,wireframe:true,status:'线框 · 非实体网格',conditionedObjectMethodId:track,
                    robotPoints2d:baseOverlay.robotPoints2d,robotEdges:baseOverlay.robotEdges,
                    cupLines2d:objectKnown?object.cupLines2d:[],supportLines2d:Array.isArray(plane)?plane:[],objectKnown};
        return {frame:{...base.frame,overlays:{...base.frame.overlays,[id]:wire}},bundle:base.bundle};
      }
      return {frame:{...current,overlays:{...current.overlays,[id]:{available:true,valid:false,status:'先计算对应机械手或等待纯场景渲染'}}},bundle:state.bundle||state.source};
    }
    if(physicsIds().includes(id)){
      const b=physicsBundle(),f=b.frames.find(row=>String(row.cameras?.[0]?.deviceNs)===String(current.cameras?.[0]?.deviceNs)&&Math.abs(M.frameTime(row)-M.frameTime(current))<1e-6);
      return {frame:f?{...current,overlays:{...current.overlays,[id]:f.overlays[id]}}:{...current,overlays:{[id]:{valid:false,status:'物理结果来源不匹配'}}},bundle:b};
    }
    if(learningIds().includes(id)){
      const b=learningBundle(),f=b.frames.find(row=>String(row.cameras?.[0]?.deviceNs)===String(current.cameras?.[0]?.deviceNs)&&Math.abs(M.frameTime(row)-M.frameTime(current))<1e-6);
      const targetChanged=!state.clip.isAce&&b.targetRevision!==currentTargetRevision();
      return {frame:f&&!targetChanged?f:{...current,overlays:{[id]:{available:true,valid:false,status:targetChanged?'目标已改变，导出包对应旧目标':'该帧未包含在本轮导出中'}}},bundle:f&&!targetChanged?b:state.bundle||state.source};
    }
    if(v2DiagnosticIds.includes(id)){
      const d=v2DiagnosticBundle(),index=M.frameAtTime(d?.frames||[],M.frameTime(current)+1e-7),frame=d?.frames?.[index],src=current.cameras?.[0]?.deviceNs,dev=frame?.cameras?.[0]?.deviceNs;
      if(!d||!frame||frame.frame_index!==index||src===undefined||dev===undefined||String(src)!==String(dev)||Math.abs(M.frameTime(frame)-M.frameTime(current))>=1e-6||!frame.overlays?.[id])
        return {frame:{...current,overlays:{...current.overlays,[id]:{available:true,valid:false,status:'来源或时间不匹配',note:'诊断结果不与其他片段、目标或时刻混用。'}}},bundle:state.bundle};
      return {frame:{...current,...frame,context:current.context,overlays:{...current.overlays,[id]:frame.overlays[id]}},bundle:state.bundle};
    }
    const historical=specialMethod(id);
    if(historical){
      const frame=historical.bundle.frames.find(f=>String(f.cameras?.[0]?.deviceNs)===String(current.cameras?.[0]?.deviceNs)&&Math.abs(M.frameTime(f)-M.frameTime(current))<1e-6);
      const overlay=frame?.overlays?.[historical.sourceId];
      if(!frame||!overlay||targetRevisionMismatch(id,historical.bundle))return {frame:{...current,overlays:{...current.overlays,[id]:{available:true,valid:false,status:'无当前目标对应的历史帧',note:'专项历史结果保留，不复制其他来源帧。'}}},bundle:historical.bundle};
      return {frame:{...frame,overlays:{...frame.overlays,[id]:overlay}},bundle:historical.bundle};
    }
    if(id==='object_v5_posterior'&&isSync7Special())return {frame:{...current,overlays:{...current.overlays,[id]:{available:true,valid:false,status:'统一方法尚未计算',note:'sync-7的v11是独立专项历史结果；点击此标题可计算统一方法。'}}},bundle:state.bundle};
    const saved=state.methodSnapshots.get(id);
    const candidate=saved&&!(id.startsWith('robot_')&&saved.trackId!==state.trackId)?saved:null;
    const bundle=candidate?.bundle||state.bundle||state.source;
    let frame=candidate?candidate.frames.get(String(current.cameras?.[0]?.deviceNs)):current;
    if(!frame||Math.abs(M.frameTime(frame)-M.frameTime(current))>=1e-6)frame={...current,overlays:{}};
    if(targetRevisionMismatch(id,bundle))frame={...current,overlays:{...current.overlays,[id]:{available:true,valid:false,status:'旧目标结果，不用于当前目标',note:'旧目标结果保留，但不作为当前目标的结果；请对当前目标重新计算。'}}};
    return {frame,bundle};
  }
  function isSync7Special(resultBundleUrl=state.resultBundleUrl){return state.clip?.id==='sync-7'&&/(?:^|\/)sync7-offline-joint-v11\/v5\.js(?:[?#]|$)/.test(resultBundleUrl||'');}
  function isUnverifiedSavedTracking(snapshot=null){const resultUrl=snapshot?snapshot.resultBundleUrl:state.resultBundleUrl;const algorithm=snapshot?snapshot.resultTrackingMethodId:state.bundle?.trackingMethodId;return Boolean(resultUrl&&!['shared-contact-visual-v1','shared-contact-visual-profile-v2'].includes(algorithm));}
  // Testing methods discovered under viewer/workflow-methods/testing (not registered) join the 02/03 lists.
  function discoveredIds(){const r=window.EgoWorkflowMethods;return ['tracking','skeleton'].flatMap(n=>(r?.methods?.(n)||[]).filter(([,m])=>m.discovered).map(([id])=>id));}
  function registryInfo(id){const r=window.EgoWorkflowMethods,m=r?.entry?.('tracking',id)||r?.entry?.('skeleton',id);return m?{label:m.label+(m.discovered?' · 测试目录':''),color:'#b4c6dc',note:m.note||''}:{label:id,color:'#b4c6dc',note:''};}
  function methodInfo(id){const snapshot=state.methodSnapshots.get(id),meta=id==="object_contact_v6_fused"&&isHistoricalMethod(id)?{}:(snapshot?.meta||currentMethods()[id]||{}),info={...(M.definitions[id]||registryInfo(id)),...meta,label:meta.displayLabel||M.definitions[id]?.label||meta.label||registryInfo(id).label,group:M.methodGroup(id)};if((id.startsWith('object_generic_')||['human_sdk','human_emf','robot_topo_emf','object_v5_forward'].includes(id))&&M.definitions[id]){info.label=M.definitions[id].label;info.note=M.definitions[id].note;}if(id==='object_historical'&&meta.status==='prepared_candidate'){info.label=meta.displayLabel||'预处理几何初值（非历史真值）';info.note='当前画面生成的几何初始化候选，不是既有历史轨迹或独立真值';}if(id==='object_v5_posterior'&&isSync7Special(snapshot?.resultBundleUrl||state.resultBundleUrl)){info.label='统一 v5 · 视触追踪（尚未计算）';info.note='sync-7的v11专项结果另列；该统一方法需按标题单独计算。';}else if(id==='object_v5_posterior'&&isUnverifiedSavedTracking(snapshot)){info.label='历史追踪候选 · 算法版本未核验';info.note='此保存结果缺少统一算法版本标识，不能当作 shared-contact-visual-v1；可点击标题按当前方法重算，保留历史结果。';}else if(id==='object_v5_posterior'&&(snapshot?.resultTrackingMethodId||state.bundle?.trackingMethodId)==='shared-contact-visual-profile-v2'){const g=meta.fixedDimensionsMeters||{};info.label=`v5 物体追踪 · ${g.object_id||'对象模型未知'}`;info.note=`物体模型 ${g.object_id||'未知'}：口径 ${M.fmt(Number(g.rim_diameter_m)*1000,0)} / 底径 ${M.fmt(Number(g.bottom_diameter_m)*1000,0)} / 高 ${M.fmt(Number(g.height_m)*1000,0)} mm；目标身份未独立验证。`;}if(id==='object_contact_v6_fused'){info.note=M.definitions[id].note;const maxima={'sync-6':'57.8','normal-8':'58.8','sync-8':'57.4'};if((state.resultBundleUrl||'').includes('/v6-fusion-candidate-gated-20261028/')&&maxima[state.clip?.id])info.note+=` 相邻帧最大位移${maxima[state.clip.id]}mm，需核查，不代表真实误差。`;if(state.clip?.id==='sync-8')info.note+=' sync-8目标为自动关联候选，身份未经独立确认。';}return info;}
  function isHistoricalMethod(id){const m=state.methodSnapshots.get(id)?.meta||currentMethods()[id]||{};return m.archived===true||m.isArchived===true||m.status==='saved_prior_version'||m.lifecycle==='archived'||M.definitions[id]?.archived===true||id.startsWith('object_saved_');}
  // Historical/duplicate computations stay on disk and on the historical
  // review page; do not offer them as independent current calculations.
  const hiddenLegacyTrackingMethods=new Set(['object_generic_contact_motion']);
  const historyOnlyMethods=new Set(['object_v3','object_v4_contact_tag','object_v4_contact_proxy','object_v4_blind_tag','object_v4_static','object_v5_contact_only','object_historical']);
  function methodIds(){if(touchscale())return Object.values(touchMethods);if(state.clip?.isAce)return learningIds();const clipId=state.clip?.id;const special=Object.keys(specialSources[clipId]||{}).filter(id=>specialMethod(id));const diagnostic=v2DiagnosticBundle()?v2DiagnosticIds:[];const all=[...learningIds(),...M.order,...source8Ids,...hand03Ids,...discoveredIds(),...tracking30Ids,...special,...diagnostic,...Object.keys(currentMethods()),...state.methodSnapshots.keys()];return [...new Set(all)].filter(id=>(!preparedSourceOnly||M.methodGroup(id)!=='tracking'||tracking30Ids.has(id))&&!removedMethods.has(id)&&!hiddenLegacyTrackingMethods.has(id)&&!historyOnlyMethods.has(id)&&!window.EgoWorkflowMethods?.hidden?.(id)&&(id==='object_contact_v6_fused'||!isHistoricalMethod(id)));}
  const comparisonMethodIds=()=>methodIds().filter(id=>id!=='human_sdk'&&!isPrerequisiteId(id)&&registryListed(id));   // prerequisites are never comparison toggles
  // Registered seg- segments (2026-11-30): the 02 / 03 method lists come from the registry only; an id the page knows
  // from older code (v6 / V7 / S1 / S2 / S12 data loaders) but the registry does not list (or hides) is not offered,
  // warned once. Other clips keep their own method lists.
  // 02 default on registered segments: registry segmentDefaults.tracking, else the first published selectable 02 method
  // (registry order) with a current result, else the first published selectable one.
  function registryDefaultTrack(){
    const registry=window.EgoWorkflowMethods;if(!registry?.catalog)return null;
    const named=registry.defaults?.('tracking')||[];if(named.length)return named[0];
    const rows=(registry.methods('tracking')||[]).filter(([,row])=>row.channel==='published'&&!row.hidden&&registry.kind('tracking',row)==='selectable'&&(row.outputs||[]).includes('object30'));
    return (rows.find(([id])=>segmentResult(id)?.status==='complete')||rows[0]||[null])[0];
  }
  function registryListed(id){
    const registry=window.EgoWorkflowMethods,node={tracking:'tracking',hand:'skeleton'}[M.methodGroup(id)];
    if(!node||!registry?.catalog||!isRegisteredSegment())return true;
    const row=registry.entry(node,id);
    if(row&&!row.hidden)return true;
    const warned=registryListed.warned||(registryListed.warned=new Set());
    if(!row&&!warned.has(id)){warned.add(id);console.warn('方法未在注册表登记，面板不列出：'+id);}
    return false;
  }
  function activeMethodIds(){return comparisonMethodIds().filter(id=>state.selected.has(id)&&(state.group==='all'||methodInfo(id).group===state.group)).sort((a,b)=>M.methodGroups.findIndex(g=>g.id===M.methodGroup(a))-M.methodGroups.findIndex(g=>g.id===M.methodGroup(b)));}
  function restoreMethodSelection(){
    state.selected=new Set(methodIds().filter(id=>M.methodVisible(methodVisibility,id,currentMethods()[id])));
    // A physical bundle is read-only evidence, not a new automatic solve.  It
    // is shown once by default so every recording exposes its cached status.
    if(physicsIds().includes('physics_window_r0')&&!Object.prototype.hasOwnProperty.call(methodVisibility.methods,'physics_window_r0'))state.selected.add('physics_window_r0');
  }
  function saveMethodVisibility(){try{window.localStorage.setItem(M.methodVisibilityStorageKey,JSON.stringify(methodVisibility));}catch{/* Selection still survives clip switches when persistent storage is unavailable. */}}
  function setMethodVisible(id,visible){methodVisibility.methods[id]=Boolean(visible);saveMethodVisibility();restoreMethodSelection();renderCards();paintFrame();}
  function setAllMethodsVisible(visible){
    if(visible){methodVisibility.showNewCore=false;for(const id of methodIds())methodVisibility.methods[id]=true;}
    else methodVisibility={version:1,showNewCore:false,methods:{}};
    saveMethodVisibility();restoreMethodSelection();renderMethodControls();renderCards();paintFrame();
  }

  function retargetTrackLabel(id){return robotTrackMethods.includes(id)?M.definitions[id].label:(currentMethods()[id]?methodInfo(id).label:(M.definitions[id]?.label||state.retarget?.tracks?.[id]?.label||id));}
  const robotTrackMethods=['object_v5_posterior','object_v5_forward'];
  const unsupportedRobotTrackMethods=['object_generic_contact_motion'];
  function trackIds(){const physical=window.REVIEW_PHYSICS?.[state.clip?.id];const currentPhysical=physical?.sourceBundleUrl===state.resultBundleUrl&&physical?.sourceHand===state.handSource?[physical.sourceTrack]:[];return [...new Set([...(state.retarget?Object.keys(state.retarget.tracks||{}):['object_historical']),...robotTrackMethods,...unsupportedRobotTrackMethods,'object_contact_v6_fused',...currentPhysical])].filter(id=>id&&!removedMethods.has(id));}
  function hasTrackSource(id){if(id==='object_contact_v6_fused'&&isHistoricalMethod(id))return false;const snapshot=state.methodSnapshots.get(id);const frames=snapshot?[...snapshot.frames.values()]:state.baseFrames;return frames.some(f=>f.overlays?.[id]?.valid===true)&&!(id==='object_v5_posterior'&&isUnverifiedSavedTracking(snapshot));}
  function renderRetargetControls(){
    const controls=$('retargetControls');if(!controls)return;
    controls.hidden=Boolean(state.clip?.isAce||!state.baseFrames.length);
    if(controls.hidden)return;
    $('retargetHand').value=state.handSource;$('retargetHand').disabled=state.targetSaving||computationBusy();
    const both=$('computeBothHands');if(both){both.disabled=state.trackId==='object_v5_forward';both.title=both.disabled?'前向轨迹请分别点击两个机械手标题，或使用批量任务。':'同时计算方向法与Topo';}
    $('retargetTrack').replaceChildren();
    const ids=trackIds().sort((a,b)=>a==='object_v5_posterior'?-1:b==='object_v5_posterior'?1:M.order.indexOf(a)-M.order.indexOf(b));
    for(const id of ids){const option=document.createElement('option');option.value=id;const track=state.retarget?.tracks?.[id];const unsupported=id==='object_contact_v6'||unsupportedRobotTrackMethods.includes(id)&&!track;option.disabled=unsupported;option.title=unsupported?(id==='object_contact_v6'?'v6 物体轨迹尚未接入机械手重定向。':'完整3D求解轨迹尚未保存及核验，暂不支持机械手重定向'):'';const source=(robotTrackMethods.includes(id)||id==="object_contact_v6_fused")?(hasTrackSource(id)?' · 物体结果已保存':' · 物体轨迹待计算'):unsupported?(id==='object_contact_v6'?' · 尚未接入机械手':' · 完整3D轨迹待核验'):' · 历史结果只读';option.textContent=retargetTrackLabel(id)+source+(track?.status==='failed'?' · 求解失败':'');$('retargetTrack').appendChild(option);}
    $('retargetTrack').value=state.trackId;
    const selected=state.retarget?.tracks?.[state.trackId];
    const count=id=>(selected?.frames||[]).filter(row=>M.savedRetarget(row.overlays?.[id])).length;
    const supported=robotTrackMethods.includes(state.trackId),source=hasTrackSource(state.trackId);
    $('retargetTrackStatus').textContent=selected?`所选轨迹的已有动作：方向法 ${count('robot_direction')} / ${state.baseFrames.length} 帧，Topo ${count('robot_topo')} / ${state.baseFrames.length} 帧。`:'所选轨迹尚无已保存机械手动作。';
    if(state.retargetError?.trackId===state.trackId)$('retargetTrackStatus').textContent='所选轨迹与来源帧时间不匹配，机械手结果已停用。';
    else $('retargetTrackStatus').textContent+=state.trackId==='object_contact_v6_fused'?' V6重定向通过04节点的一键计算入口执行。':supported?(state.trackId==='object_v5_forward'&&!source?' 前向轨迹尚未就绪，请先计算该物体方法；当前仅支持默认目标与白杯2。':' 点击机械手标题将使用所选轨迹计算；来源不合格时会提示缺少输入。'):' 历史轨迹只读，不用于新重算。';
    $('retargetTrackStatus').textContent+=state.handSource==='human_sdk'?' 真人输入：原始SDK；可计算方向法或Topo。':state.trackId==='object_v5_forward'?' 真人输入：EMF／FABRIK；前向轨迹尚未接入该手型。':' 真人输入：EMF／FABRIK；Topo支持V5离线和V6工作流。';
    if(state.clip.id==='normal-1'&&state.frames[0]?.overlays?.robot_direction?.sourceDiagnosticsPath?.includes('normal1-v5-paired-20261027'))$('retargetTrackStatus').textContent+=' 两法使用相同腕输入和旋转约束，腕平移分别优化：平均差13.12毫米，最大50.22毫米。';
  }
  function selectRetargetTrack(id,{initial=false}={}){
    if(!trackIds().includes(id))return;
    if(id==='object_contact_v6'||unsupportedRobotTrackMethods.includes(id)&&!state.retarget?.tracks?.[id])return;
    const selected=id==='object_contact_v6_fused'&&isHistoricalMethod(id)?null:state.retarget?.tracks?.[id];state.trackId=id;
    if(!initial)for(const mid of [...state.methodSnapshots.keys()])if(mid.startsWith('robot_'))state.methodSnapshots.delete(mid);
    state.retargetError=null;
    const unavailable=()=>state.baseFrames.map(frame=>{const overlays={...frame.overlays};for(const key of ['robot_direction','robot_topo','robot_topo_emf'])overlays[key]={available:true,valid:false,status:'not_solved_source_pose_unknown',conditionedObjectMethodId:id};return {...frame,overlays};});
    try{state.frames=selected?M.retargetFrames(state.baseFrames,selected,id,state.retarget.assetBaseUrl):id==='object_historical'?state.baseFrames:unavailable();}
    catch(error){state.retargetError={trackId:id,message:String(error?.message||error)};state.frames=unavailable();}
    renderRetargetControls();renderMethodControls();renderCards();renderVideos();renderDetails();renderCompute();
    if(!initial){pause();paintFrame();try{const params=new URLSearchParams(location.search);params.set('clip',state.clip.id);params.set('track',id);params.set('frame',String(state.frame));history.replaceState(null,'',location.pathname+'?'+params.toString());}catch{}}
  }
  async function computeRequest(path,options={}){
    const config=window.REVIEW_COMPUTE_API;
    if(!config?.baseUrl||!config.token)throw new Error('本地计算服务尚未配置');
    const response=await fetch(config.baseUrl+path,{...options,headers:{'Content-Type':'application/json','Authorization':'Bearer '+config.token,...options.headers}});
    const data=await response.json();
    if(!response.ok)throw new Error(data.message||data.error||'本地计算请求失败');
    return data;
  }
  let targetPoseDraft=null,targetGesture=null,targetView={scale:1,x:0,y:0},targetLoadedImage=null;
  const poseTools=()=>window.EgoTargetPose;
  const displayedTargetPose=()=>targetPoseDraft||poseTools()?.initial(state.targetPreview);
  const targetBusy=()=>state.targetSaving||computationBusy();
  const targetWritable=()=>targetEditable()&&targetLoadedImage===state.targetPreview.imageUrl&&!state.targetPreview.localFallback&&!targetBusy();
  function previewPoseCandidate(frame,overlay){
    const camera=frame?.cameraPose;
    return camera?.valid&&overlay?.center_reference_m?{
      centerReference:overlay.center_reference_m,axisReference:overlay.axis_reference,
      rotationReference:overlay.rotation_reference,cameraRotation:camera.R,cameraTranslation:camera.t
    }:null;
  }
  function localTargetPreview(frameIndex=0,frame=state.frames[frameIndex]){
    const camera=frame?.cameras?.[0];
    // Only virtual pixels share the model projection.
    if(!frame||!camera?.virtualUrl)return null;
    const ids=[pipelinePreview?.method,state.trackId,'object_v5_posterior','object_historical'];
    const candidate=ids.map(id=>frame.overlays?.[id]).find(o=>M.finitePoint(o?.center2d));
    return {clip:state.clip.id,frameIndex,time_s:M.frameTime(frame),eye:0,viewpointSpace:'cam0_virtual120',
      width:960,height:540,imageUrl:cameraUrl(camera,true),sourceDeviceNs:camera.deviceNs,
      point:candidate?.center2d||null,poseCandidate:previewPoseCandidate(frame,candidate),localFallback:true};
  }
  function targetEditable(){return Boolean(state.targetPreview?.imageUrl&&state.targetPreview.viewpointSpace==='cam0_virtual120'&&state.targetPreview.width===960&&state.targetPreview.height===540&&!state.clip?.isAce);}
  function renderTargetModel(){
    const select=$('targetObjectModel'),status=$('targetModelStatus');if(!select||!status)return;
    select.value=state.targetProfileDraft;select.disabled=targetBusy();
    status.textContent=state.targetProfileDraft!==state.targetProfileSaved?'模型已更换，尚未保存。':'';
    const pose=displayedTargetPose(),tools=poseTools();
    const point=pose&&tools?.project(pose.translationM);
    const fields=$('targetPoseFields');
    if(fields)for(const input of fields.querySelectorAll('input')){
      input.disabled=!pose||!targetWritable();
      if(input!==document.activeElement){
        const axis=Number(input.dataset.axis),rotation=input.dataset.posePart==='rotationDeg';
        input.value=pose?(rotation?pose.rotationDeg[axis]:pose.translationM[axis]*1000).toFixed(1):'';
      }
    }
    const save=$('targetSavePose');
    if(save)save.disabled=!hasTargetApi()||!targetWritable()||!tools?.validPose(pose)||!point||
        !tools.inside(point)||(!targetPoseDraft&&state.targetProfileDraft===state.targetProfileSaved&&Boolean(state.targetPreview?.targetPose));
    if($('targetResetPose'))$('targetResetPose').disabled=targetBusy()||(!targetPoseDraft&&state.targetProfileDraft===state.targetProfileSaved);
    if($('targetZoomReset'))$('targetZoomReset').disabled=targetView.scale===1;
    if($('targetZoomValue'))$('targetZoomValue').textContent=Math.round(targetView.scale*100)+'%';
  }
  function chooseTargetModel(){
    const next=$('targetObjectModel').value;
    if(!['white_cup_1','white_cup_2'].includes(next)||targetBusy()){renderTargetModel();return;}
    state.targetProfileDraft=next;state.targetProfileEditEpoch++;paintTarget();
  }
  function unsavedTargetModel(){
    if(state.targetProfileDraft===state.targetProfileSaved&&!targetPoseDraft)return false;
    const text='请先在交互目标中保存或重置当前位姿。';
    $('targetStatus').textContent=text;
    setNotice(text,'warn');return true;
  }
  async function paintTarget(){
    const panel=$('targetEditor'),canvas=$('targetCanvas');if(!panel||!canvas)return;
    panel.hidden=Boolean(state.clip?.isAce);if(panel.hidden)return;
    renderTargetModel();
    const p=state.targetPreview,token=++state.targetPaintToken,ctx=canvas.getContext('2d');
    if(!p?.imageUrl){
      ctx.setTransform(1,0,0,1,0,0);ctx.fillStyle='#0b121b';ctx.fillRect(0,0,960,540);
      ctx.fillStyle='#aabace';ctx.textAlign='center';ctx.font='22px system-ui';ctx.fillText('等待目标预览画面',480,270);
      $('targetFrameLabel').textContent='';$('targetPointSource').textContent='';return;
    }
    const image=await loadImage(url(p.imageUrl));if(token!==state.targetPaintToken)return;
    if(targetLoadedImage!==(image?p.imageUrl:null)){
      targetLoadedImage=image?p.imageUrl:null;renderTargetModel();
    }
    ctx.setTransform(1,0,0,1,0,0);ctx.fillStyle='#0b121b';ctx.fillRect(0,0,960,540);
    const {scale,x,y}=targetView;
    ctx.setTransform(scale,0,0,scale,x,y);
    if(image)ctx.drawImage(image,0,0,960,540);
    const tools=poseTools(),pose=displayedTargetPose(),model=tools?.geometry(state.targetProfileDraft);
    if(image&&pose&&model)tools.paintModel(ctx,model,pose,scale);
    ctx.setTransform(1,0,0,1,0,0);
    $('targetFrameLabel').textContent=M.fmt(p.time_s)+' s · CAM0';
    $('targetPointSource').textContent=!model?'未加载所选模型':[
      model.isSTL?'STL 网格':'尺寸模型',
      targetPoseDraft?'未保存位姿':p.targetPose?'已保存位姿':pose?'初始估计':'待放置'
    ].join(' · ');
    if(!image){
      ctx.fillStyle='#aabace';ctx.textAlign='center';ctx.font='20px system-ui';
      ctx.fillText('当前曝光的画面无法加载',480,270);
    }
    canvas.dataset.dragging=String(state.targetDragging);
    canvas.dataset.modelProjected=String(Boolean(image&&pose&&model));
  }
  function hasTargetApi(){const c=window.REVIEW_COMPUTE_API;return Boolean(c?.baseUrl&&c?.token&&c?.targetEditing);}
  async function loadTargetPreview(frameIndex=0,frame=null){
    if(!state.clip?.id)return;
    const token=state.loadToken,request=++state.targetPreviewToken,profileEdit=state.targetProfileEditEpoch;
    targetPoseDraft=null;targetGesture=null;targetView={scale:1,x:0,y:0};targetLoadedImage=null;
    state.targetDraft=null;state.targetPreview=localTargetPreview(frameIndex,frame||state.frames[frameIndex]);state.targetDragging=false;
    $('targetStatus').textContent=hasTargetApi()?'正在读取目标预览…':state.targetPreview?'本地目标服务未连接，当前可预览。':'等待本地服务生成预览。';paintTarget();
    if(state.clip.isAce)return;
    const clip=state.clip.id;
    const restorePublished=async()=>{
      let saved;
      try{saved=await readPublishedTarget(clip);}catch{return false;}
      if(!saved||token!==state.loadToken||request!==state.targetPreviewToken)return false;
      state.publishedTarget={clip,revision:saved.revision};
      if(saved.objectProfileId){
        state.targetProfileSaved=saved.objectProfileId;
        if(profileEdit===state.targetProfileEditEpoch)state.targetProfileDraft=saved.objectProfileId;
      }
      renderMethodControls();renderCards();paintTarget();paintFrame();
      window.dispatchEvent?.(new CustomEvent('review-target-ready',{detail:{clip}}));
      return true;
    };
    if(!hasTargetApi()){await restorePublished();return;}
    try{
      const query=new URLSearchParams({clip:state.clip.id,frameIndex:String(frameIndex)});
      const camera=frame?.cameras?.[0];
      if(camera?.deviceNs!=null)query.set('sourceDeviceNs',String(camera.deviceNs));
      const read=()=>computeRequest('/api/target-preview?'+query);
      let data=await read();
      if(token!==state.loadToken||request!==state.targetPreviewToken)return;
      if(!frame&&data.savedTargetDeviceNs&&String(data.savedTargetDeviceNs)!==String(data.sourceDeviceNs)){
        query.set('sourceDeviceNs',String(data.savedTargetDeviceNs));data=await read();
      }
      if(token!==state.loadToken||request!==state.targetPreviewToken)return;
      if(data.clip!==state.clip.id||data.eye!==0||data.viewpointSpace!=='cam0_virtual120'||data.width!==960||data.height!==540||
          !Number.isInteger(data.frameIndex)||!Number.isFinite(data.time_s)||
          (camera?.deviceNs!=null&&String(data.sourceDeviceNs)!==String(camera.deviceNs)))throw new Error('目标预览与当前相机曝光不匹配');
      const profile=data.objectProfileId??data.objectProfileSnapshot?.object_id??'white_cup_2';
      if(!['white_cup_1','white_cup_2'].includes(profile))throw new Error('已保存的物体模型不受支持。');
      if(frame&&data.pointSource!=='user_selection'){
        const local=localTargetPreview(frameIndex,frame);
        if(M.finitePoint(local?.point)){data.point=local.point;data.poseCandidate=local.poseCandidate;}
      }
      state.targetProfileSaved=profile;if(profileEdit===state.targetProfileEditEpoch)state.targetProfileDraft=profile;
      state.targetPreview=data;renderMethodControls();renderCards();
      $('targetStatus').textContent=displayedTargetPose()?'':'点击图中物体放置模型。';
      paintTarget();paintFrame();
    }catch(error){
      if(token!==state.loadToken||request!==state.targetPreviewToken)return;
      const restored=await restorePublished();
      if(token!==state.loadToken||request!==state.targetPreviewToken)return;
      $('targetStatus').textContent=restored?'已读取已保存的目标版本；当前实时预览不可用。':error.message;
      paintTarget();
    }
  }
  function updateTargetPose(pose){
    if(!poseTools().validPose(pose))return;
    if(!targetPoseDraft)++state.targetPreviewToken;
    targetPoseDraft=pose;state.targetDraft=poseTools().project(pose.translationM);
    $('targetStatus').textContent='';paintTarget();
  }
  function targetPointerDown(event){
    const tools=poseTools();if(!tools||!targetEditable()||![0,1].includes(event.button))return;
    const canvas=$('targetCanvas'),position=tools.imagePoint(event,canvas);
    const pan=event.button===1||event.shiftKey;
    if(!pan&&!targetWritable())return;
    const pose=displayedTargetPose(),pixel=tools.unzoom(position,targetView);
    const rotate=event.altKey&&Boolean(pose);
    if(!pan&&!tools.inside(pixel))return;
    event.preventDefault();pause();state.targetDragging=true;
    targetGesture={id:event.pointerId,position,view:targetView,mode:pan?'pan':rotate?'rotate':'move',
      prior:targetPoseDraft,pose:pose||tools.poseAt(pixel,.55,[110,0,0])};
    canvas.setPointerCapture?.(event.pointerId);
    if(!pan&&!rotate)updateTargetPose(tools.poseAt(pixel,targetGesture.pose.translationM[2],targetGesture.pose.rotationDeg));
    else paintTarget();
  }
  function targetPointerMove(event){
    const gesture=targetGesture,tools=poseTools();if(!gesture||event.pointerId!==gesture.id)return;
    const position=tools.imagePoint(event,$('targetCanvas'));
    const [dx,dy]=position.map((value,i)=>value-gesture.position[i]);
    if(gesture.mode==='pan'){
      targetView=tools.viewAt(gesture.view.scale,gesture.view.x+dx,gesture.view.y+dy);paintTarget();return;
    }
    if(gesture.mode==='rotate'){
      const clamp=x=>Math.min(180,Math.max(-180,x));
      const [a,b,c]=gesture.pose.rotationDeg;
      updateTargetPose({...gesture.pose,rotationDeg:[clamp(a+dy/targetView.scale),clamp(b+dx/targetView.scale),c]});return;
    }
    const pixel=tools.unzoom(position,targetView);
    if(tools.inside(pixel))updateTargetPose(tools.poseAt(pixel,gesture.pose.translationM[2],gesture.pose.rotationDeg));
  }
  function targetPointerEnd(event){
    if(!targetGesture||event.pointerId!==targetGesture.id)return;
    if(event.type==='pointercancel'){
      targetPoseDraft=targetGesture.prior;state.targetDraft=targetPoseDraft?poseTools().project(targetPoseDraft.translationM):null;
      targetView=targetGesture.view;
    }
    targetGesture=null;state.targetDragging=false;
    $('targetCanvas').releasePointerCapture?.(event.pointerId);paintTarget();
  }
  function bindTargetEditor(){
    const canvas=$('targetCanvas');if(!canvas)return;
    canvas.onpointerdown=targetPointerDown;canvas.onpointermove=targetPointerMove;
    canvas.onpointerup=canvas.onpointercancel=targetPointerEnd;
    canvas.addEventListener('wheel',event=>{
      if(!targetEditable()||!poseTools())return;
      event.preventDefault();
      const tools=poseTools(),delta=event.deltaY*(event.deltaMode===1?16:event.deltaMode===2?200:1);
      targetView=tools.zoomAt(targetView,tools.imagePoint(event,canvas),Math.exp(-delta*.002));paintTarget();
    },{passive:false});
    if($('targetUseCurrent'))$('targetUseCurrent').onclick=()=>{pause();loadTargetPreview(state.frame,displayedFrame());};
    if($('targetZoomReset'))$('targetZoomReset').onclick=()=>{targetView={scale:1,x:0,y:0};paintTarget();};
    if($('targetResetPose'))$('targetResetPose').onclick=()=>{
      targetPoseDraft=null;state.targetDraft=null;state.targetProfileDraft=state.targetProfileSaved;
      $('targetStatus').textContent='';paintTarget();
    };
    if($('targetSavePose'))$('targetSavePose').onclick=commitTarget;
    const fields=$('targetPoseFields');if(fields)for(const input of fields.querySelectorAll('input')){
      input.oninput=()=>{
        const pose=displayedTargetPose(),value=input.valueAsNumber;
        if(!pose||!Number.isFinite(value)||!input.validity.valid||!targetWritable())return;
        const part=input.dataset.posePart,values=pose[part].slice();
        values[Number(input.dataset.axis)]=part==='translationM'?value/1000:value;
        updateTargetPose({...pose,[part]:values});
      };
      input.onblur=()=>renderTargetModel();
    }
  }
  async function commitTarget(){
    const p=state.targetPreview,pose=displayedTargetPose(),tools=poseTools();
    const point=pose&&tools?.project(pose.translationM);
    if(!targetWritable()||!tools?.validPose(pose)||!point||!tools.inside(point))return;
    if(!hasTargetApi()){$('targetStatus').textContent='本地目标服务未连接，无法保存。';return;}
    const token=state.loadToken,epoch=++state.computeEpoch;
    if(state.computePoll)clearTimeout(state.computePoll);state.computePoll=null;
    const profile=state.targetProfileDraft;
    const body={clip:state.clip.id,frameIndex:p.frameIndex,time_s:p.time_s,eye:0,viewpointSpace:'cam0_virtual120',
      x:point[0],y:point[1],targetPose:pose,objectProfileId:profile,methodIds:[],
      ...(p.sourceDeviceNs!=null?{sourceDeviceNs:p.sourceDeviceNs}:{}),...(p.targetRevision?{targetRevision:p.targetRevision}:{})};
    state.targetSaving=true;state.activeMethod=null;state.targetJobMethods=[];state.computeJob=null;state.methodJobs={};
    $('targetStatus').textContent='正在保存位姿…';renderCompute();renderMethodJobs();
    try{
      const job=await computeRequest('/api/target-selection',{method:'POST',body:JSON.stringify(body)});
      if(token!==state.loadToken||epoch!==state.computeEpoch)return;
      if(job.clip!==state.clip.id||job.status!=='complete'||!job.seedOnly||job.affectedMethodIds?.length)
        throw new Error('目标位姿保存回执与当前片段不匹配。');
      state.targetProfileSaved=profile;
      state.targetPreview={...p,objectProfileId:profile,point,pointSource:'user_selection',targetPose:pose,targetRevision:job.targetRevision};
      targetPoseDraft=null;state.targetDraft=null;state.dirtyMethods=new Set(recomputableMethods);
      $('targetStatus').textContent='位姿已保存。';
    }catch(error){if(token!==state.loadToken||epoch!==state.computeEpoch)return;$('targetStatus').textContent=error.message;}
    finally{if(token===state.loadToken&&epoch===state.computeEpoch){
      state.targetSaving=false;renderMethodControls();renderCards();renderCompute();paintTarget();paintFrame();
    }}
  }
  function applyJobTargetPreview(job){
    const update=job?.targetPreview,p=state.targetPreview;if(!update||!p||state.targetDragging||targetPoseDraft||p.targetPose||job.clip!==p.clip)return;
    if(!Number.isFinite(update.time_s)||Math.abs(update.time_s-p.time_s)>1e-6||!M.finitePoint(update.point))return;
    state.targetPreview={...p,point:update.point,pointSource:'same_exposure_tracking_candidate'};paintTarget();
  }
  const progressPhases={prepare_native_stereo:'正在提取双目来源帧',prepare_registration_and_masks:'正在准备相机、手型和分割输入',source_preparation:'正在准备来源数据',decode_source_frames:'正在读取双目原始画面',camera_registration:'正在估计相机参考位姿',hand_registration:'正在定位原始SDK手型',object_segmentation:'正在分割双目目标图像',input_preflight:'正在检查相机、手型和物体输入',tactile_contact_states:'正在整理触觉接触状态',single_frame_visual_fit:'正在逐帧拟合物体',causal_contact_visual_tracking:'正在融合接触、手姿态与视觉',retarget_direction:'正在求解方向法机械手动作',retarget_topo:'正在求解TopoRetarget机械手动作',mesh_rendering:'正在渲染机械手画面',publish_verification:'正在核对并保存结果',queued:'等待本地计算',preflight:'正在检查相机、手套与物体输入',inputs:'正在检查输入',visual:'正在拟合物体观测',tracking:'正在逐帧拟合物体并处理视觉恢复',retarget:'正在准备机械手求解',render:'正在渲染机械手画面',complete:'结果已保存'};
  function progressDescription(job,specific){
    const phase=specific?.progressPhase||job.progressPhase;
    let message=specific?.stageLabel||progressPhases[phase]||job.userMessage||job.message||computeStateLabel(job);
    const current=Number(specific?.frameCurrent??job.frameCurrent),total=Number(specific?.frameTotal??job.frameTotal);
    if(Number.isFinite(current)&&Number.isFinite(total)&&total>0&&current>=0)message+=` · ${Math.floor(current)} / ${Math.floor(total)} ${phase==='object_segmentation'?'幅图像':'帧'}`;
    let elapsed=job.elapsedSeconds==null?NaN:Number(job.elapsedSeconds);
    if((job.elapsedSeconds===null||job.elapsedSeconds===undefined||!Number.isFinite(elapsed))&&job.status==='running'&&Number.isFinite(Number(job.startedAt))&&Number(job.startedAt)>0)elapsed=Math.max(0,Date.now()/1000-Number(job.startedAt));
    if(Number.isFinite(elapsed)&&elapsed>=0)message+=` · 已运行${job.elapsedSeconds==null?'约':''} ${Math.floor(elapsed)} 秒`;
    return localizeMissingInput(message);
  }
  progressPhases.global_contact_visual='正在联合优化全段物体轨迹';
  progressPhases.object_segmentation_cache='已核验并复用双目分割缓存';
  function renderMethodJobs(){
    renderTargetModel();
    const pairButton=$('computeBothHands');if(pairButton)pairButton.disabled=state.trackId==='object_v5_forward'||state.targetSaving||computationBusy()||!canComputeMethod('robot_direction')||!canComputeMethod('robot_topo');
    for(const card of $('methodGrid').children){
      const id=card.dataset.method;
      const v7=isV7(id);
      const v6=preparedSourceOnly&&id===source30Methods.tracking;
      const source30=v6||v7;
      const v6Job=v6?window.REVIEW_UI?.getV6Source30Job?.(state.clip?.id,currentTargetRevision()):null;
      const job=v7?activeV7Job(id):v6Job||state.methodJobs[id];
      const affected=Boolean(job&&(v7||v6Job||job.affectedMethodIds?.includes(id)));
      const specific=job?.methodProgress?.[id];
      let el=card.querySelector('.method-job');
      let bar=card.querySelector('.method-job-progress');
      if(!el){
        el=document.createElement('div');el.className='method-job';
        if(source30)el.setAttribute('role','status');
        bar=document.createElement('progress');bar.className='method-job-progress';bar.max=100;
        bar.setAttribute('aria-label',methodInfo(id).label+'计算进度');
        if(source30)card.querySelector('.method-action-hint').after(el,bar);
        else card.append(el,bar);
      }
      const working=affected&&(source30?v7BusyStages:['queued','running']).includes(job.status);
      el.hidden=!affected;card.dataset.updating=String(working);
      const title=card.querySelector('.method-title');
      if(title)title.disabled=!canComputeMethod(id)||state.targetSaving||working&&source30||computationBusy()&&state.activeMethod!==id;
      bar.hidden=!affected||!['queued','running'].includes(job?.status);
      if(!affected)continue;
      const status=specific?.status||job.status;
      const progress=Number(specific?.progress??job.progress??job.progressPct??0);
      bar.value=Math.max(0,Math.min(100,Number.isFinite(progress)?progress:0));
      if(source30){
        const method=methodInfo(id).label||id;
        const labels={submitting:'正在提交 '+method,queued:method+' 排队中',running:method+' 正在计算',
          loading:'计算完成，正在载入回放',complete:method+' 计算完成',failed:method+' 计算未完成'};
        const prefix=labels[status]||computeStateLabel(job);
        const amount=status==='running'?' · '+Math.round(bar.value)+'%':'';
        const note=job.message?' · '+job.message:'';
        const content=prefix+amount+note;
        if(el.textContent!==content)el.textContent=content;
        continue;
      }
      const stage=progressDescription(job,specific);
      el.textContent=(status==='complete'?'本方法结果已就绪':status==='failed'?'计算未完成，保留已有结果':`${computeStateLabel(job)} · ${stage}`)+(status==='running'?` · 含必要输入处理 ${Math.round(Math.max(0,Math.min(100,progress)))}%`:'');
    }
  }
  function localizeMissingInput(value){const labels={'Same-frame registered original SDK25 hand track in the scene reference coordinates':'相机参考系中的同帧SDK手型','Object-specific cup silhouette masks and fixed cup geometry for this clip':'目标物体的分割轮廓与尺寸模型','Camera-to-scene reference registration with timestamped object source frames':'带时间戳的相机／场景配准','Initial current-frame visible target observation':'可用的初始可见物体观测','Registered frame bundle binding original camera images to hand/reference coordinates':'原始画面与手／场景坐标的关联','object_initial_pose':'物体初始位姿','Compute the current v5 object track before EMF Topo.':'请先计算当前目标的 v5 物体轨迹，再计算 EMF 派生手型的 TopoRetarget。','No two consecutive frames have matched EMF-derived hand, registered camera and current object candidate':'没有连续两帧同时具备匹配的 EMF 派生手型、相机配准和当前物体候选。','No independently sourced marker/wrist localization for this recording':'此录制缺少独立来源的标签／手腕定位。','No same-frame valid EMF, SDK and wrist localization':'缺少同帧有效的 EMF、SDK 和手腕定位。','No EMF/FABRIK data for this clip':'此片段缺少 EMF／FABRIK 手型数据。','No jointly matched EMF, SDK, camera and object frames':'没有同时匹配的 EMF、SDK、相机和物体帧。','No eligible consecutive source frames':'没有符合条件的连续来源帧。'};return Object.entries(labels).reduce((text,[key,label])=>text.split(key).join(label),String(value));}
  function runtimeDependencyIssue(job){return /DAQP|DLL/i.test([job?.message||'',...(job?.missingInputs||[])].join(' '));}
  function computeStateLabel(job){if(job?.status==='needs_input'&&runtimeDependencyIssue(job))return job.implementationChanged?'可重新计算':'运行依赖异常';return ({queued:'排队中',running:'正在计算',complete:'已就绪',needs_input:'缺少输入',failed:'未完成'})[job?.status]||'等待计算';}
  function renderCompute(){
    const panel=$('computePanel');if(!panel)return;
    const job=state.computeJob;panel.hidden=!job||state.clip?.isAce;if(!job)return;
    panel.dataset.status=job.status||'queued';$('computeTitle').textContent=state.targetJobMethods.length===2?'方向法＋TopoRetarget · 计算状态':state.activeMethod?methodInfo(state.activeMethod).label+' · 计算状态':'计算状态';
    $('computeStatus').textContent=computeStateLabel(job);$('computeStatus').className='pill '+(job.status==='complete'?'good':['needs_input','failed'].includes(job.status)?'warn':'');
    const progress=Math.max(0,Math.min(100,Number(job.progress??job.progressPct??(job.status==='complete'?100:0))));
    $('computeProgress').hidden=job.status==='needs_input';$('computeProgress').value=job.status==='needs_input'?100:progress;$('computePercent').textContent=job.status==='needs_input'?(runtimeDependencyIssue(job)?'依赖检查已结束':'输入检查已结束'):Math.round(progress)+'%'+(job.status==='failed'?' · 已停止':'');
    let message=progressDescription(job);
    if(job.status==='needs_input'){message='输入检查已完成，尚缺：'+(job.missingInputs?.length?job.missingInputs.map(localizeMissingInput).join('；'):localizeMissingInput(job.message||'物体定位所需信息'));}if(job.status==='complete'){message='结果已就绪并缓存；再次选择可直接查看。';if(state.bundle?.computed){const valid=state.frames.filter(f=>M.savedRetarget(f.overlays?.robot_direction)&&M.savedRetarget(f.overlays?.robot_topo)).length;message=`片段处理已完成并缓存；两种机械手在${valid}/${state.frames.length}帧有有效动作，其余缺口保留，原始手型仍可查看。`;}}
    if(job.localResultOnly)message+=' 当前仅显示已有结果，未连接本地计算服务。';
    if(job.status==='needs_input'&&runtimeDependencyIssue(job))message='计算依赖暂不可用：'+(job.message||job.missingInputs.join('；'));
    if(job.status==='needs_input'&&runtimeDependencyIssue(job)&&job.implementationChanged)message='这是修复前的依赖错误记录，计算实现已更新。点击“重新检查／计算”即可创建新任务。';
    if(job.status==='complete'&&state.activeMethod)message=(state.targetJobMethods.length===2?'方向法和TopoRetarget':methodInfo(state.activeMethod).label)+'已就绪；其他分窗不会因此启动计算。';
    $('computeMessage').textContent=message;$('computeRetry').hidden=!['failed','needs_input'].includes(job.status);$('computeCancel').hidden=!job.id||!['queued','running'].includes(job.status);
    renderMethodJobs();
  }
  function coverageStatus(id,methods){
    if(learningIds().includes(id)){const b=learningBundle();return `${b.frames.filter(f=>f.overlays?.[id]?.valid).length}/${b.frames.length}帧候选 · 本轮产物`;}
    if(v2DiagnosticIds.includes(id)){const d=v2DiagnosticBundle();if(!d)return '来源不匹配';const n=d.frames.filter(f=>f.overlays?.[id]?.valid===true).length;return `${n} / ${d.frames.length} 帧候选 · 只读诊断`;}
    const special=specialMethod(id);if(special){const n=special.bundle.frames.filter(f=>f.overlays?.[special.sourceId]?.available).length;return `片段专项历史 ${n} 帧 · 只读`;}
    if(id==='object_v5_posterior'&&isSync7Special())return '统一方法尚未计算；专项v11另列';
    if(hasSavedMethod(id)&&staleTargetMethod(id))return '旧目标结果 · 不作为当前目标';
    if(state.methodSnapshots.has(id))return '已有独立保存结果';
    if(id==='human_sdk'&&hasSavedMethod(id))return '已有原始腕局部手型';
    if(currentMethods()[id]&&currentMethods()[id].available!==false){if(id.startsWith('robot_')){const count=state.frames.filter(f=>M.savedRetarget(f.overlays?.[id])).length;return `已有${count}/${state.frames.length}帧动作`;}return '已有结果';}
    if(recomputableMethods.includes(id)&&(state.computeJob?.affectedMethodIds||(state.targetJobMethods.length?state.targetJobMethods:recomputableMethods)).includes(id)){
      const job=state.computeJob;if(job&&job.status!=='complete')return computeStateLabel(job)+(job.status==='running'?' '+Math.round(Number(job.progress??job.progressPct??0))+'%':'');
    }
    return '尚无结果';
  }
  async function useComputedResult(job,token,epoch=state.computeEpoch){
    if(!job.resultBundleUrl)return;if(job.clip!==state.clip?.id)throw new Error('计算任务与当前片段不匹配，已拒绝载入');
    await script(job.resultBundleUrl+(job.resultBundleUrl.includes('?')?'&':'?')+'job='+encodeURIComponent(job.id||'cached'));
    if(token!==state.loadToken||epoch!==state.computeEpoch)return;
    const computed=window.REVIEW_COMPUTED_CLIPS?.[state.clip.id];
    if(!computed){if(state.bundle?.methods?.object_v5_posterior?.available!==false&&state.bundle?.methods?.object_v5_posterior)return;throw new Error('计算已结束，但未找到对应片段结果包');}
    if(computed.clip!==state.clip.id||!Array.isArray(computed.frames)||computed.frameCount!==computed.frames.length)throw new Error('结果包片段身份或帧数不一致，已拒绝载入');
    const oldTime=state.frames.length?M.frameTime(state.frames[state.frame]):Number(state.clip.start_s);
    const requested=!job.readOnlySaved?[...state.targetJobMethods]:[];
    const requestedTrack=!job.readOnlySaved&&requested.some(id=>id.startsWith('robot_'))?job.retargetTrackId:null;
    if(!job.readOnlySaved&&requested.some(id=>id.startsWith('robot_'))&&(!requestedTrack||requestedTrack!==state.targetJobTrackId))throw new Error('计算结果的物体轨迹身份缺失或不匹配');
    if(requestedTrack&&!computed.retargetTracks?.tracks?.[requestedTrack])throw new Error('计算结果没有所选物体轨迹，已拒绝使用其他轨迹替代');
    if(requested.length)for(const id of methodIds())if(!requested.includes(id)&&!state.methodSnapshots.has(id))rememberMethod(id,state.frames,state.bundle||state.source);
    state.bundle=computed;state.resultBundleUrl=job.resultBundleUrl;state.baseFrames=computed.frames||[];state.frames=state.baseFrames;
    state.retarget=computed.retargetTracks||{assetBaseUrl:computed.assetBaseUrl,defaultTrackId:'object_v5_posterior',tracks:{object_v5_posterior:{label:retargetTrackLabel('object_v5_posterior'),status:'ready',frames:state.baseFrames,videos:computed.videos||[]}}};
    if(!state.retarget.assetBaseUrl)state.retarget.assetBaseUrl=computed.assetBaseUrl;
    restoreMethodSelection();state.clip.availability={...state.clip.availability,contact_visual_closed_loop:true};
    setControls();updateCapabilities();renderLibrary();renderMethodControls();renderCards();
    const explicitTrack=state.trackSelectionExplicit&&trackIds().includes(state.trackId)?state.trackId:null;
    selectRetargetTrack(requestedTrack||explicitTrack||state.retarget.defaultTrackId||'object_v5_posterior',{initial:true});
    for(const id of requested){rememberMethod(id,state.frames,computed,job);state.dirtyMethods.delete(id);}
    const requestedFrame=pendingFrameRequest?.clip===computed.clip?pendingFrameRequest.index:null;pendingFrameRequest=null;
    setFrame(requestedFrame??M.frameAtTime(state.frames,oldTime));renderCompute();
    if(job.resultBundleUrl.includes('/sync7-contact-repair-v1/'))setNotice('此修复版本未通过拿起／转腕复核：部分区间比原版更差。已保留作失败对照，正在修正抓持初始化和视觉约束。','error');
  }
  async function loadExistingResults(token){
    const clip=state.clip.id,epoch=state.computeEpoch,saved=window.REVIEW_SAVED_RESULTS?.[clip];
    // A stale offline index must not suppress discovery of a newer local result.
    try{
      if(saved?.resultBundleUrl)await useComputedResult({...saved,id:'saved-index',clip,readOnlySaved:true},token,epoch);
    }catch{/* Try the live index even when a migrated saved bundle is unavailable. */}
    try{
      if(token!==state.loadToken||epoch!==state.computeEpoch)return;
      const config=window.REVIEW_COMPUTE_API;if(!config?.baseUrl||!config?.token)return;
      // Listing saved jobs is read-only: choosing a clip never submits work.
      const response=await computeRequest('/api/jobs?clip='+encodeURIComponent(clip));
      if(token!==state.loadToken||epoch!==state.computeEpoch)return;
      const candidates=Array.isArray(response.jobs)?response.jobs:[];
      const reversed=[...candidates].reverse();
      const batched=reversed.find(job=>job?.clip===clip&&job.batchId);
      if(batched)window.BatchClipSelection?.showBatch?.(batched.batchId,clip);
      const latest=reversed.find(job=>job?.clip===clip&&job.status==='running')||reversed.find(job=>job?.clip===clip&&job.status==='queued')||response.latest;
      if(latest?.clip===clip&&latest.status==='complete'&&latest.resultBundleUrl&&latest.resultBundleUrl!==saved?.resultBundleUrl)
        await useComputedResult({...latest,readOnlySaved:true},token,epoch);
      else if(latest?.clip===clip&&['queued','running'].includes(latest.status)&&latest.id&&Array.isArray(latest.affectedMethodIds)){
        // Reconnect to the already-running job; selection itself never starts work.
        state.targetJobMethods=[...latest.affectedMethodIds];state.activeMethod=state.targetJobMethods[0]||null;
        state.targetJobTrackId=latest.retargetTrackId||null;
        recordMethodJob(latest);renderMethodControls();renderCards();renderCompute();
        pollCompute(latest.id,token,epoch);
      }
    }catch{/* Cached files and source frames remain usable without the local service. */}
  }
  async function pollCompute(id,token,epoch=state.computeEpoch){
    try{
      const job=await computeRequest('/api/jobs/'+encodeURIComponent(id));if(token!==state.loadToken||epoch!==state.computeEpoch)return;
      if(job.clip!==state.clip.id)throw new Error('任务状态属于其他片段，已拒绝显示');recordMethodJob(job);applyJobTargetPreview(job);renderCompute();renderDetails();
      if(job.status==='complete'){await useComputedResult(job,token,epoch);return;}
      if(['needs_input','failed'].includes(job.status))return;
      state.computePoll=setTimeout(()=>pollCompute(id,token,epoch),window.REVIEW_COMPUTE_API?.pollMs||1000);
    }catch(error){if(token!==state.loadToken||epoch!==state.computeEpoch)return;recordMethodJob({...state.computeJob,status:'failed',message:error.message,userMessage:error.message});renderCompute();renderDetails();}
  }
  function recordMethodJob(job){state.computeJob={...job,affectedMethodIds:[...state.targetJobMethods]};for(const id of state.targetJobMethods)state.methodJobs[id]=state.computeJob;}
  async function startMethodCompute(id,retry=true){
    if(displayOnlyMethod(id))return;
    if(!state.selected.has(id)||!canComputeMethod(id)||state.targetSaving)return;
    if(touchscale())return window.REVIEW_UI.runImportedMethod?.(id);
    if(computationBusy()){setNotice('当前分窗正在计算，完成后再点击其他分窗标题；未新增任务。');return;}
    if(!source8Ids.includes(id)&&unsavedTargetModel())return;
    if(window.REVIEW_UI.runSource30Method?.(id))return;
    // Registered segments compute 02 / 03 methods through the workbench batch (/api/batches), never /api/jobs.
    if(isRegisteredSegment()&&segmentRegistryEntry(id)){
      if(!window.REVIEW_UI.runSegmentMethod?.(id))setNotice('该方法在已登记片段上不能单独计算；请在流程节点里运行。');
      return;
    }
    state.activeMethod=id;
    return startComputeIfNeeded(state.loadToken,retry,id);
  }
  async function startBothHands(){
    if(state.trackId==='object_v5_forward'){setNotice('前向轨迹请分别点击两个机械手标题，或使用批量任务。');return;}
    if(state.targetSaving||!canComputeMethod('robot_direction')||!canComputeMethod('robot_topo'))return;
    if(computationBusy()){setNotice('已有方法正在计算，请先等待完成。');return;}
    if(unsavedTargetModel())return;
    for(const id of ['robot_direction','robot_topo'])methodVisibility.methods[id]=true;
    saveMethodVisibility();restoreMethodSelection();state.group='retarget';state.activeMethod='robot_direction';
    return startComputeIfNeeded(state.loadToken,true,'robot_direction',['robot_direction','robot_topo']);
  }
  async function startComputeIfNeeded(token,retry=false,methodId=state.activeMethod,requestedMethods=[methodId]){
    if(!methodId||!canComputeMethod(methodId)||state.clip?.isAce)return;
    const hasExisting=requestedMethods.every(hasSavedMethod);
    const epoch=++state.computeEpoch;
    state.targetJobMethods=requestedMethods;
    state.targetJobTrackId=requestedMethods.some(id=>id.startsWith('robot_'))?state.trackId:null;
    recordMethodJob({status:'queued',progress:0,userMessage:'已确认 '+(requestedMethods.length===2?'方向法和TopoRetarget':methodInfo(methodId).label)+'；正在检查缓存'});
    if(state.targetJobMethods.length){restoreMethodSelection();renderMethodControls();renderCards();paintFrame();}renderCompute();renderDetails();
    try{
      const backendMethods=[...new Set(requestedMethods.map(id=>id==='object_contact_v6_fused'?'object_contact_v6':id))];
      const body={clip:state.clip.id,stage:'v5',retry,methodIds:backendMethods};if(state.targetJobTrackId)body.retargetTrackId=state.targetJobTrackId;
      const job=await computeRequest('/api/jobs',{method:'POST',body:JSON.stringify(body)});if(token!==state.loadToken||epoch!==state.computeEpoch)return;
      if(job.clip!==state.clip.id)throw new Error('任务状态属于其他片段，已拒绝显示');recordMethodJob(job);renderCompute();renderDetails();
      if(job.status==='complete')await useComputedResult(job,token,epoch);else if(!['needs_input','failed'].includes(job.status))state.computePoll=setTimeout(()=>pollCompute(job.id,token,epoch),window.REVIEW_COMPUTE_API?.pollMs||1000);
    }catch(error){if(token!==state.loadToken||epoch!==state.computeEpoch)return;const message=(hasExisting?'已有结果继续保留；本地服务暂不可用：':'')+error.message;recordMethodJob({status:'failed',progress:0,message,userMessage:message});renderCompute();renderDetails();}
  }
  async function cancelCompute(){
    if(!state.computeJob?.id)return;
    const token=state.loadToken;try{const job=await computeRequest('/api/jobs/'+encodeURIComponent(state.computeJob.id)+'/cancel',{method:'POST',body:'{}'});if(token!==state.loadToken)return;if(state.computePoll)clearTimeout(state.computePoll);if(job.clip!==state.clip.id)throw new Error('任务状态属于其他片段，已拒绝显示');recordMethodJob(job);renderCompute();renderDetails();}catch(error){setNotice(error.message,'error');}
  }
  function capability(label,kind){return `<span class="pill ${kind}">${esc(label)}</span>`;}
  function updateCapabilities(){
    const methods=methodIds().filter(hasSavedMethod);
    $('capabilities').innerHTML=capability('原画面 '+state.frames.length+' 帧','good')+M.methodGroups.map(group=>{
      const count=methods.filter(id=>M.methodGroup(id)===group.id).length;return capability(group.label+' '+count+' 方法',count?'good':'dim');
    }).join('');
    if(state.clip.isAce){setNotice(learningBundle()?'本轮ACE腕掌求解已接入同帧检查；蓝色为双目21点，橙色为保持原SDK形状的刚体定位。拒绝帧显示原因，不补成成功。':'这是单独选取的ACE短片，已有方法比较见下方视频。');return;}
    if(preparedSourceOnly){
      if(!window.REVIEW_UI?.renderTrackingNotice?.())setNotice('');
      return;
    }
    if(isSync7Special())setNotice('当前显示 sync-7 的 v11 片段专项离线拟合：使用指定帧段和人工审阅信息，不是其他片段使用的统一追踪算法，也不能作为跨片段泛化证明。原始结果保留。','warn');
    else if(methods.includes('object_v5_posterior')&&isUnverifiedSavedTracking())setNotice('当前物体画面来自历史追踪候选，算法版本未核验；不能认定与统一追踪算法相同。可手动重算并保留历史结果。','warn');
    else if(methods.includes('object_v5_posterior'))setNotice('');
    else if(methods.length)setNotice('当前片段有手型和重定向结果；尚无v5视觉闭环结果。手／物全局配准和部分双目设备配对仍未合格，结果作为几何诊断。','warn');
    else setNotice('当前片段可查看双目录制与原始腕局部手型。手物配准、重定向和视觉闭环尚未为这一段生成，页面不会复制其他片段的结果。');
  }
  window.addEventListener?.('ego-methods-ready',()=>{if(state.clip)renderMethodControls();});
  window.addEventListener?.('ego-pipeline-selection',()=>{if(state.clip)renderMethodControls();});
  // One compact row for a prerequisite / legacy registry entry: name (single line, full name on hover) + result
  // status, and a small second line with what it reads and produces; the note folds away.
  function roleRow(node,id,row,registry){
    const item=document.createElement('div');item.className='method-role-row';item.dataset.method=id;
    item.style.cssText='display:flex;flex-direction:column;gap:2px;padding:4px 6px;margin:3px 0;border-radius:6px;background:rgba(127,160,220,.06);min-width:0';
    item.title=registry.metadata(node,id);
    const head=document.createElement('div');head.style.cssText='display:flex;align-items:baseline;gap:8px;min-width:0';
    const name=document.createElement('span');name.textContent=row.label;name.title=row.label+' ('+id+')';
    name.style.cssText='flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:600';
    head.appendChild(name);item.appendChild(head);
    const reads=row.consumes||row.inputs||[],makes=row.produces||row.outputs||[];
    if(reads.length||makes.length){const flow=document.createElement('small');flow.style.cssText='opacity:.75;overflow-wrap:anywhere';
      flow.textContent=[reads.length?'读：'+reads.join('、'):'',makes.length?'产出：'+makes.join('、'):''].filter(Boolean).join(' ｜ ');item.appendChild(flow);}
    if(row.note){const more=document.createElement('details');const s=document.createElement('summary');s.textContent='说明';s.style.cssText='cursor:pointer;opacity:.7;font-size:.85em';
      const p=document.createElement('small');p.textContent=row.note;more.append(s,p);item.appendChild(more);}
    registry.appendResult(head,row,window.REVIEW_UI?.getPipelineSnapshot?.());
    return item;
  }
  // Method panel (2026-11-30, any node, registry role; workflow-methods.js kind()): per node group
  //   1. 可选方法 (role selectable / none; per channel, empty channels left out): comparison toggles, the segment default
  //      (registry segmentDefaults) marked 「默认」; registered rows without a toggle show their result status.
  //   2. 前置依赖层 (role prerequisite, by layerOrder): one dependency chain, result status only, no toggles.
  //   3. 旧方法对照 (role legacy, all channels): one folded group, still toggleable.
  // Hidden registry rows are never listed. 「x / y 已显示」 counts the selectable toggles plus the legacy ones once their
  // fold is open (or one of them is shown).
  // Function-held state: render functions may run before this point of the script is evaluated (no TDZ).
  function openLegacyFolds(){return openLegacyFolds.set||(openLegacyFolds.set=new Set());}
  function panelKind(node,id){const r=window.EgoWorkflowMethods,row=r?.entry?.(node,id);return row&&r.kind?r.kind(node,row):'selectable';}
  function registryNodeOf(id){return {tracking:'tracking',hand:'skeleton',retarget:'retarget'}[M.methodGroup(id)];}
  function isPrerequisiteId(id){return Boolean(window.EgoWorkflowMethods?.isPrerequisite?.(id));}
  function countedMethodIds(){
    return comparisonMethodIds().filter(id=>panelKind(registryNodeOf(id),id)!=='legacy'||openLegacyFolds().has(M.methodGroup(id))||state.selected.has(id));
  }
  // Result status of a registered row on a registered segment (segment-results: 'complete' = current).
  function statusText(s){return ({complete:'已有结果 · 最新',rebindable:'已有结果 · 可重新绑定',stale:'过期，需要重算',missing:'缺失',incomplete:'未完成',unreadable:'结果无法读取',no_delivery:'缺 01 交付'})[s]||s;}
  function resultBadge(id){
    const badge=document.createElement('small');badge.className='method-result-status';
    const result=isRegisteredSegment()?segmentResult(id):null;
    badge.dataset.status=result?.status||'unknown';
    badge.textContent=result?statusText(result.status):isRegisteredSegment()?'未登记结果':'登记片段上显示状态';
    if(result?.reason)badge.title=result.reason;
    return badge;
  }
  function methodToggle(id,defaults){
    const info=methodInfo(id),label=document.createElement('label');label.className='method-toggle';
    const input=document.createElement('input');input.type='checkbox';input.checked=state.selected.has(id);input.setAttribute('aria-label','显示 '+info.label);input.dataset.method=id;input.onchange=()=>setMethodVisible(id,input.checked);label.appendChild(input);
    const dot=document.createElement('span');dot.className='dot';dot.style.background=info.color;label.appendChild(dot);
    const name=document.createElement('span');name.className='method-choice-label';name.textContent=info.label;label.appendChild(name);
    // 「设为当前」 (02 / 03, registered segments): the pipeline method downstream reads; the same choose() as the
    // inspector status line (REVIEW_UI.choosePipelineMethod from pipeline-workbench.js). 「默认」 stays the registry default.
    const pipelineKey={tracking:'tracking',hand:'skeleton'}[M.methodGroup(id)],selection=window.REVIEW_UI?.pipelineSelection?.();
    if(pipelineKey&&selection&&isRegisteredSegment()&&panelKind(registryNodeOf(id),id)==='selectable'){
      if(selection[pipelineKey]===id){const tag=document.createElement('small');tag.className='method-current';tag.textContent='当前';tag.title='流程当前使用的方法（下游读这个）';tag.style.cssText='color:#ffd27a;border:1px solid #8a7330;border-radius:4px;padding:0 4px';label.appendChild(tag);}
      else{const set=document.createElement('button');set.type='button';set.className='small method-set-current';set.textContent='设为当前';set.title='把它设为流程当前使用的方法（与节点详情里的「当前方法」相同）';set.style.cssText='font-size:10px;padding:0 5px';
        set.onclick=event=>{event.preventDefault();event.stopPropagation();window.REVIEW_UI.choosePipelineMethod(pipelineKey,id);renderMethodControls();};label.appendChild(set);}
    }
    if(defaults.includes(id)){const tag=document.createElement('small');tag.className='method-default';tag.textContent='默认';tag.title='登记片段的默认方法（segmentDefaults）';tag.style.cssText='color:#7fd8c0;border:1px solid #3c7a6a;border-radius:4px;padding:0 4px';label.appendChild(tag);}
    const badge=document.createElement('small'),saved=hasSavedMethod(id);badge.textContent=saved&&staleTargetMethod(id)?'旧目标结果':saved?(canComputeMethod(id)?'已有结果':'只读记录'):id.startsWith('robot_')&&robotHandSource(id)!==state.handSource?'切换手型':id.startsWith('robot_')&&!supportedRobotTrack(id)?'切换轨迹':canComputeMethod(id)?'待计算':recomputableMethods.includes(id)?'计算不可用':'暂无结果';if(!canComputeMethod(id)){const reason=unavailableReason(id,saved);label.title=reason;badge.title=reason;}label.appendChild(badge);
    if(specialSources[state.clip?.id]?.[id]){const row=document.createElement('div');row.className='special-method-row';row.style.display='flex';row.style.alignItems='center';label.style.flex='1';label.style.minWidth='0';row.appendChild(label);const remove=document.createElement('button');remove.type='button';remove.className='special-remove';remove.textContent='删除不可用';remove.title='删除共享历史结果的操作被自动审批拒绝';remove.setAttribute('aria-label','删除不可用 '+info.label);remove.disabled=true;row.appendChild(remove);return row;}
    return label;
  }
  // A registered row that is not a comparison toggle here (e.g. contact / atlas outputs, recorded inputs): name + mode
  // + result status on registered segments (never 「当前输入无对照」).
  function contractRow(node,id,row,registry){
    const item=document.createElement('div');item.className='method-toggle method-contract-row';item.dataset.method=id;
    item.title=registry.metadata(node,id);
    const name=document.createElement('span');name.textContent=row.label;item.appendChild(name);
    if(row.mode==='auxiliary'||row.mode==='recorded'||(row.mode||'display')==='display'){
      const note=document.createElement('small');note.textContent=row.mode==='auxiliary'?'录制输入':row.mode==='recorded'?'原始记录':'仅展示';item.appendChild(note);
    }
    if(row.segPointer||row.pointer)item.appendChild(resultBadge(id));
    if(row.note){const description=document.createElement('small');description.textContent=row.note;item.appendChild(description);}
    registry.appendResult(item,row,window.REVIEW_UI?.getPipelineSnapshot?.());
    return item;
  }
  function renderMethodControls(){
    const methods=comparisonMethodIds();$('methodToggles').replaceChildren();
    const registry=window.EgoWorkflowMethods;
    for(const group of M.methodGroups){
      const node={tracking:'tracking',hand:'skeleton',retarget:'retarget'}[group.id];
      const hiddenGroup=state.group!=='all'&&state.group!==group.id,prefix=state.group==='all'?group.label+' · ':'';
      const defaults=registry?.defaults?.(node)||[];
      const groupMethods=methods.filter(id=>M.methodGroup(id)===group.id);
      if(registry?.catalog&&isRegisteredSegment()&&['tracking','skeleton'].includes(node)){
        // registered segments: registry order (as the node file lists its methods)
        const rank=new Map((registry.methods(node)||[]).map(([id],i)=>[id,i]));
        groupMethods.sort((a,b)=>(rank.get(a)??1e9)-(rank.get(b)??1e9));
      }
      const listed=(registry?.methods(node)||[]).filter(([id,row])=>!row.hidden&&!groupMethods.includes(id));   // hidden: registered, not listed
      const kindOf=(id,row)=>registry?.kind?registry.kind(node,row||registry.entry(node,id)):'selectable';
      const fieldset=(cls,channel,title)=>{const f=document.createElement('fieldset');f.className='method-family'+(cls?' '+cls:'');f.dataset.group=group.id;f.dataset.channel=channel;f.hidden=hiddenGroup;const l=document.createElement('legend');l.textContent=title;f.appendChild(l);return f;};
      // 1. selectable methods, per channel (empty channels are not shown)
      for(const [channel,title] of registry?.channels||[['published','已发布'],['testing','测试中']]){
        const toggles=groupMethods.filter(id=>panelKind(node,id)!=='legacy'&&(registry?.channel(node,id)||'testing')===channel);   // unregistered ids only reach here off registered segments
        const extras=listed.filter(([id,row])=>row.channel===channel&&kindOf(id,row)==='selectable');
        if(!toggles.length&&!extras.length)continue;
        const field=fieldset('method-selectable',channel,prefix+'可选方法 · '+title);
        for(const id of toggles)field.appendChild(methodToggle(id,defaults));
        for(const [id,row] of extras)field.appendChild(contractRow(node,id,row,registry));
        $('methodToggles').appendChild(field);
      }
      // 2. prerequisite layers: one dependency chain (reads -> produces), status only
      const layers=(registry?.prerequisites?.(node)||[]).filter(([,row])=>!row.hidden);
      if(layers.length){
        const field=fieldset('method-prerequisites','prerequisite',prefix+'前置依赖层（每段必算，不可对比）');field.style.gridColumn='1/-1';
        layers.forEach(([id,row],i)=>{
          if(i){const arrow=document.createElement('div');arrow.className='method-chain-arrow';arrow.textContent='↓';arrow.style.cssText='opacity:.6;text-align:center;line-height:1';field.appendChild(arrow);}
          const item=roleRow(node,id,row,registry);item.firstChild.appendChild(resultBadge(id));field.appendChild(item);
        });
        $('methodToggles').appendChild(field);
      }
      // 3. legacy: one folded group over all channels, still toggleable
      const legacyToggles=groupMethods.filter(id=>panelKind(node,id)==='legacy');
      const legacyRows=listed.filter(([id,row])=>kindOf(id,row)==='legacy');
      if(legacyToggles.length||legacyRows.length){
        const field=fieldset('method-legacy','legacy',prefix+'旧方法对照');field.style.gridColumn='1/-1';
        const fold=document.createElement('details');fold.className='method-legacy-fold';
        fold.open=openLegacyFolds().has(group.id)||legacyToggles.some(id=>state.selected.has(id));
        const summary=document.createElement('summary');summary.textContent='旧方法对照（'+(legacyToggles.length+legacyRows.length)+'，可展开对比）';summary.style.cssText='cursor:pointer;opacity:.8';fold.appendChild(summary);
        fold.addEventListener?.('toggle',()=>{fold.open?openLegacyFolds().add(group.id):openLegacyFolds().delete(group.id);renderCards();});
        for(const id of legacyToggles)fold.appendChild(methodToggle(id,defaults));
        for(const [id,row] of legacyRows)fold.appendChild(roleRow(node,id,row,registry));
        field.appendChild(fold);$('methodToggles').appendChild(field);
      }
    }
    const unavailable=M.order.filter(id=>id!=='human_sdk'&&!['object_v5_posterior','object_v5_forward'].includes(id)&&!hiddenLegacyTrackingMethods.has(id)&&!removedMethods.has(id)&&!methods.includes(id)&&!isHistoricalMethod(id));$('unavailableSummary').textContent=`尚未生成的对照方法（${unavailable.length}）`;$('unavailableMethods').replaceChildren();for(const id of unavailable){const p=document.createElement('p');p.className='small muted';p.textContent=(M.definitions[id]?.label||id)+'：'+unavailableReason(id);$('unavailableMethods').appendChild(p);}$('unavailableDetails').hidden=!unavailable.length;
    for(const [id,group] of [['groupTracking','tracking'],['groupHand','hand'],['groupRetarget','retarget'],['groupAll','all']])$(id).setAttribute('aria-pressed',state.group===group?'true':'false');
  }
  function renderCards(){
    const ids=activeMethodIds(),counted=countedMethodIds();$('methodCount').textContent=`${ids.filter(id=>counted.includes(id)).length} / ${counted.length} 已显示`;$('methodGrid').replaceChildren();
    for(const id of ids){
      const info=methodInfo(id),card=document.createElement('article'),compute=canComputeMethod(id),saved=hasSavedMethod(id);card.className='method-card';card.dataset.method=id;
      const timed=['tracking','hand'].includes(info.group),rate=timed&&saved?cardTimeline(id)?.rate:null;
      const hint=isV7(id)?(saved?'已计算':'待计算'):saved&&staleMethodCode(id)?'旧版缓存 · 点击标题重算':compute?
        (state.dirtyMethods.has(id)?'目标已修改':saved?'已计算':'待计算'):unavailableReason(id,saved);
      card.resultHint=hint;
      const rateLabel=methodRateLabel(rate);
      card.innerHTML=`${state.group==='all'?`<div class="method-category">${esc(M.methodGroups.find(g=>g.id===info.group)?.label||'方法对照')}</div>`:''}<div class="card-top"><h3><button class="method-title" title="${esc(compute?hint+' · 点击计算或检查':hint)}" aria-label="${compute?'计算':'查看记录'} ${esc(info.label)}"><span style="color:${info.color}">●</span> ${esc(info.label)}</button></h3><button class="method-fullscreen" aria-label="放大 ${esc(info.label)}" title="放大画面">⛶</button></div><p class="method-action-hint"><span class="method-rate">${esc(hint+rateLabel)}</span>${timed?'<span class="method-confidence" data-level="missing">置信度：—</span>':''}</p><canvas width="960" height="540" aria-label="${esc(info.label)}同帧对照"></canvas><div class="card-bottom"><span class="state-line method-state">读取当前帧</span><span class="state-line method-note">${esc(info.note||'')}</span></div>`;
      if(timed&&window.ReviewMethodFrameData){
        card.frameData=window.ReviewMethodFrameData.create(id,info.label,openMethodFrameData.has(id),
          (key,open)=>open?openMethodFrameData.add(key):openMethodFrameData.delete(key),
          {available:()=>hasSavedMethod(id)&&!state.dirtyMethods.has(id)&&!staleTargetMethod(id),
           download:progress=>downloadMethodVideo(id,info,progress)});
        card.append(card.frameData.el);
      }
      if(displayOnlyMethod(id))card.querySelector('.method-title').disabled=true;
      card.querySelector('.method-title').onclick=()=>learningIds().includes(id)||physicsIds().includes(id)?paintFrame():startMethodCompute(id);
      card.querySelector('.method-fullscreen').onclick=()=>card.requestFullscreen?.();$('methodGrid').appendChild(card);
    }
    $('methodsEmpty').hidden=ids.length>0;if(!ids.length)$('methodsEmpty').innerHTML='<strong>勾选方法，展开对照分窗</strong><p>选片段与勾选方法均不启动计算。点击分窗标题后，才会检查缓存并计算该方法。</p>';renderMethodJobs();
  }
  function setGroup(group){state.group=group;renderMethodControls();renderCards();paintFrame();}
  function renderVideos(){const videos=collectVideos();$('videoGrid').replaceChildren();for(const item of videos){const card=document.createElement('article');card.className='video-card';card.innerHTML=`<h3>${esc(item.label)}</h3><p>${esc(item.note||'')}</p>`;const v=document.createElement('video');v.controls=true;v.preload='none';v.src=item.url;card.appendChild(v);const link=document.createElement('a');link.href=item.url;link.textContent='单独打开视频 ↗';link.className='small';card.appendChild(link);$('videoGrid').appendChild(card);}$('videoCount').textContent=videos.length?String(videos.length):'';$('videosEmpty').hidden=videos.length>0;}
  function collectVideos(){if(!state.clip)return [];const id=state.clip.id,result=[];function add(path,label,note){result.push({url:url(path),label,note});}
    if(state.retarget?.tracks?.[state.trackId]){for(const item of state.retarget.tracks[state.trackId].videos||[])result.push({url:url(item.url,state.retarget.assetBaseUrl),label:item.label||retargetTrackLabel(state.trackId)+' · 两法重算对照',note:item.note||'与上方所选物体轨迹一致的机械手求解结果。'});}if(M.hasRetarget(state.clip)&&state.trackId==='object_historical')add(`${id}_camera_v2.mp4`,'历史物体轨迹 · 方向手型对照 vs TopoRetarget','历史来源的对应CAM0视角与共同腕约束，不是v5轨迹重算。');
    if(id==='normal-1')add('normal-1_sdk_vs_emf_camera_v2.mp4','Topo · 原始SDK vs EMF派生输入','两种来源分别保留，使用相同腕约束。');
    if(id==='normal-8'){add('contact-track-v5/normal-8_contact_visual_tracking_v5.mp4','v5 · 接触预测 vs 视觉闭环','真实触觉、接触状态、当帧视觉修正。');add('contact-track-v4/normal-8_touch_tag_tracking_v4.mp4','v4 · 触觉门控运动候选','历史方法；重现后B使用后段联合估计。');add('occlusion-v3/normal-8_occlusion_review_v3.mp4','v3 · 遮挡来源追踪修正','已发现的提前插值、错误掩码及设备帧错配。');}
    if(state.clip.isAce){const assets=state.clip.assets||{};for(const a of assets.source_native_videos||[])if(a?.url)result.push({url:url(a.url),label:'ACE短片 · 原始CAM'+a.camera,note:'原始鱼眼录制；与此短片方法结果使用相同窗口。'});const candidates=Array.isArray(assets)?assets:Object.values(assets);for(const a of candidates)if(a&&typeof a==='object'&&a.url&&/\.mp4(?:$|\?)/i.test(a.url))result.push({url:url(a.url),label:'ACE · 已有短片方法对照',note:'同片段已有视频；独立人体精度尚未评估。'});if(!result.length)add(`../ace-ego-hand-pilot-20261026/comparison/actual-partial-stereo-v1/${id}.mp4`,'ACE · 已有短片方法对照','原方法、ACE直接预测与合格双目三角化。');}
    return result.filter((v,i,a)=>a.findIndex(x=>x.url===v.url)===i);
  }
  function setTab(tab){state.tab=tab;for(const name of ['frames','videos','details'])$(name+'Panel').hidden=name!==tab;for(const b of document.querySelectorAll('[data-tab]'))b.setAttribute('aria-selected',b.dataset.tab===tab?'true':'false');if(tab!=='frames')pause();updateFrameDetails();}
  function setControls(){setTimelineBounds();$('rectifySource').disabled=!state.bundle;$('rectifySource').checked=false;}
  // The 01 display cache serves every grid frame as a static JPEG: keep the frames around the
  // current one warm (the target frame itself is requested first by setSourceImage).
  let prefetchCenter=-1;
  function prefetchCachedFrames(){
    if(state.source?.frameSource!=='segment_frame_cache'||prefetchCenter===state.frame)return;
    prefetchCenter=state.frame;const frames=state.frames,i0=state.frame;
    const ahead=state.playing?30:12;const order=[];for(let k=1;k<=ahead;k++){order.push(i0+k);if(k<=3)order.push(i0-k);}
    for(const i of order){const f=frames[i];if(!f)continue;for(const eye of [0,1]){const url=cameraUrl(cameraData(f,eye),false,state.source);if(url)void loadImage(url);}}
  }
  function cameraData(frame,eye){const c=frame?.cameras?.[eye];if(c)return c;return null;}
  function cameraUrl(camera,rectified=false,bundle=state.bundle||state.source){if(!camera)return '';return asset(rectified?(camera.virtualUrl||camera.rawUrl):camera.rawUrl,bundle);}
  function setSourceImage(eye,camera,bundle){
    const image=$('camera'+eye),rectified=$('rectifySource').checked&&Boolean(camera?.virtualUrl);
    const path=cameraUrl(camera,rectified,bundle);
    if(sourcePlayer?.available()){
      image.hidden=true;
      $('camera'+eye+'Badge').textContent=M.fmt(sourcePlayer.getRecord().eyes[eye].fps,2)+' FPS';
      return;
    }
    image.hidden=false;
    image.alt=path?'当前片段的 CAM'+eye+' 画面':'当前帧无该相机画面';
    // While playing from the display cache, only swap to frames that are already decoded so the
    // view keeps up with the clock instead of showing half-loaded images; the prefetch keeps ahead.
    const cachedSource=state.source?.frameSource==='segment_frame_cache';
    if(eye===0&&cachedSource)prefetchCachedFrames();
    if(path&&cachedSource&&state.playing&&!loadedImages.has(path)){void loadImage(path);return;}
    if(path){image.src=path;image.onerror=()=>{image.alt='该帧画面不可读取';};}
    else image.removeAttribute('src');
    $('camera'+eye+'Badge').textContent=rectified?'去鱼眼 · 抽帧':'原始抽帧';
    $('camera'+eye+'Time').textContent=Number.isFinite(camera?.hostTime_s)?'主机 '+M.fmt(camera.hostTime_s)+' s':'';
    const dims=camera?.width&&camera?.height?camera.width+'×'+camera.height:camera?.rawSize?.join('×');
    $('camera'+eye+'Meta').textContent=dims||'';
  }
  const isInputStage=()=>document.body.dataset.pipelineStage==='input';
  let recordedCameraLabels=null;
  function updateInputCameraLabels(){
    const assignments=isInputStage()&&recordedCameraLabels?.clip===state.clip?.id
      ? recordedCameraLabels.assignment : null;
    const labels=assignments?[0,1].map(eye=>{
      const side={left:'左目',right:'右目'}[assignments[eye]];
      return 'CAM'+eye+(side?' · '+side:'');
    }):state.source?.recordingMetadata?.cameraLabels||['CAM0 · 左目','CAM1 · 右目'];
    for(const [i,label] of labels.slice(0,2).entries()){
      const heading=$('camera'+i)?.closest?.('.source-card')?.querySelector('h3');
      if(heading)heading.textContent=label;
    }
  }
  function transportTimeLabel(frame,videoTime){
    if(isInputStage()){
      const time=videoTime??M.frameTime(frame);
      return '录制时间 '+M.fmt(time)+' s';
    }
    const entry=source30Entry();
    if(entry)return (videoTime===null?'':'原视频来源 '+M.fmt(videoTime)+' s · ')+'方法时间 '+M.fmt(entry.time_s)+' s';
    return videoTime!==null?'原视频来源 '+M.fmt(videoTime)+' s · 方法帧 '+M.fmt(M.frameTime(frame))+' s'
      :'来源 '+M.fmt(M.frameTime(frame))+' s · 片内 '+M.fmt(M.frameTime(frame)-Number(state.clip.start_s||M.frameTime(state.frames[0])))+' s';
  }
  function configureSourcePlayer(){
    if(!window.ReviewSourcePlayer)return;
    sourcePlayer=window.ReviewSourcePlayer.create({videos:[$('sourceVideo0'),$('sourceVideo1')],onEnd:pause,
      onStatus:message=>{$('sourceVideoStatus').textContent=message;},
      onTime:({time_s,mediaTime,frameIndex,record})=>{
        if(record.clip!==state.clip?.id)return;
        nativeSourceTime=time_s;
        syncABCPlayback(time_s);
        $('sourceVideoRange').max=String(record.eyes[0].map.at(-1)[0]);$('sourceVideoRange').value=String(mediaTime);
        $('sourceVideoTime').textContent='原视频 '+M.fmt(time_s-record.start_s)+' / '+M.fmt(record.end_s-record.start_s)+' s ·';
        const videoRows=[];for(let eye=0;eye<2;eye++){
          const video=$('sourceVideo'+eye),rows=record.eyes[eye].map,row=rows[window.ReviewSourcePlayer.floorIndex(rows,Number(video.currentTime||0),0)];
          videoRows.push(row);$('camera'+eye+'Time').textContent='来源 '+M.fmt(row[1])+' s';$('camera'+eye+'Badge').textContent=M.fmt(record.eyes[eye].fps,2)+' FPS';
          $('camera'+eye+'Meta').textContent=`视频帧 ${eye===0?frameIndex+1:window.ReviewSourcePlayer.floorIndex(rows,Number(video.currentTime||0),0)+1} / ${rows.length} · 960×540预览`;
        }
        const videoGap=Math.abs(Number(videoRows[0][2])-Number(videoRows[1][2]))/1e6;$('syncLabel').textContent='原始视频设备差 '+M.fmt(videoGap,3)+' ms（非曝光同步）';
        if(state.frames.length){
          const index=M.frameAtTime(state.frames,time_s),before=time_s<M.frameTime(state.frames[0]);
          const high=activeSource30(),oldIndex=source30Index;
          if(high&&(!source30Pinned||state.playing))source30Index=source30AtTime(high,time_s);
          const comparisonMoved=comparisonClockMoved(time_s);
          if(index!==state.frame||before!==beforeFirstMethodFrame||oldIndex!==source30Index||comparisonMoved){state.frame=index;beforeFirstMethodFrame=before;paintFrame();}
          else if(isInputStage())readInputHand(state.frames[index],time_s);
          else if(pipelinePreview?.media?.clip===state.clip?.id)paintAlignment(state.frames[index],state.paintToken);
          if(abcCameraMap()){
            $('frameLabel').textContent=(frameIndex+1)+' / '+record.eyes[0].map.length+' 原片';
            if(!state.playing)saveABCFrame(frameIndex);
          }
          $('timeLabel').textContent=transportTimeLabel(displayedFrame(),time_s);
          updateAlignmentTime(alignmentDisplayedFrame);
        }
      }});
    $('sourceVideoRange').oninput=()=>{pause();source30Pinned=false;sourcePlayer.seekMedia(Number($('sourceVideoRange').value));};
  }
  function syncSourceTransport(){
    const available=Boolean(sourcePlayer?.available());
    $('sourceVideoTransport').hidden=!sourcePlayer?.getRecord();
    $('sourceVideoTime').hidden=!available;
    $('sourceVideoRange').hidden=!available;
    $('frameRange').hidden=available;
  }
  function loadSourceVideo(link){
    if(!sourcePlayer)return;
    nativeSourceTime=null;beforeFirstMethodFrame=false;sourcePlayer.setEnabled(!$('rectifySource').checked);
    const record=window.REVIEW_SOURCE_VIDEOS?.[state.clip.id],rows=record?.eyes?.[0]?.map;
    let initialMedia=0;
    if(rows?.length&&link?.get('clip')===state.clip.id){
      const abcLink=link.get('stage')==='source_physics'&&link.get('sourceMethod')==='source04_abc';
      const sourceFrame=link.has('sourceFrame')?Number(link.get('sourceFrame')):null;
      const analysisFrame=Number(link.get('frame'));
      if(abcLink&&Number.isInteger(sourceFrame)&&sourceFrame>=0&&sourceFrame<rows.length)
        initialMedia=Number(rows[sourceFrame][0])+.000001;
      else if(Number.isInteger(analysisFrame)&&analysisFrame>0&&state.frames.length){
        const i=Math.min(state.frames.length-1,analysisFrame);
        const sourceRow=window.ReviewSourcePlayer.floorIndex(rows,M.frameTime(state.frames[i]),1);
        initialMedia=Number(rows[sourceRow][0])+.000001;
      }
    }
    sourcePlayer.load(record||null,initialMedia);sourcePlayer.setRate(Number($('speed').value));
    syncSourceTransport();
    paintFrame();
  }
  function drawPolyline(ctx,points,color,width=2,dashed=false,closed=false){if(!Array.isArray(points)||points.length<2)return;ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dashed?[9,7]:[]);ctx.beginPath();let started=false;for(const p of points){if(!M.finitePoint(p)){started=false;continue;}if(!started){ctx.moveTo(p[0],p[1]);started=true;}else ctx.lineTo(p[0],p[1]);}if(closed)ctx.closePath();ctx.stroke();ctx.setLineDash([]);}
  function drawSkeleton(ctx,points,edges,color,width=2){if(!Array.isArray(points))return;for(const edge of edges||[]){const a=points[edge[0]],b=points[edge[1]];if(M.finitePoint(a)&&M.finitePoint(b))drawPolyline(ctx,[a,b],color,width);}ctx.fillStyle=color;for(const p of points)if(M.finitePoint(p)){ctx.beginPath();ctx.arc(p[0],p[1],Math.max(2,width+1),0,Math.PI*2);ctx.fill();}}
  const num05=(value,digits=2)=>Number.isFinite(Number(value))?Number(value).toFixed(digits):'—';
  const int05=value=>Number.isFinite(Number(value))?Number(value).toLocaleString('en-US'):'—';
  function box05(ctx,x,y,w,h,title){ctx.strokeStyle='#22303f';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+w,y);ctx.lineTo(x+w,y+h);ctx.lineTo(x,y+h);ctx.lineTo(x,y);ctx.stroke();if(title){ctx.fillStyle='#7f94a8';ctx.font='12px system-ui,sans-serif';ctx.textAlign='left';ctx.textBaseline='alphabetic';ctx.fillText(title,x,y-7);}}
  function line05(ctx,text,x,y,color,font){ctx.fillStyle=color;ctx.font=font||'12px ui-monospace,SFMono-Regular,monospace';ctx.textAlign='left';ctx.textBaseline='alphabetic';ctx.fillText(text,x,y);}
  function mark05(ctx,x,y,radius,color,fill){ctx.beginPath();ctx.arc(x,y,radius,0,Math.PI*2);if(fill===false){ctx.strokeStyle=color;ctx.lineWidth=2;ctx.stroke();}else{ctx.fillStyle=color;ctx.fill();}}
  function target05Index(data,now){
    const span=Number(data.trace.time[data.trace.time.length-1])||0;
    if(!Number.isFinite(now)||span<=0)return null;
    for(const value of [now-Number(data.hand.sourceTimes[0]),now]){
      if(!Number.isFinite(value))continue;
      if(value<-1e-6||value>span+.02)continue;
      return Math.max(0,Math.min(data.trace.time.length-1,Math.round(value/span*(data.trace.time.length-1))));
    }
    return null;
  }
  function target05Marker(data,frame){return target05Index(data,M.frameTime(frame||{}));}
  function drawTarget05Hand(ctx,data,index,x,y,w,h){
    box05(ctx,x,y,w,h,'目标手腕局部形态 · URDF FK（非相机视角）');
    const hand=data.hand,stored=hand.points,frames=hand.sourceFrames;
    const yaw=-.62,pitch=.34,cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
    const rot=point=>{const x1=cy*point[0]+sy*point[2],z1=-sy*point[0]+cy*point[2];return [x1,cp*point[1]-sp*z1];};
    const projected=stored.map(row=>row.map(rot)),flat=projected.reduce((a,row)=>a.concat(row),[]);
    const xs=flat.map(v=>v[0]),ys=flat.map(v=>v[1]);
    const minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);
    const spanX=Math.max(maxX-minX,.001),spanY=Math.max(maxY-minY,.001);
    const scale=Math.min((w-26)/spanX,(h-26)/spanY),cx=x+12+(w-26-spanX*scale)/2-minX*scale,cyy=y+12+(h-26-spanY*scale)/2+maxY*scale;
    const map=point=>[cx+point[0]*scale,cyy-point[1]*scale];
    const step=Math.max(1,Math.round((Number(data.geometry.frames)-1)/Math.max(1,frames.length-1)));
    const position=Math.max(0,Math.min(frames.length-1,index===null?0:Math.round(index/step)));
    const points=projected[position].map(map);
    drawSkeleton(ctx,points,hand.edges,'#7fc0ff',2);
    if(M.finitePoint(points[0]))mark05(ctx,points[0][0],points[0][1],4,'#f3c26b');
    line05(ctx,'05 帧 '+frames[position]+' · 腕原点 · 5 指 20 点',x+8,y+h-9,'#8fa6ba');
  }

  function drawTarget05Path(ctx,data,marker,x,y,w,h){
    box05(ctx,x,y,w,h,'俯视 XY · 05 目标路径（虚线） · 实际杯位 · 腕位');
    const goal=data.hand.goal,trace=data.trace,inner=[];
    for(const p of goal)inner.push(p);
    for(const p of trace.wrist)inner.push(p);
    const xs=inner.map(p=>p[0]),ys=inner.map(p=>p[1]);
    let minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);
    const padX=Math.max((maxX-minX)*.3,.03),padY=Math.max((maxY-minY)*.3,.03);
    minX-=padX;maxX+=padX;minY-=padY;maxY+=padY;
    const spanX=Math.max(maxX-minX,.001),spanY=Math.max(maxY-minY,.001);
    const scale=Math.min((w-28)/spanX,(h-28)/spanY);
    const left=x+14+(w-28-spanX*scale)/2,top=y+14+(h-28-spanY*scale)/2;
    const map=p=>[left+(p[0]-minX)*scale,top+(maxY-p[1])*scale];
    const inside=p=>p[0]>=minX&&p[0]<=maxX&&p[1]>=minY&&p[1]<=maxY;
    drawPolyline(ctx,goal.map(map),'#8bd6ef',2,true);
    drawPolyline(ctx,trace.wrist.map(map),'#75edc2',2);
    let previous=null,escaped=null;
    for(const p of trace.object){
      const here=inside(p)?map(p):null;
      if(previous&&here)drawPolyline(ctx,[previous,here],'#ff8a8a',2);
      if(!here&&!escaped)escaped=p;
      previous=here;
    }
    const lastObject=trace.object[trace.object.length-1];
    for(let i=0;i<trace.contact.length;i+=1){
      const p=trace.object[i];
      if(!trace.contact[i]||!inside(p))continue;
      const q=map(p);mark05(ctx,q[0],q[1],2.5,'#ffd166');
    }
    const goalStart=goal[0],goalEnd=goal[goal.length-1];
    mark05(ctx,...map(goalStart),4,'#f3c26b');
    mark05(ctx,...map(goalEnd),5,'#8bd6ef',false);
    if(marker!==null){const p=map(trace.wrist[marker]);mark05(ctx,p[0],p[1],4,'#ffe07a');}
    if(escaped)line05(ctx,'杯中在 '+num05(Math.hypot(escaped[0]-goalStart[0],escaped[1]-goalStart[1]),2)+' m 处出界 · 终点偏离目标 '+num05(Math.hypot(lastObject[0]-goalEnd[0],lastObject[1]-goalEnd[1]),2)+' m',x+8,y+h-22,'#ff9c9c');
    line05(ctx,'蓝虚线＝05 目标 · 青＝实际腕位 · 红＝实际杯位 · 黄点＝接触行',x+8,y+h-9,'#8fa6ba');
  }
  function drawTarget05Height(ctx,data,marker,x,y,w,h){
    box05(ctx,x,y,w,h,'高度 z (m) / 时间 t (s)');
    const goal=data.hand.goal,trace=data.trace,times=data.hand.times;
    const zs=goal.map(p=>p[2]);
    const minZ=Math.min(...zs)-.02,maxZ=Math.max(...zs)+.02;
    const spanZ=Math.max(maxZ-minZ,.01),spanT=Math.max(Number(trace.time[trace.time.length-1]),.01);
    const left=x+46,right=x+w-14,top=y+16,bottom=y+h-24;
    const mapX=t=>left+t/spanT*(right-left),mapY=z=>bottom-(z-minZ)/spanZ*(bottom-top);
    drawPolyline(ctx,[[left,top],[left,bottom]],'#22303f',1);
    drawPolyline(ctx,[[left,bottom],[right,bottom]],'#22303f',1);
    line05(ctx,num05(minZ,2)+' m',x+4,mapY(minZ)+4,'#7f94a8','11px ui-monospace,monospace');
    line05(ctx,num05(maxZ,2)+' m',x+4,top+9,'#7f94a8','11px ui-monospace,monospace');
    line05(ctx,num05(spanT,1)+' s',right-40,bottom+14,'#7f94a8','11px ui-monospace,monospace');
    drawPolyline(ctx,times.map((t,i)=>[mapX(t),mapY(goal[i][2])]),'#8bd6ef',2,true);
    let previous=null,leftWindow=false;
    for(let i=0;i<trace.time.length;i+=1){
      const z=trace.object[i][2];
      const here=z>=minZ&&z<=maxZ?[mapX(trace.time[i]),mapY(z)]:null;
      if(!here&&previous)leftWindow=true;
      if(previous&&here)drawPolyline(ctx,[previous,here],'#ff8a8a',2);
      previous=here;
    }
    if(marker!==null)drawPolyline(ctx,[[mapX(trace.time[marker]),top],[mapX(trace.time[marker]),bottom]],'#ffe07a55',1);
    if(leftWindow)line05(ctx,'实际 cup z 离开窗口（飞离 43 m）',x+8,y+h-9,'#ff9c9c');
    else line05(ctx,'虚线＝目标高度 · 实线＝实际高度',x+8,y+h-9,'#8fa6ba');
  }
  function drawTarget05Trace(ctx,data,frame,options){
    ctx.textAlign='left';ctx.textBaseline='alphabetic';
    const mono='12px ui-monospace,SFMono-Regular,monospace';
    const time=Number.isFinite(options?.time)?options.time:M.frameTime(frame||{});
    ctx.fillStyle='#dbe8f6';ctx.font='600 21px system-ui,sans-serif';
    ctx.fillText(options?.title||'05 · 目标手与重定向 · 本次输出（状态轨迹）',28,40);
    line05(ctx,'04 执行 '+data.sourceJobID+'  →  05 几何 '+data.geometryID+'  ·  '+int05(data.geometry.frames)+' 帧 @ '+num05(data.geometry.outputHz,0)+' Hz',28,62,'#8fa6ba');
    const marker=target05Index(data,time);
    drawTarget05Hand(ctx,data,marker,28,90,214,236);
    drawTarget05Path(ctx,data,marker,258,90,436,236);
    drawTarget05Height(ctx,data,marker,710,90,222,236);
    line05(ctx,'04 执行：'+int05(data.source04.physicsSteps)+' 物理步 · 手-杯接触 '+int05(data.source04.handCupContactPoints),28,352,'#c9d8e6',mono);
    line05(ctx,'04 结果：最大抬升 '+num05(data.source04.maximumLiftM*1000,1)+' mm · 持物 '+num05(data.source04.sourceHoldingDurationS,2)+' s',28,372,'#c9d8e6',mono);
    line05(ctx,'04 判定：'+data.source04.taskResult+' · 对向接触占空 '+num05(data.source04.opposedContactDuty,3),28,392,'#c9d8e6',mono);
    line05(ctx,'05 几何：p95 掌位残差 '+num05(data.geometry.p95PalmResidualM*1000,1)+' mm · 速度界 '+(data.geometry.jointVelocityBoundsPassed?'通过':'未通过'),28,412,'#c9d8e6',mono);
    line05(ctx,'05 绑定：'+data.geometry.inputBindingClass,28,432,'#c9d8e6',mono);
    line05(ctx,'05 执行：'+int05(data.execution.steps)+' 控制步 / '+int05(data.execution.physicsSteps)+' 物理步 · 位姿写入 '+int05(data.execution.objectPoseWrites),492,352,'#c9d8e6',mono);
    line05(ctx,'持物样本 '+int05(data.execution.liftedContactSamples)+' / '+int05(data.execution.thresholds.heldSamples)+' · 持物位移 '+num05(data.execution.heldXYDisplacementM,3)+' m',492,372,'#c9d8e6',mono);
    line05(ctx,'物体行程 '+num05(data.execution.objectTravelM,2)+' m · 终点误差 '+num05(data.execution.finalTargetErrorM,2)+' m · 腕-物 '+num05(data.execution.wristObjectDistanceM,2)+' m',492,392,'#c9d8e6',mono);
    line05(ctx,'轨迹抽 '+int05(data.trace.rows)+' 行 · 接触标记 '+int05(data.trace.contact.filter(Boolean).length)+' 行 · 峰值接触力 '+num05(data.trace.force.reduce((a,v)=>Number.isFinite(Number(v))?Math.max(a,Number(v)):a,0),1)+' N',492,412,'#c9d8e6',mono);
    line05(ctx,'当前分析帧 '+(marker===null?'不在 05 区间（本次执行仅覆盖 04 片段）':'≈ 05 抽样 '+marker+' / '+(data.trace.time.length-1)),492,432,marker===null?'#ffb36b':'#8fa6ba',mono);
    ctx.fillStyle='#2a141c';ctx.fillRect(28,448,904,64);
    line05(ctx,'05 未通过 · 判定依据',40,472,'#ffb3b3','600 15px system-ui,sans-serif');
    const reason=String(data.acceptance.reason||'');
    line05(ctx,reason.length>108?reason.slice(0,105)+'…':reason,40,494,'#ffd0d0','12.5px ui-monospace,SFMono-Regular,monospace');
  }
  // The workbench shows this card in the 05 node detail pane; the alignment
  // preview above shows the recorded execution video instead.
  window.EgoTarget05TraceView={
    data:clip=>window.REVIEW_TARGET05_TRACE?.clips?.[clip||state.clip?.id]||null,
    paint:(canvas,clip,time)=>{const data=window.EgoTarget05TraceView.data(clip);if(!canvas||!data)return false;const ctx=canvas.getContext('2d');ctx.clearRect(0,0,canvas.width,canvas.height);ctx.fillStyle='#0b121b';ctx.fillRect(0,0,canvas.width,canvas.height);drawTarget05Trace(ctx,data,null,{time,title:'05 · 目标手与重定向 · 状态轨迹（详细）'});return true;},
  };
  const methodDrawOptions=()=>({
    plane:$('showPlane').checked,tag:$('showTag').checked,mesh:$('showMesh').checked,width:Number($('lineWidth').value)
  });
  function drawContext(ctx,frame,options=methodDrawOptions()){
    if(options.plane)for(const line of frame.context?.supportLines2d||[])drawPolyline(ctx,line,'#6bbd8b88',1);
    if(options.tag)for(const line of frame.context?.tag1Lines2d||[])drawPolyline(ctx,line,'#69e6e2',2);
  }
  let cadenceFrames=null,cadenceStep=null;
  // 02 table support of a registered-segment result (workflow_segment_view: table grid around the object and local
  // supports, projected per frame); shown with the existing 'plane' toggle.
  function drawSegmentSupport(ctx,overlay,options=methodDrawOptions()){
    if(!options.plane||!overlay)return;
    for(const line of overlay.supportLines2d||[])drawPolyline(ctx,line,'#6bbd8b99',1);
    for(const line of overlay.localSupportLines2d||[])drawPolyline(ctx,line,'#f0b45a',2);
  }
  function drawSource30Overlay(ctx,frame,overlay,color,options=methodDrawOptions()){
    drawContext(ctx,frame,options);drawSegmentSupport(ctx,overlay,options);
    if(!overlay?.valid)return;
    const width=options.width;
    for(const line of overlay.cupLines2d||[])drawPolyline(ctx,line,color,width,overlay.dashed||overlay.isLastKnown);
    drawSkeleton(ctx,overlay.handPoints2d,overlay.handEdges,color,width);
  }
  function analysisStep(){
    if(cadenceFrames!==state.frames){cadenceFrames=state.frames;const steps=state.frames.slice(1).map((row,i)=>M.frameTime(row)-M.frameTime(state.frames[i])).filter(v=>v>0).sort((a,b)=>a-b);cadenceStep=steps[Math.floor(steps.length/2)]||null;}
    return cadenceStep;
  }
  let pipelinePreview=null,sourceNodeVideo=null,sourceNodeVideoUrl=null,target05Video=null,target05VideoUrl=null,alignmentMediaTime=null,sourceNodeSeekAt=-Infinity,fallbackPlaybackTime=null,drawnMediaRow=null;
  function alignmentSelection(){return pipelinePreview||{stage:'input',method:'human_sdk',label:'01 · 原始采集输入'};}
  // The 05 node output is a recorded 30 Hz target execution, so its rate comes
  // from the published 05 artifacts (trace or render registry), never from the
  // 04 reference-analysis cadence.
  function recorded05Rate(){
    const clip=state.clip?.id;
    const traceRate=Number(window.REVIEW_TARGET05_TRACE?.clips?.[clip]?.render?.fps);
    if(Number.isFinite(traceRate)&&traceRate>0)return traceRate;
    const registry=window.REVIEW_TARGET05_RENDERS,render=registry?.clips?.[clip];
    const rate=Number(render?.fps||registry?.fps);
    return Number.isFinite(rate)&&rate>0?rate:null;
  }
  function declaredPreviewRate(selection){
    const pushed=Number(selection?.outputHz)>0?Number(selection.outputHz):null;
    return pushed||(selection?.stage==='retarget'?recorded05Rate():null);
  }
  function prefetchAlignment(){
    if(!state.playing||alignmentSelection().media)return;const mode=alignmentSelection().method;if(!mode)return;
    const high=activeSource30(),i0=high?source30Index:state.frame,n=high?.entries.length??state.frames.length;
    for(let i=i0+1;i<Math.min(n,i0+4);i++){
      const frame=high?high.entries[i].frame:state.frames[i],chosen=methodFrame(mode,frame),overlay=chosen.frame?.overlays?.[mode];
      const url=overlay?.backgroundUrl?asset(overlay.backgroundUrl,chosen.bundle):cameraUrl(cameraData(chosen.frame||frame,0),true,chosen.bundle);if(url)void loadImage(url);
    }
  }
  function updateAlignmentTime(frame){
    if(!frame){$('alignmentTime').textContent='等待分析帧';return;}
    const entry=source30Entry();
    if(entry){
      $('alignmentTime').textContent='方法时间 '+M.fmt(entry.time_s)+' s · 曝光 '+M.fmt(M.frameTime(entry.frame))+' s';
      return;
    }
    const selection=alignmentSelection(),media=selection.media;
    const step=['tracking','skeleton'].includes(selection.stage)?analysisStep():null;
    if(media&&!Number.isFinite(alignmentMediaTime)){$('alignmentTime').textContent='当前时刻无匹配输出帧';return;}
    const time=media?alignmentMediaTime:M.frameTime(frame),native=sourcePlayer?.available()&&Number.isFinite(nativeSourceTime)?nativeSourceTime:null;
    const fps=media?M.previewFrameRate(media):null;
    const declared=declaredPreviewRate(alignmentSelection());
    const rate=declared||fps;
    const referenceTail=Number.isFinite(media?.actualFrameCount)&&time>=media.frames[0][0]+media.actualFrameCount/30-1e-8;
    $('alignmentTime').textContent=(referenceTail?'参考帧 ':declared?'执行帧 ':media?'物理帧 ':'分析帧 ')+M.fmt(time)+' s'+(native===null?'':' · 视频时间差 '+M.fmt((native-time)*1000,0)+' ms')+(rate?' · 实际输出 '+M.fmt(rate,1)+' 帧/秒':step?' · 模型更新 '+M.fmt(1/step,1)+' 帧/秒':'');
  }
  function localEmfFrame(frame){
    const local=window.REVIEW_EMF_LOCAL?.[state.clip?.id];
    if(!local||local.bundle!==state.resultBundleUrl)return null;
    const candidate=local.frames[String(frame?.cameras?.[0]?.deviceNs)];
    return candidate&&Math.abs(candidate.timeS-M.frameTime(frame))<1e-6?candidate:null;
  }
  async function paintAlignment(frame,token){
    const canvas=$('alignmentPreview'),ctx=canvas.getContext('2d'),badge=$('alignmentBadge'),status=$('alignmentStatus'),legend=$('alignmentLegend');
    const selected=alignmentSelection(),mode=selected.method;
    $('alignmentTitle').textContent=selected.label;
    const high=activeSource30();
    const identity=JSON.stringify([state.clip?.id,state.resultBundleUrl,state.trackId,selected.stage,mode,selected.media?.url,state.targetPreview?.targetRevision,state.dirtyMethods.has(mode),high?.bundle.samplingIdentitySha256]);
    const clear=()=>{ctx.clearRect(0,0,960,540);ctx.fillStyle='#0b121b';ctx.fillRect(0,0,960,540);};
    const shown=time=>{alignmentDisplayedFrame=frame;alignmentMediaTime=Number.isFinite(time)?time:null;updateAlignmentTime(frame);};
    const pending=reason=>{sourceNodeVideo?.pause();target05Video?.pause();drawnMediaRow=null;clear();shown();badge.textContent=(!selected.media&&selected.emptyLabel)||'待计算';status.textContent=(!selected.media&&selected.emptyReason)||reason||'';legend.textContent='';};
    if(identity!==alignmentIdentity){alignmentIdentity=identity;drawnMediaRow=null;clear();alignmentDisplayedFrame=null;alignmentMediaTime=null;sourceNodeVideo?.pause();target05Video?.pause();}
    if(selected.stage==='source_physics'&&mode==='source04_abc'&&!selected.media){pending();return;}
    if(selected.media&&selected.media.clip===state.clip?.id){
      target05Video?.pause();
      const media=selected.media,rows=media.frames||[];
      const time=sourcePlayer?.available()&&Number.isFinite(nativeSourceTime)?nativeSourceTime:
        state.playing&&Number.isFinite(fallbackPlaybackTime)?fallbackPlaybackTime:M.frameTime(frame||{});
      const lookup=(value,column)=>{let lo=0,hi=rows.length;while(lo<hi){const mid=(lo+hi)>>>1;if(rows[mid][column]<=value+1e-8)lo=mid+1;else hi=mid;}return lo-1;};
      const index=lookup(time,0),row=rows[index];
      const maxHold=media.maxHold||.015;
      if(!Number.isFinite(time)||!row||!row[2]||time-row[0]>maxHold+1e-8||time>media.sourceEndS+1e-8){
        sourceNodeVideo?.pause();pending(selected.label+'在此时刻没有匹配输出；不延长最后一帧。');return;
      }
      if(sourceNodeVideoUrl!==media.url){
        sourceNodeVideo?.pause();sourceNodeVideo=document.createElement('video');
        sourceNodeVideo.preload='auto';sourceNodeVideo.muted=true;sourceNodeVideo.playsInline=true;
        sourceNodeVideo.src=media.url;sourceNodeVideoUrl=media.url;sourceNodeSeekAt=-Infinity;
      }
      const video=sourceNodeVideo;
      const draw=()=>{
        if(token!==state.paintToken||video!==sourceNodeVideo||video.readyState<2||video.seeking)return;
        const playing=state.playing&&!video.paused;
        const displayed=playing?rows[lookup(video.currentTime,1)]:row;
        if(!displayed?.[2]||(!playing&&Math.abs(video.currentTime-row[1])>.004)||
           (playing&&Math.abs(displayed[0]-time)>.16))return;
        if(playing&&drawnMediaRow===displayed)return;
        drawnMediaRow=displayed;
        const fit=M.containRect(video.videoWidth||960,video.videoHeight||540,960,540);
        clear();ctx.drawImage(video,fit.x,fit.y,fit.width,fit.height);shown(displayed[0]);
        const referenceTail=displayed[3]==='reference';
        const referenceControl=Number.isFinite(media.referenceContinuationSourceS)&&displayed[0]>=media.referenceContinuationSourceS;
        badge.textContent=referenceTail?'原始手物参考':media.geometric?'几何参考':'已有实际执行';
        status.textContent=selected.label+' · '+(referenceTail?'实际执行已结束 · 此时段显示原始手物参考':
          media.originalPoseReplay?'从初态按原始手姿完成 Isaac 回放':
          referenceControl?'原始手姿续跑 · Isaac 实际执行':media.diagnostic?'原生诊断回放，范围见报告':
          media.geometric?'源几何参考，非动力学':media.completedFullSource?'完整实际执行，保真与任务验收另列':
          '已有实际执行，范围见报告')+' · 冻结源 '+media.sourceID;
        if(media.kind==='abc_native_hand'){
          badge.textContent=media.completedFullSource?'C · 完整执行':'C · 已执行片段';
          legend.textContent='C 实测手物位姿回放 · '+(media.diagnostic?'验收未通过':'验收通过');return;
        }
        if(media.kind?.startsWith('target_')){
          badge.textContent=media.geometric?'重定向几何参考':'Isaac实际执行';
          status.textContent=selected.label+' · '+(media.geometric?'命名29维目标的实体模型预览，未执行动力学':'原生PhysX状态与实际接触已记录；任务验收另列');
          legend.textContent=media.videoRendering||'目标机器人视角；几何输出与物理结果分别记录。';return;
        }
        legend.textContent=(media.viewpointLabel||'仿真观察视角')+'；按视频原比例等比显示。人体左手形态代理；补全／修正与实际执行分别保存。';
      };
      const sync=()=>{
        if(token!==state.paintToken||video!==sourceNodeVideo||video.readyState<1)return;
        if(!state.playing){
          video.pause();
          if(Math.abs(video.currentTime-row[1])>.003)video.currentTime=row[1];
          else draw();
          return;
        }
        const next=rows[index+1];
        const sourceStep=next?.[2]?next[0]-row[0]:0;
        const mediaStep=sourceStep>0&&sourceStep<=maxHold+1e-6?next[1]-row[1]:0;
        const ratio=mediaStep>0?mediaStep/sourceStep:1;
        const target=row[1]+(mediaStep>0?Math.min(mediaStep,(time-row[0])*ratio):0);
        const error=target-video.currentTime,now=performance.now();
        if(!video.seeking&&(video.paused&&Math.abs(error)>.025||Math.abs(error)>.14&&now-sourceNodeSeekAt>350)){
          sourceNodeSeekAt=now;video.currentTime=target;
        }
        const rate=Number($('speed').value)||1;
        video.playbackRate=rate*ratio*Math.max(.92,Math.min(1.08,1+1.2*error));
        if(video.paused&&!video.ended)void video.play()?.catch(()=>{});
        draw();
      };
      video.onseeked=draw;video.onloadeddata=sync;sync();return;
    }
    if(!frame||sourcePlayer?.available()&&beforeFirstMethodFrame){pending('当前时刻尚无该节点输出，不提前显示未来帧。');return;}
    const trace05=selected.media||preparedSourceOnly?null:window.REVIEW_TARGET05_TRACE?.clips?.[state.clip?.id];
    const render05=selected.media||preparedSourceOnly?null:(trace05?.render||window.REVIEW_TARGET05_RENDERS?.clips?.[state.clip?.id]||null);
    if((trace05||render05)&&['retarget','physics'].includes(selected.stage)){
      let saved=null;
      if(mode){try{const entry=methodFrame(mode,frame);saved=entry?.frame?.overlays?.[mode]||null;}catch{saved=null;}}
      if(!saved?.valid){
        const render=render05;
        if(!render?.url){
          sourceNodeVideo?.pause();drawnMediaRow=null;clear();shown();badge.textContent='待计算';
          status.textContent='05 目标手尚无已记录的仿真执行画面（需先运行目标手 PhysX 执行）。';
          legend.textContent='本次 05 只有几何与 PhysX 状态记录，没有相机画面；状态轨迹见 05 节点详细。';
          ctx.fillStyle='#aabace';ctx.font='22px system-ui';ctx.textAlign='center';ctx.fillText('05 暂无仿真执行画面',480,270);
          return;
        }
        const times=render.frameTimes||[],now=M.frameTime(frame||{});
        let lo=0,hi=times.length;
        while(lo<hi){const mid=(lo+hi)>>>1;if(Number(times[mid])<=now+1e-8)lo=mid+1;else hi=mid;}
        const index=Math.max(0,Math.min(times.length-1,lo-1)),fps=Number(render.fps)||30;
        if(target05VideoUrl!==render.url){
          target05Video?.pause();target05Video=document.createElement('video');
          target05Video.preload='auto';target05Video.muted=true;target05Video.playsInline=true;
          target05Video.src=render.url;target05VideoUrl=render.url;
        }
        sourceNodeVideo?.pause();drawnMediaRow=null;
        const video=target05Video;
        const clampTime=()=>Math.max(0,Math.min(index/fps,(Number.isFinite(video.duration)&&video.duration>0?video.duration-.033:index/fps)));
        // The 05 frame is a recorded 30 Hz control step, so the picture carries its
        // own rate stamp; the strip below repeats it as "执行帧 … 实际输出 30.0 帧/秒".
        const stamp05=()=>{
          const label='05 执行回放 · '+M.fmt(fps,0)+' FPS · 帧 '+String(index+1)+'/'+String(times.length||render.frames||0);
          ctx.save?.();
          ctx.font='18px system-ui';ctx.textAlign='left';
          ctx.fillStyle='rgba(11,18,27,.78)';ctx.fillRect(12,12,Math.min(940,26+11*label.length),32);
          ctx.fillStyle='#8bd6ef';ctx.fillText(label,22,34);
          ctx.restore?.();
        };
        const draw=()=>{
          if(token!==state.paintToken||video!==target05Video||!(video.readyState>=2)||video.seeking)return;
          const fit=M.containRect(video.videoWidth||render.width||960,video.videoHeight||render.height||540,960,540);
          clear();ctx.drawImage(video,fit.x,fit.y,fit.width,fit.height);shown(Number(times[index]));
          stamp05();
        };
        const failed=()=>{
          if(token!==state.paintToken||video!==target05Video)return;
          clear();badge.textContent='05 仿真执行';
          status.textContent='05 画面无法解码：'+String(render.url);
          legend.textContent='该 MP4 未能在此浏览器解码（需要 H.264/avc1 流）；帧数据仍在，见 05 节点详细。';
          ctx.fillStyle='#ff8a8a';ctx.font='22px system-ui';ctx.textAlign='center';ctx.fillText('05 画面无法解码',480,270);
        };
        video.onseeked=draw;video.onloadeddata=draw;video.onloadedmetadata=draw;
        video.onerror=failed;video.onstalled=failed;
        badge.textContent='05 仿真执行 · '+M.fmt(fps,0)+' FPS';
        status.textContent=render.label+' · '+(trace05?'04 '+String(trace05.sourceJobID)+' 任务 → 05 '+String(trace05.geometryID):'05 执行 '+String(render.executionId)+'（'+String(render.method)+'）');
        legend.textContent='画面由 05 真实 PhysX 关节与杯状态绘制成实体网格离线视图（非 RTX 相机），每帧对应 1 个 30 Hz 控制步；05 任务判定：'+(render.physicalPass?'通过':'未通过（未形成握持）')+'。状态轨迹见 05 节点详细。';
        shown(Number(times[index]));
        if(state.playing){
          const error=clampTime()-video.currentTime;
          if(!video.seeking&&(Math.abs(error)>.14||(video.paused&&Math.abs(error)>.03)))video.currentTime=clampTime();
          video.playbackRate=Number($('speed').value)||1;
          if(video.paused&&!video.ended)void video.play()?.catch(()=>{});
          draw();
        }else{
          video.pause();
          if(Math.abs(video.currentTime-clampTime())>.004)video.currentTime=clampTime();else draw();
        }
        return;
      }
    }
    if(!mode){pending('当前节点尚无可在此显示的同帧输出，已有回放与产物见当前节点分窗。');return;}
    const recorded=frame.recordedPerception?.[mode];
    if(touchscale()&&Object.values(touchMethods).includes(mode)){
      const path=cameraUrl(cameraData(frame,0),false,state.source);
      const image=path?await loadImage(path):null;
      if(token!==state.paintToken)return;
      if(!image){pending('当前头部画面尚不可读取。');return;}
      clear();ctx.drawImage(image,0,0,960,540);shown();
      badge.textContent=recorded?.valid?'30 Hz':'本帧无估计';
      status.textContent=recorded?.valid?methodInfo(mode).label:'当前曝光暂无有效结果';
      legend.textContent='';
      if(!recorded?.valid)return;
      ctx.save();ctx.scale(960/image.naturalWidth,540/image.naturalHeight);
      for(const line of recorded.previewLines||[])drawPolyline(ctx,line,'#75edc2',3,false);
      if(recorded.handPoints2d)drawSkeleton(ctx,recorded.handPoints2d,recorded.handEdges,'#b79be8',3);
      ctx.restore();return;
    }
    if(recorded?.wristLocalPoints){
      clear();drawLocalShape(ctx,recorded.wristLocalPoints,960,540);shown();
      badge.textContent='同录制 EMF/FABRIK';status.textContent='当前帧的腕部局部手型';
      legend.textContent='按当前录制安装标定配准；此图不是全局相机腕姿。';return;
    }
    if(recorded?.previewLines){
      const url=cameraUrl(cameraData(frame,0),false,state.source),image=url?await loadImage(url):null;
      if(token!==state.paintToken)return;
      if(!image){pending('未找到当前录制的 CAM0 画面。');return;}
      clear();ctx.drawImage(image,0,0,960,540);ctx.save();ctx.scale(960/image.naturalWidth,540/image.naturalHeight);
      for(const line of recorded.previewLines)drawPolyline(ctx,line,'#75edc2',2,false);
      ctx.restore();shown();badge.textContent='同录制追踪估计';status.textContent='当前曝光帧的交互物体估计';
      legend.textContent='按录制当时的相机参数投影。';return;
    }
    if(preparedSourceOnly&&tracking30Ids.has(mode)&&!high&&!(isRegisteredSegment()&&segmentViews.has(mode))){
      if(ensureSegmentView(mode)){pending('正在读取该方法的逐帧结果…');return;}
      pending(isRegisteredSegment()?(segmentResult(mode)?.reason||'未计算'):'当前片段尚无匹配的 30 Hz 轨迹。');return;}
    const chosen=methodFrame(mode,frame),methodSource=chosen.frame,overlay=methodSource?.overlays?.[mode];
    const sameTime=Number.isFinite(M.frameTime(methodSource||{}))&&Math.abs(M.frameTime(methodSource)-M.frameTime(frame))<1e-6;
    const device=frame.cameras?.[0]?.deviceNs,otherDevice=methodSource?.cameras?.[0]?.deviceNs;
    const sameSource=sameTime&&device!=null&&otherDevice!=null&&String(device)===String(otherDevice);
    if(!sameSource||state.dirtyMethods.has(mode)||targetRevisionMismatch(mode,chosen.bundle)){pending('当前选择没有匹配的同帧、同目标输出。');return;}
    if(mode==='human_emf'&&!overlay?.valid&&!high){
      const candidate=localEmfFrame(frame);
      if(candidate){
        clear();drawLocalShape(ctx,candidate.points,960,540);shown();badge.textContent='EMF 腕局部估计';
        status.textContent='同帧 EMF＋固定骨长 FABRIK · 相机腕位姿缺失';
        legend.textContent='使用本片段有效帧估计固定安装关系。局部手型可查看；全局定位仍标记缺失。';return;
      }
    }
    if(mode==='human_sdk'&&!overlay?.valid&&Array.isArray(methodSource.sdkLocalPoints)&&methodSource.sdkLocalPoints.length){
      clear();drawLocalShape(ctx,methodSource.sdkLocalPoints,960,540);shown();badge.textContent='原始腕局部输出';status.textContent='原始SDK腕局部手型；本帧未定位到相机。';legend.textContent='原始记录，不套用未知的全局定位。';return;
    }
    const robot=mode.startsWith('robot_');
    if(robot){
      const row=state.retarget?.tracks?.[state.trackId]?.frames?.find(r=>Number(r.index??r.frame_index)===state.frame),raw=row?.overlays?.[mode];
      const sameRobot=Number.isFinite(Number(row?.time_s))&&Math.abs(Number(row.time_s)-M.frameTime(frame))<1e-6&&M.savedRetarget(raw)&&M.savedRetarget(overlay)&&raw.conditionedObjectMethodId===state.trackId&&raw.jointValues.length===overlay.jointValues.length&&raw.jointValues.every((x,i)=>x===overlay.jointValues[i])&&raw.backgroundUrl&&overlay.backgroundUrl&&asset(raw.backgroundUrl,state.retarget)===asset(overlay.backgroundUrl,chosen.bundle);
      if(!sameRobot){pending('当前方法没有同帧、同轨迹的机械手输出。');return;}
    }
    if(!high&&(!overlay?.valid||robot&&(!M.savedRetarget(overlay)||overlay.conditionedObjectMethodId!==state.trackId||!supportedRobotTrack(mode)))){pending();return;}
    const background=overlay?.backgroundUrl&&(!high||$('showMesh').checked);
    const renderUrl=background?asset(overlay.backgroundUrl,chosen.bundle):cameraUrl(cameraData(methodSource,0),true,chosen.bundle);
    const image=renderUrl?await loadImage(renderUrl):null;if(token!==state.paintToken)return;
    if(!image){pending('当前节点结果画面尚不可读取。');return;}
    clear();ctx.drawImage(image,0,0,960,540);shown();
    const width=Number($('lineWidth').value),color=overlay?.color||methodInfo(mode).color||'#75edc2';
    if(!background){
      if(high)drawSource30Overlay(ctx,methodSource,overlay,color);
      else{
        drawContext(ctx,methodSource);drawSegmentSupport(ctx,overlay);
        for(const line of overlay.cupLines2d||[])drawPolyline(ctx,line,color,width,overlay.dashed||overlay.isLastKnown);
        drawSkeleton(ctx,overlay.handPoints2d,overlay.handEdges,color,width);drawSkeleton(ctx,overlay.robotPoints2d,overlay.robotEdges,color,width);
      }
    }
    badge.textContent=high?(overlay?.valid?'30 Hz':'本帧无结果'):'已有输出';
    const sample=isV7(mode)?high?.sidecar.frames[source30Index]:null;
    status.textContent=methodInfo(mode).label+' · '+(overlay?.valid?
      (overlay.note||readable(overlay.status||overlay.state)||'同帧候选')+(sample&&!sample.valid?' · 仅曝光候选，30 Hz 位姿缺失':''):
      isV7(mode)?v7GapLabel(overlay):'当前曝光无可用候选');
    const sup=isRegisteredSegment()?segmentViews.get(mode)?.support:null;
    legend.textContent=robot?'运动学输出':sup&&$('showPlane').checked?'桌面支撑：'+sup.source+(sup.localSupports?.length?' · 局部支撑 '+sup.localSupports.map(x=>x.id+' '+x.topHeightCm+' cm').join('、'):'')+(sup.restsOn?' · 起点 '+sup.restsOn.pre_contact+'，终点 '+sup.restsOn.post_release:''):'';
  }
  const timelineRates=new WeakMap();
  function methodRate(rows,bundle){
    const requested=bundle?.recordingFormat==='touchscale_rgbd'?30:bundle?.samplingContract?.requested_hz;
    if(Number.isFinite(requested)&&requested>0)return requested;
    if(timelineRates.has(rows))return timelineRates.get(rows);
    const gaps=[];
    for(let i=1;i<rows.length;i++){
      const dt=M.frameTime(rows[i])-M.frameTime(rows[i-1]);
      if(Number.isFinite(dt)&&dt>0)gaps.push(dt);
    }
    gaps.sort((a,b)=>a-b);
    const rate=gaps.length?1/gaps[Math.floor(gaps.length/2)]:null;
    timelineRates.set(rows,rate);return rate;
  }
  function methodRateLabel(rate){
    if(!Number.isFinite(rate)||rate<=0)return '';
    const value=Math.abs(rate-Math.round(rate))<.045?String(Math.round(rate)):rate.toFixed(1);
    return ' · '+value+' Hz';
  }
  function cardTimeline(id){
    if(isRegisteredSegment()&&!segmentViews.has(id))ensureSegmentView(id);
    if(isRegisteredSegment()&&segmentViews.has(id))return {rows:segmentRows(id),rate:30,bundle:state.source,bundleUrl:null};
    const high=isV7(id)?comparisonV7(id):comparisonSource30();
    if(high?.method===id)return {rows:high.entries,rate:30,bundle:high.bundle,high,
      bundleUrl:id==='human_emf'?high.index.handBundleUrl:high.index.objectBundleUrl};
    if(preparedSourceOnly&&tracking30Ids.has(id))return null;
    if(hand03Ids.includes(id)){
      const clean=hand03Bundle();
      return clean?.frames?.length?{rows:clean.frames,rate:clean.fps,pilot:clean,bundle:hand03Source()||state.bundle,
        bundleUrl:clean.sourceBundleUrl}:null;
    }
    if(source8Ids.includes(id)){
      const pilot=source8Bundle();
      return pilot?.frames?.length?{rows:pilot.frames,rate:pilot.summary.fps,pilot,bundle:state.bundle,
        bundleUrl:pilot.sourceBundleUrl}:null;
    }
    const snapshot=state.methodSnapshots.get(id),special=specialMethod(id),diagnostic=v2DiagnosticIds.includes(id)?v2DiagnosticBundle():null,
      learning=learningIds().includes(id)?learningBundle():null;
    const bundle=snapshot?.bundle||special?.bundle||diagnostic||learning||state.bundle||state.source;
    const rows=bundle?.frames?.length?bundle.frames:state.frames;
    const bundleUrl=snapshot&&snapshot.bundle===bundle?snapshot.resultBundleUrl:bundle===state.bundle?state.resultBundleUrl:null;
    return rows?.length?{rows,rate:methodRate(rows,bundle),bundle,bundleUrl}:null;
  }
  function v7GapLabel(overlay){
    const reason=overlay?.visualRejectionReason;
    if(reason==='acceleration_exceeds_continuous_motion_bound')return '无估计：加速度不连续';
    if(reason==='speed_or_axis_rate_exceeds_continuous_motion_bound')return '无估计：位移或转动不连续';
    if(reason==='stale_memory_conflicts_with_confirmed_visual_pose')return '无估计：预测与当前画面冲突';
    return '当前曝光无可用候选';
  }
  function sameCardExposure(a,b){
    return Number.isFinite(a)&&Number.isFinite(b)&&Math.abs(a-b)<1e-6;
  }
  function cardPlayback(id,time,displayed,timeline=cardTimeline(id)){
    if(!timeline)return {id,time,index:-1,frame:{...displayed,overlays:{}},bundle:state.bundle||state.source,reason:'missing'};
    const {rows,bundle,high,pilot}=timeline,i=M.frameAtTime(rows,time+1e-7),row=rows[i],
      methodTime=M.frameTime(row),age=time-methodTime;
    // Keep the scheduled sample until the next one, including explicit unknown
    // samples. Do not bridge long holes or borrow future exposures.
    const reasonBefore=age < -1e-6?'before':timeline.rate>0&&age>1.75/timeline.rate?'gap':'';
    let frame=high?row.frame:row;
    const sample=high?.sidecar.frames[i]||null;
    if(pilot){
      const base=bundle?.frames||[],k=M.frameAtTime(base,methodTime+1e-7),candidate=base[k];
      frame=sameCardExposure(M.frameTime(candidate||{}),methodTime)&&String(candidate?.cameras?.[0]?.deviceNs)===row.deviceNs?candidate:null;
    }
    const reason=reasonBefore||(!frame?'missing':'');
    let selected={frame:frame||displayed,bundle};
    if(!reason&&!high)selected=methodFrame(id,frame);
    else if(reason)selected={frame:{...(frame||displayed),overlays:{}},bundle};
    return {...timeline,...selected,id,time,index:i,methodTime,sample:reason?null:sample,reason};
  }
  function updateCardConfidence(card,id,o,sample,reason){
    // The only writer of a card's .method-confidence label: every branch sets title / level / tip, written once below.
    const out=card.querySelector('.method-confidence');if(!out)return;
    const pct=x=>Number.isFinite(Number(x))?Math.round(Number(x)*100)+'%':'—';
    let title='无结果',level='missing',tip='依据当前显示的原始方法帧和观测标记；没有独立标定的概率。';
    if(!reason&&!state.dirtyMethods.has(id)&&o?.valid===true){
      level='candidate';title='估计候选';
      const conf=o.confidence;
      if(conf&&Number.isFinite(Number(conf.score))){
        // Per-frame confidence from the method itself (02 S4 + touch v3): overall grade, then identity / position / tilt.
        const rel={fixed_in_hand_verified:'随手（两头核对）',in_hand_unverified:'随手（未核对）',static_no_contact:'静置（无接触）',
          static_verified:'静置（已核对）',static:'静置',free:'自由'}[conf.relation]||'';
        // Scores are uncalibrated (not probabilities); the tip says so.
        // A measured exposure says so; the hand / support relation only labels inferred exposures.
        const src={measured_both_eyes:'实测（双眼）',measured_one_eye:'实测（单眼）'}[conf.basis]||'';
        const how=src||rel;
        // 2026-11-30 (owner: 「直接百分比」): whole percentages in place of the grade words; a missing score shows —
        const pc=x=>x!==null&&x!==undefined&&Number.isFinite(Number(x))?Math.round(Number(x)*100)+'%':'—';
        title='置信度 '+pc(conf.score)+' · 身份 '+pc(conf.identity)+' / 位置 '+pc(conf.position)+' / 倾角 '+pc(conf.tilt)+
          (how?' · '+how:'')+(!src&&o.conditionalPrediction?' · 推断':'');
        level=conf.grade==='high'?'supported':'conditional';
        tip='方法逐帧给出的置信度（未标定，不是概率）：总 '+pct(conf.score)+'，身份 '+pct(conf.identity)+'，位置 '+pct(conf.position)+
          '，倾角 '+pct(conf.tilt)+(src&&rel?'；关系 '+rel:'')+
          (Number.isFinite(Number(conf.presenceRadiusM))?'；大致位置半径 '+Math.round(Number(conf.presenceRadiusM)*1000)+' mm':'');
      }else if(id==='human_emf'){
        title=sample?.valid?'目标时刻定位':sample?'曝光候选':'同曝光定位候选';
        if(sample&&!sample.valid)level='conditional';
      }else if(id==='human_emf_contact_8hz'){
        title='EMF 条件候选';level='conditional';
      }else if(hand03Ids.includes(id)){
        // 03 frame confidence = hand (finger) confidence x wrist confidence; both parts on hover.
        const c=Number(o.frameConfidence);
        if(o.uncleaned){title='未清洗 · 无逐帧置信度';level='conditional';}
        else{
          title=(o.kindLabel||'候选')+(Number.isFinite(c)?' · '+pct(c):'')+(o.badFrame?' · 坏帧':'');
          level=o.kind==='observed'&&c>=.5&&!o.badFrame?'supported':'conditional';
          if(Number.isFinite(c))tip='03 逐帧置信度（未标定，不是概率）＝手指 '+pct(o.handConfidence)+' × 腕 '+pct(o.wristConfidence);
        }
      }else if(id===v7Id&&o.status==='v7_stereo_checked_identity_refit'){
        title='双目核验 · 条件估计';level='supported';
        if(sample&&!sample.valid){title+=' · 网格缺失';level='conditional';}
      }else if(id===v7Id&&['v7_joint_window_refit','v7_joint_window_inferred'].includes(o.status)){
        title=o.status==='v7_joint_window_inferred'?'缺帧推断':'联合优化 · 条件估计';
        level='conditional';
      }else if(id===v7Id&&o.status==='v7_motion_gated_conditional_recovery'){
        title='条件恢复';level='conditional';
        if(sample&&!sample.valid)title+=' · 网格缺失';
      }else if(id==='object_contact_v6_fused'||isV7(id)){
        if(o.status==='offline_identity_gated_stereo'&&o.visualUpdateAccepted){title='双目支持';level='supported';}
        else if(o.status==='offline_static_multiview'){title='多帧支持';level='supported';}
        else if(/prediction|memory/.test(o.status||'')||o.visualUpdateAccepted===false){title='条件预测';level='conditional';}
        if(sample&&!sample.valid){title+=' · 网格缺失';level='conditional';}
        else if(sample?.interpolated){title+=' · 网格插值';level='conditional';}
      }else if(o.visualUpdateAccepted){title='视觉支持';level='supported';}
      else if(o.isLastKnown||o.visualUpdateAccepted===false){title='条件估计';level='conditional';}
      if(!(conf&&Number.isFinite(Number(conf.score)))&&isV7(id)&&sample&&!sample.valid&&!title.includes('网格缺失')){title+=' · 网格缺失';level='conditional';}
    }else if(state.dirtyMethods.has(id))title='旧目标结果';
    out.dataset.level=level;
    out.textContent='置信度：'+title;
    out.title=tip;
  }
  function drawMethodGeometry(ctx,id,info,overlay,mesh,width=Number($('lineWidth').value)){
    const color=id==='object_v5_posterior'?
      (overlay.visualUpdateAccepted?'#75edc2':overlay.contactState==='contact_changed_or_slip_risk'?'#d7a3ff':'#f6bf67'):
      (overlay.color||info.color);
    for(const line of overlay.cupLines2d||[])drawPolyline(ctx,line,color,width,overlay.dashed||overlay.isLastKnown||!overlay.valid);
    for(const line of overlay.ghostCupLines2d||[])drawPolyline(ctx,line,color,width,true);
    if(!mesh){
      drawSkeleton(ctx,overlay.handPoints2d,overlay.handEdges,color,width);
      drawSkeleton(ctx,overlay.robotPoints2d,overlay.robotEdges,color,width);
    }
    if(M.finitePoint(overlay.center2d)){
      const [x,y]=overlay.center2d;
      ctx.strokeStyle=color;ctx.lineWidth=2;ctx.beginPath();
      ctx.moveTo(x-5,y);ctx.lineTo(x+5,y);ctx.moveTo(x,y-5);ctx.lineTo(x,y+5);ctx.stroke();
    }
  }
  function downloadMethodVideo(id,info,progress){
    const timeline=cardTimeline(id),clip=state.clip.id;
    if(!hasSavedMethod(id)||state.dirtyMethods.has(id)||staleTargetMethod(id)||!timeline?.rate){
      throw new Error('当前方法没有可导出的视频结果。');
    }
    const settings=methodDrawOptions();
    const frames=timeline.rows.map(row=>{
      const time=M.frameTime(row);
      const playback=cardPlayback(id,time,row.frame||row,timeline);
      const {frame,bundle,reason,high,sample}=playback,overlay=frame.overlays?.[id];
      const local=id==='human_emf'&&!high&&!reason&&!overlay?.valid?localEmfFrame(frame):null;
      const base=cameraUrl(cameraData(frame,0),true,bundle);
      const mesh=settings.mesh&&!reason?asset(overlay?.backgroundUrl,bundle):'';
      return {
        async prepare(){
          const image=local?null:await loadImage(mesh);
          return {image:image||(local?null:await loadImage(base)),mesh:Boolean(image)};
        },
        draw(ctx,{image,mesh}){
          ctx.fillStyle='#0b121b';ctx.fillRect(0,0,960,540);
          if(local)drawLocalShape(ctx,local.points,960,540);
          else if(image){
            ctx.drawImage(image,0,0,960,540);
            if(!mesh){
              if(high)drawSource30Overlay(ctx,frame,overlay,overlay?.color||info.color,settings);
              else{
                drawContext(ctx,frame,settings);
                if(overlay)drawMethodGeometry(ctx,id,info,overlay,false,settings.width);
              }
            }
          }
          const exposure=M.frameTime(frame);
          const label=[clip+' · '+info.label,
            '方法 '+M.fmt(time)+' s'+(high&&Number.isFinite(exposure)?' · 曝光 '+M.fmt(exposure)+' s':''),
            local?'腕局部估计':!image?'画面不可读取':!overlay?.valid?
              (isV7(id)?v7GapLabel(overlay):'该帧无可用估计'):
              sample&&!sample.valid?'仅曝光候选 · 30 Hz 位姿缺失':
              sample?.interpolated?'对应 30 Hz 位姿为插值':''].filter(Boolean).join('  |  ');
          ctx.font='15px system-ui';ctx.textAlign='left';ctx.textBaseline='middle';
          const width=Math.min(ctx.measureText(label).width+22,960);
          ctx.fillStyle='#0b121bdd';ctx.fillRect(0,508,width,32);
          ctx.fillStyle='#e4eef7';ctx.fillText(label,10,524,940);
        }
      };
    });
    return window.ReviewMethodVideo.download({name:clip+'-'+id,fps:timeline.rate,frames,progress});
  }
  const cardDrawSettings=()=>['showPlane','showTag','showMesh','lineWidth'].map(id=>{
    const control=$(id);return control.type==='checkbox'?control.checked:control.value;
  }).join('|');
  function paintMethodFrameData(card,id,info,playback,overlay){
    if(!card.frameData)return;
    const {frame,bundle,bundleUrl,sample,high,pilot,reason,index,methodTime}=playback;
    const exposureTime=M.frameTime(frame);
    window.ReviewMethodFrameData.update(card.frameData,{id,group:info.group,clip:state.clip.id,frame,bundle,overlay,
      bundleUrl,sample,highIndex:sample?high.index:null,pilot,sameExposure:!reason,
      stale:state.dirtyMethods.has(id)||Boolean(overlay&&String(overlay.status).startsWith('旧目标结果')),
      displayIndex:index>=0&&!reason?index+1:null,displayTime:reason?playback.time:methodTime,exposureTime,
      beforeFirst:reason==='before',
      localEmf:id==='human_emf'&&!high&&!reason&&!overlay?.valid?localEmfFrame(frame):null});
  }
  async function paintFrame(){
    const token=++state.paintToken,high=activeSource30(),frame=displayedFrame();
    if(!frame){$('frameLabel').textContent='0 / 0';return;}
    const input=isInputStage(),native=Boolean(sourcePlayer?.available());
    const videoTime=native?nativeSourceTime:null;
    if(!native&&!state.playing)syncABCPlayback(M.frameTime(frame));
    const index=high?source30Index:state.frame,count=high?.entries.length??state.frames.length;
    $('frameRange').value=String(index);
    const abcMap=abcCameraMap();
    $('frameLabel').textContent=abcMap?(window.ReviewSourcePlayer.floorIndex(abcMap,nativeSourceTime,1)+1)+' / '+abcMap.length+' 原片':
      input&&native?'':String(index+1)+' / '+count;
    $('timeLabel').textContent=transportTimeLabel(frame,videoTime);
    const gap=frame.stereoDeviceDeltaMs??frame.deviceGapMs??frame.device_gap_ms??
      (frame.cameras?.length>=2&&frame.cameras[0].deviceNs&&frame.cameras[1].deviceNs
        ?Math.abs(Number(frame.cameras[0].deviceNs)-Number(frame.cameras[1].deviceNs))/1e6:null);
    if(!native)$('syncLabel').textContent=gap===null||!Number.isFinite(gap)?'':'双目设备时间差 '+M.fmt(gap,3)+' ms';
    $('syncLabel').style.color=gap>5?'var(--amber)':'var(--muted)';
    const step=analysisStep(),selection=alignmentSelection(),outputMedia=selection.media;
    const declaredHz=declaredPreviewRate(selection),outputFps=declaredHz||(outputMedia?M.previewFrameRate(outputMedia):null);
    $('sampleLabel').textContent=input?(native?'':'双目配对抽帧')
      :high?'方法输出 30 Hz · 对应真实曝光'
      :outputFps?('实际输出 '+M.fmt(outputFps,1)+' FPS'+(step?' · 上游参考 '+M.fmt(1/step,1)+' Hz':''))
      :document.body.classList.contains('pipeline-later')?'':step?('分析约 '+M.fmt(1/step,1)+' Hz'):'单帧记录';
    const rectifyLabel=$('rectifySource').parentElement;
    if(rectifyLabel)rectifyLabel.hidden=input&&!(state.source?.frames||state.baseFrames).some(f=>f.cameras?.some(c=>c?.virtualUrl));
    if(input&&touchscale()){
      paintImportedCameras(frame);
      $('syncLabel').textContent='';
      $('sampleLabel').textContent='30 Hz · 头部彩色时间基准';
    }else{
      setSourceImage(0,cameraData(frame,0),high?.bundle);setSourceImage(1,cameraData(frame,1),high?.bundle);
      if(touchscale()){
        $('syncLabel').textContent='';
        $('sampleLabel').textContent='30 Hz · 头部 RGB-D 参考';
      }
    }
    if(input){
      $('touchStrip').hidden=true;
      readInputHand(frame,videoTime??M.frameTime(frame));
      return;
    }
    drawLocalHand(frame);drawTouch(frame);updateFrameDetails();
    const alignment=paintAlignment(frame,token);
    const reviewTime=source30Pinned&&high?source30Entry().time_s:
      state.playing?(videoTime??fallbackPlaybackTime??source30Entry()?.time_s??M.frameTime(frame)):
      videoTime??source30Entry()?.time_s??M.frameTime(frame);
    const displaySettings=cardDrawSettings();
    await Promise.all([alignment,...[...$('methodGrid').children].map(async card=>{
      const id=card.dataset.method,info=methodInfo(id),timed=['tracking','hand'].includes(info.group);
      const playback=timed?cardPlayback(id,reviewTime,frame):null;
      const chosen=playback||methodFrame(id,frame),methodSource=chosen.frame,overlay=methodSource?.overlays?.[id],
        canvas=card.querySelector('canvas'),ctx=canvas.getContext('2d');
      let stamp=0;
      if(playback){
        const old=card.playbackKey,dirty=state.dirtyMethods.has(id);
        if(old&&old.rows===playback.rows&&old.bundle===playback.bundle&&old.index===playback.index&&old.reason===playback.reason&&
          old.settings===displaySettings&&old.dirty===dirty&&old.pilot===playback.pilot)return;
        card.playbackKey={rows:playback.rows,bundle:playback.bundle,index:playback.index,reason:playback.reason,settings:displaySettings,dirty,pilot:playback.pilot};
        stamp=card.paintStamp=(card.paintStamp||0)+1;
        card.dataset.methodFrame=playback.reason?'':String(playback.index+1);
        card.dataset.methodTime=playback.reason?'':String(playback.methodTime);
        card.dataset.methodRate=hasSavedMethod(id)&&playback.rate?String(playback.rate):'';
        const rate=card.querySelector('.method-rate');
        rate.textContent=card.resultHint+methodRateLabel(Number(card.dataset.methodRate))+
          (card.dataset.methodTime!==''&&card.dataset.methodRate?' · '+M.fmt(playback.methodTime)+' s':'');
        updateCardConfidence(card,id,overlay,playback.sample,playback.reason);
        paintMethodFrameData(card,id,info,playback,overlay);
      }
      const staleCard=()=>!card.isConnected||(playback?stamp!==card.paintStamp:token!==state.paintToken);
      if(physicsIds().includes(id)){
        const diagnostic=$('showPhysicsDiagnostics')?.checked!==false;
        const image=overlay?.valid?await loadImage(asset(diagnostic?overlay.diagnosticUrl:overlay.cleanUrl,chosen.bundle)):null;
        if(staleCard())return;
        ctx.clearRect(0,0,960,540);ctx.fillStyle='#0b121b';ctx.fillRect(0,0,960,540);
        if(image)ctx.drawImage(image,120,0,720,540);
        const unavailable=overlay?.status==='no_eligible_physics_input'||overlay?.status==='outside_valid_physics_window';
        const label=card.querySelector('.method-state');label.style.color=overlay?.motionTargetFidelityPass?'#8bd6ef':overlay?.physicalPass?'#83e3b3':unavailable?'#aabace':'#ffb69d';label.textContent=image?(overlay?.motionTargetFidelityPass?'动作目标保真 · 拿放未通过':overlay?.physicalPass?'任务修复通过 · 含大幅动作改动':'整段物理回放 · 动力学诊断'):(unavailable?'整段跳过：输入不全':'物理结果不可用');
        card.querySelector('.method-note').textContent=overlay?.note||'固定来源的已保存动力学结果';card.dataset.invalid=String(!image);return;
      }
      if(cleanSceneParents[id]){
        const render=overlay?.valid&&overlay.backgroundUrl?await loadImage(asset(overlay.backgroundUrl,chosen.bundle)):null;
        if(staleCard())return;
        ctx.clearRect(0,0,960,540);ctx.fillStyle='#0b121b';ctx.fillRect(0,0,960,540);
        const label=card.querySelector('.method-state'),note=card.querySelector('.method-note');
        if(sourcePlayer?.available()&&beforeFirstMethodFrame){card.dataset.invalid='true';label.textContent='当前视频时间尚无计算帧';note.textContent='不提前显示未来姿态。';return;}
        if(render){ctx.drawImage(render,0,0,960,540);card.dataset.invalid='false';label.textContent='纯场景 · 同帧运动学候选';note.textContent='与对应机械手方法使用同一物体轨迹；未重新求解，也未验证物理执行。';}
        else if(overlay?.wireframe){
          const width=Number($('lineWidth').value);
          for(const line of overlay.supportLines2d||[])drawPolyline(ctx,line,'#6bbd8b',1);
          for(const line of overlay.cupLines2d||[])drawPolyline(ctx,line,'#75edc2',width);
          drawSkeleton(ctx,overlay.robotPoints2d,overlay.robotEdges,info.color,width);
          card.dataset.invalid='false';label.textContent='线框 · 非实体网格';
          note.textContent='使用同一帧已保存机械手投影；'+(overlay.objectKnown?'物体与所选轨迹一致。':'同帧物体位姿未核验，未绘制物体。')+((overlay.supportLines2d||[]).length?'':'参考平面未提供。');
        }
        else{card.dataset.invalid='true';label.textContent=overlay?.valid?'纯场景图片不可用':'先计算对应机械手或等待纯场景渲染';note.textContent='不会显示其他片段、时刻、目标或物体轨迹的结果。';ctx.fillStyle='#aabace';ctx.font='22px system-ui';ctx.textAlign='center';ctx.fillText(label.textContent,480,270);}
        return;
      }
      if(id==='human_emf'&&!playback?.high&&!playback?.reason&&!overlay?.valid&&!state.dirtyMethods.has(id)){
        const candidate=localEmfFrame(methodSource);
        if(candidate){
          ctx.clearRect(0,0,960,540);drawLocalShape(ctx,candidate.points,960,540);
          card.dataset.invalid='false';card.querySelector('.method-state').textContent='EMF 腕局部估计';
          card.querySelector('.method-note').textContent='同帧 EMF＋FABRIK；缺少相机腕定位。';return;
        }
      }
      const background=await loadImage(cameraUrl(cameraData(methodSource,0),true,chosen.bundle));let image=background;const mesh=$('showMesh').checked&&overlay?.backgroundUrl;
      if(mesh)image=await loadImage(asset(overlay.backgroundUrl,chosen.bundle))||background;if(staleCard())return;ctx.clearRect(0,0,960,540);ctx.fillStyle='#0b121b';ctx.fillRect(0,0,960,540);if(image)ctx.drawImage(image,0,0,960,540);
      if(playback?.high&&!playback.reason){
        if(!mesh)drawSource30Overlay(ctx,methodSource,overlay,overlay?.color||info.color);
        card.dataset.invalid=String(!overlay?.valid);
        card.querySelector('.method-state').textContent=overlay?.valid?readable(overlay.status||overlay.state):
          isV7(id)?v7GapLabel(overlay):'当前曝光无可用候选';
        card.querySelector('.method-note').textContent=[overlay?.note||info.note||'',trackingEvidenceNote(overlay)].filter(Boolean).join(' ');
        return;
      }
      if(!mesh)drawContext(ctx,methodSource);
      if(playback?.reason==='before'||!playback&&sourcePlayer?.available()&&beforeFirstMethodFrame){ctx.fillStyle='#0b121b';ctx.fillRect(0,0,960,540);ctx.fillStyle='#aabace';ctx.font='22px system-ui';ctx.textAlign='center';ctx.fillText('当前视频时间尚无计算帧',480,270);card.querySelector('.method-state').textContent='等待首个已有计算帧；不提前展示未来姿态';return;}
      card.dataset.invalid=String(id.startsWith('robot_')?!M.savedRetarget(overlay):!overlay?.valid);const label=card.querySelector('.method-state'),note=card.querySelector('.method-note');label.style.color='';label.textContent=overlay?([overlay.graspHypothesis&&overlay.graspHypothesis!=='unknown'?readable(overlay.graspHypothesis):overlay.contactState?readable(overlay.contactState):null,readable(overlay.state||overlay.status||overlay.quality)].filter(Boolean).join(' · ')):(canComputeMethod(id)?'当前帧无结果':'当前帧没有该方法输出');note.textContent=id.startsWith('robot_')?M.retargetNote(overlay,overlay?.conditionedObjectMethodId?retargetTrackLabel(overlay.conditionedObjectMethodId):''):([overlay?.note||info.note||'',trackingEvidenceNote(overlay)].filter(Boolean).join(' '));if(id.startsWith('robot_')&&!M.savedRetarget(overlay)){
        if(String(overlay?.status||'').startsWith('旧目标结果')){/* Preserve the target-revision warning. */}
        else if(robotHandSource(id)!==state.handSource){label.textContent='手型选择不兼容';note.textContent=unavailableReason(id);}
        else if(!supportedRobotTrack(id)){label.textContent='物体轨迹不兼容';note.textContent=unavailableReason(id);}
        else if(!hasSavedMethod(id)){
          label.textContent='此方法尚未计算';
          const needsEmf=id==='robot_topo_emf'&&!hasSavedMethod('human_emf');
          note.textContent=needsEmf?'先计算当前片段的 EMF／FABRIK 手型，再点击此方法；需同帧 v5 离线物体轨迹。':'点击标题计算当前片段与所选输入；需同帧手型、物体与相机位姿。';
        }else{
          const hand=robotHandSource(id),reasons=[];
          if(!methodSource.overlays?.[hand]?.valid)reasons.push(hand==='human_emf'?'当前帧 EMF 派生手型不可用':'当前帧 SDK 全局手位姿未定位');
          if(methodSource.overlays?.[state.trackId]&&!methodSource.overlays[state.trackId].valid)reasons.push('当前帧物体位姿未确认');
          label.textContent=reasons.length?'当前帧未求解：'+reasons.join('；'):'当前帧没有已求解动作';
          if(reasons.length)note.textContent+='；'+reasons.join('；');
        }
      }if(overlay?.visualUpdateAccepted)label.style.color='var(--accent)';else if(overlay?.contactState==='contact_changed_or_slip_risk')label.style.color='#d8a5ff';if(overlay?.currentVisualCandidateReason==='Engineering silhouette fit gate failed')note.textContent='本帧视觉拟合未通过，保持修正前预测';
      if(state.methodSnapshots.has(id))note.textContent+='；独立保存来源：'+state.methodSnapshots.get(id).jobId;
      if(state.dirtyMethods.has(id))note.textContent+='；目标已修改，当前仍为旧结果，点击标题更新';
      if(id==='human_sdk'&&!overlay?.valid&&Array.isArray(methodSource.sdkLocalPoints)){
        drawLocalShape(ctx,methodSource.sdkLocalPoints,960,540);card.dataset.invalid='true';label.textContent='原始SDK腕局部手型 · 当前未定位到相机';note.textContent='仅显示原记录关节形状；此分窗不是相机视角叠加，也不是人体测量真值。';return;
      }
      if(!overlay||id.startsWith('robot_')&&!M.savedRetarget(overlay)){ctx.fillStyle='#101923cc';ctx.fillRect(0,0,960,540);ctx.fillStyle='#aabace';ctx.font='22px system-ui';ctx.textAlign='center';ctx.fillText(overlay?.valid===false?'本帧未生成机械手动作 · 查看下方状态':'当前帧没有对应结果',480,270);return;}
      drawMethodGeometry(ctx,id,info,overlay,mesh);
      if(!overlay.valid){ctx.fillStyle='#141a22cc';ctx.fillRect(9,10,Math.min(910,26*(String(overlay.status||'未知').length+2)),36);ctx.fillStyle='#e9ca94';ctx.font='17px system-ui';ctx.textAlign='left';ctx.fillText((overlay.isLastKnown||overlay.ghostCupLines2d?.length)?'最后已知位置 · 非当前位姿':readable(overlay.status)||'未合格估计',20,34);}
    })]);if(token===state.paintToken)renderMethodJobs();
  }
  function drawTouch(frame){const touch=frame.touch,counts=touch?.fingerDeltaCounts;$('touchStrip').hidden=!Array.isArray(counts);if(!Array.isArray(counts))return;const names=['拇指','食指','中指','无名指','小指'];$('touchStrip').innerHTML=counts.map((v,i)=>`<div class="touch-cell">${names[i]}<b class="mono">${M.fmt(v,1)}</b><div class="touch-bar"><span style="width:${Math.max(0,Math.min(100,Number(v)))}%"></span></div></div>`).join('')+`<span class="touch-caption">原记录触觉响应（counts，非N） · 可用时间 ${M.fmt(touch.available_s)} s</span>`;}
  function drawLocalShape(ctx,points,width,height){
    ctx.fillStyle='#101a27';ctx.fillRect(0,0,width,height);
    const projected=points.map(p=>Array.isArray(p)&&p.length>=3&&p.every(Number.isFinite)?[p[0]-.35*p[2],-p[1]+.25*p[2]]:null),valid=projected.filter(M.finitePoint);if(!valid.length)return;
    const xs=valid.map(p=>p[0]),ys=valid.map(p=>p[1]),x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys),scale=Math.min(width*.75/Math.max(x1-x0,.01),height*.75/Math.max(y1-y0,.01));
    const mapped=projected.map(p=>M.finitePoint(p)?[width*.12+(p[0]-x0)*scale,height*.12+(p[1]-y0)*scale]:null),edges=[];
    for(const [start,end]of [[1,4],[5,9],[10,14],[15,19],[20,24]]){edges.push([0,start]);for(let k=start;k<end;k++)edges.push([k,k+1]);}drawSkeleton(ctx,mapped,edges,'#7fc0ff',3);
  }
  const localHandView={yaw:-.55,pitch:.28,scale:1300,drag:null};
  const localHandNames=['wrist','thumb_metacarpal','thumb_proximal','thumb_distal','thumb_tip','index_metacarpal','index_proximal','index_intermediate','index_distal','index_tip','middle_metacarpal','middle_proximal','middle_intermediate','middle_distal','middle_tip','ring_metacarpal','ring_proximal','ring_intermediate','ring_distal','ring_tip','little_metacarpal','little_proximal','little_intermediate','little_distal','little_tip'];
  function localTactileSample(frame){
    const data=window.LOCAL_HAND_TACTILE,time=Number(frame.sdkSourceAvailableTime_s??frame.time_s);
    if(!data||state.clip?.session_id!==data.session||!Number.isFinite(time))return null;
    const samples=data.samples;let lo=0,hi=samples.length;while(lo<hi){const mid=(lo+hi)>>1;if(samples[mid].time_s<time-.030001)lo=mid+1;else hi=mid;}
    for(let i=lo;i<samples.length&&samples[i].time_s<=time+.030001;i++)if(samples[i].query_times?.some(t=>Math.abs(t-time)<=.000001))return samples[i];
    return null;
  }
  const recordedHandLabels={left:'左手',right:'右手'};
  let inputHand=null, inputSide='left';
  function selectRecordedHand(side){
    if(inputSide===side)return;
    inputSide=side;
    inputHand=null;
    if(isInputStage())paintFrame();
  }
  function setRecordedInputHands(hands){
    const select=$('localHandSide');
    if(!select)return;
    const available=hands.filter(hand=>recordedHandLabels[hand]);
    const side=available.includes(inputSide)?inputSide:available[0]||'left';
    select.replaceChildren(...available.map(hand=>new Option(recordedHandLabels[hand],hand)));
    select.hidden=available.length<2;
    select.value=side;
    const title=$('localHandSection').querySelector('h3');
    title.textContent=isInputStage()&&available.length===1?recordedHandLabels[side]+'手套 · 原始记录':'手套 · 腕部骨架与触觉';
    selectRecordedHand(side);
  }
  function inputPlayback(frame,time){
    return {clip:state.clip?.id,time,cameraDeviceNs:frame?.cameras?.[0]?.deviceNs,
      playing:state.playing,rate:Number($('speed').value)||1};
  }
  function emitInputPlayback(frame,time){
    if(isInputStage()&&Number.isFinite(time)&&typeof CustomEvent==='function')
      window.dispatchEvent?.(new CustomEvent('review-input-time',{detail:inputPlayback(frame,time)}));
  }
  function readInputHand(frame,time){
    const recording=state.clip?.session_id,clip=state.clip?.id;
    emitInputPlayback(frame,time);
    if(!recording||!Number.isFinite(time)||!/^https?:/.test(document.baseURI)){drawLocalHand(frame);return;}
    const hand=inputSide;
    const key=clip+':'+hand+':'+(state.playing?Math.floor(time*8):time.toFixed(3));
    if(inputHand?.key===key)return;
    if(inputHand?.clip!==clip||Math.abs(inputHand.time-time)>.2){
      drawLocalHand({time_s:time},{skeletonStatus:'正在读取手套记录…'});
    }
    const request={key,clip,time,loading:true};
    inputHand=request;
    const params=new URLSearchParams({id:recording,time:String(time),hand});
    fetch('/ego-capture/api/recorded-tactile?'+params,{cache:'no-store'})
      .then(async response=>{
        const data=await response.json();
        if(!response.ok||data.sessionId!==recording||data.sample?.hand!==hand)throw new Error('手套记录不可读取');
        return data.sample;
      }).then(sample=>{
        if(inputHand!==request||state.clip?.id!==clip||!isInputStage())return;
        request.sample=sample;
        request.loading=false;
        drawLocalHand({time_s:time},sample);
      }).catch(()=>{
        if(inputHand!==request||state.clip?.id!==clip||!isInputStage())return;
        request.loading=false;
        request.fallback=hand==='left';
        if(request.fallback)drawLocalHand(frame);
        else drawLocalHand({time_s:time},{gloveStatus:'右手原始记录不可读取。'});
      });
  }
  function drawLocalHand(frame,recorded=undefined){
    if(gloveMap?.editor&&gloveMap.editor.seg!==state.clip?.id)syncGloveMap();
    if(gloveMap?.editor&&Number.isFinite(frame?.time_s))gloveMap.editor.setTimeS(frame.time_s);
    if(gloveMap?.calib&&gloveMap.calib.seg!==state.clip?.id)syncGloveCalib();
    if(gloveMap?.calib&&Number.isFinite(frame?.time_s))gloveMap.calib.setTimeS(frame.time_s);
    if((gloveMap?.contact?.seg??null)!==gloveContactSeg())syncGloveContact();
    if(gloveMap?.contact?.setTime&&Number.isFinite(frame?.time_s))gloveMap.contact.setTime(frame.time_s);
    const pose=recorded?.skeleton_pose;
    const points=recorded===undefined?frame.sdkLocalPoints:pose?.positions_local;
    const present=Array.isArray(points)&&points.length>=5;
    if(handView.seg!==handViewSeg())syncHandView();
    if(handView.view&&Number.isFinite(frame?.time_s))handView.view.setTime(frame.time_s);
    $('localHandSection').hidden=!present&&!isInputStage()&&!handView.view;
    const ctx=$('localHand').getContext('2d');ctx.fillStyle='#101a27';ctx.fillRect(0,0,580,400);
    if(!present){
      const grid=recorded?.grid;
      if(isInputStage()&&grid?.[0]?.length){
        const size=Math.min(470/grid[0].length,340/grid.length);
        const left=(580-size*grid[0].length)/2,top=(400-size*grid.length)/2;
        grid.forEach((row,y)=>row.forEach((value,x)=>{
          ctx.fillStyle='hsl('+(181-value/5)+' 66% '+(13+value/3.8)+'%)';
          ctx.fillRect(left+x*size,top+y*size,size-1,size-1);
        }));
        $('localHandNote').textContent='触觉 '+M.fmt(recorded.timeS)+' s · '+grid.length+'×'+grid[0].length+' 原始通道 · '+(recorded.skeletonStatus||'');
        return;
      }
      ctx.fillStyle='#a9bfcd';ctx.font='20px system-ui';ctx.textAlign='center';
      ctx.fillText(recorded?.skeletonStatus||'此时刻无腕部骨架',290,203);ctx.textAlign='start';
      const rawPeak=recorded?.grid?.reduce((peak,row)=>Math.max(peak,...row),0);
      $('localHandNote').textContent=Number.isFinite(rawPeak)
        ?'触觉 '+M.fmt(recorded.timeS)+' s · 原始峰值 '+rawPeak+' counts'
        :recorded?.gloveStatus||'';
      return;
    }
    const cy=Math.cos(localHandView.yaw),sy=Math.sin(localHandView.yaw),cp=Math.cos(localHandView.pitch),sp=Math.sin(localHandView.pitch),scale=localHandView.scale*(isInputStage()?1.25:1);
    const project=(x,y,z)=>{const x1=cy*x+sy*z,z1=-sy*x+cy*z,y1=cp*y-sp*z1,depth=sp*y+cp*z1,factor=.6/Math.max(.18,.6+depth);return [290+x1*scale*factor,230-y1*scale*factor,depth,scale*factor];};
    const safePoints=points.map(p=>Array.isArray(p)&&p.length>=3&&p.every(Number.isFinite)?p:null),mapped=safePoints.map(p=>p?project(...p):null),edges=[];
    for(const [start,end] of [[1,4],[5,9],[10,14],[15,19],[20,24]]){edges.push([0,start]);for(let k=start;k<end;k++)edges.push([k,k+1]);}
    for(const [axis,color] of [[[.035,0,0],'#f48b80'],[[0,.035,0],'#8ee1a8'],[[0,0,.035],'#79baff']])drawPolyline(ctx,[project(0,0,0),project(...axis)],color,2);
    drawSkeleton(ctx,mapped,edges,'#7fc0ff',2);
    const sample=recorded===undefined?localTactileSample(frame):recorded;
    const layers=window.LocalTactileLayers,data=window.LOCAL_HAND_TACTILE;
    const poseTime=pose?.timeS??frame.sdkSourceAvailableTime_s??frame.time_s;
    let detail=recorded===undefined?'当前时刻无匹配触觉缓存':'此时刻无配对触觉';
    if(sample&&layers){
      const bytes=typeof sample.grid==='string'?atob(sample.grid):null;
      const grid=bytes?Array.from({length:23},(_,r)=>Array.from({length:20},(_,c)=>bytes.charCodeAt(r*20+c))):sample.grid;
      const fingerScores=sample.finger_scores||{};
      const sampleTime=sample.timeS??sample.time_s;
      const handSide=pose?.hand_side||'left';
      const pressureMatches=recorded===undefined||
        (sample.emf?.hand_side===(handSide==='left'?1:0)&&Math.abs(sampleTime-poseTime)<=.075);
      layers.setGlove({finger_scores:pressureMatches?fingerScores:{},
        baseline_ready:recorded===undefined?sample.baseline_ready:Object.keys(fingerScores).length>0,
        pressure:pressureMatches?grid:null,pressure_baseline:recorded===undefined?data?.pressure_baseline:sample.pressure_baseline});
      const tactile=layers.handTactileScores(),pressure=layers.handPressurePads(pose?.names||localHandNames,safePoints,handSide,{rawCounts:recorded!==undefined&&!sample.pressure_baseline});
      if($('localTactile').checked&&tactile?.baseline_ready){const fingers=['thumb','index','middle','ring','little'];for(let i=0;i<edges.length;i++){const node=edges[i][1],finger=fingers[node<=4?0:Math.min(4,1+Math.floor((node-5)/5))],value=tactile.rows[finger]||0;if(value>0)drawPolyline(ctx,[mapped[edges[i][0]],mapped[edges[i][1]]],layers.tactileColor(value,tactile.max),3+4*value/Math.max(1,tactile.max));}}
      if($('localPressure').checked&&pressure?.available)layers.drawPressurePadLayer(ctx,pressure,{project});
      if(recorded===undefined){
        const delta=(sampleTime-poseTime)*1000;
        detail='触觉记录 '+M.fmt(sampleTime)+'s · 与手型时间差 '+M.fmt(delta,1)+'ms · 压感圆垫 '+
          (pressure?.baseline_ready?pressure.drawn:'无静置基线')+($('localPressure').checked?'':'（已关闭）');
      }else if(pressureMatches&&Number.isFinite(sampleTime)){
        const rawPeak=grid?.reduce((peak,row)=>Math.max(peak,...row),0);
        detail='触觉 '+M.fmt(sampleTime)+' s';
        if(Number.isFinite(rawPeak))detail+=' · 原始峰值 '+rawPeak+' counts';
        if($('localPressure').checked&&pressure?.available)detail+=' · 触觉点 '+pressure.drawn+' 个'+(pressure.baseline_ready?'（减静置基线）':'（原始计数）');
      }
    }
    $('localHandNote').textContent=recorded===undefined
      ?'SDK记录时间 '+M.fmt(poseTime)+'s · '+detail+'。拖动旋转、滚轮缩放；圆垫位置为显示映射。'
      :'骨架 '+M.fmt(poseTime)+' s · '+detail;
  }
  function setupLocalHand(){
    const side=$('localHandSide');
    if(side)side.onchange=()=>selectRecordedHand(side.value);
    const canvas=$('localHand'),redraw=()=>{
      const frame=state.frames[state.frame];
      if(!frame)return;
      if(isInputStage()&&inputHand?.clip===state.clip?.id&&!inputHand.loading&&!inputHand.fallback){
        drawLocalHand({time_s:inputHand.time},inputHand.sample);
      }else if(!isInputStage()||!inputHand?.loading)drawLocalHand(frame);
    };
    canvas.onpointerdown=e=>{localHandView.drag={x:e.clientX,y:e.clientY};canvas.setPointerCapture(e.pointerId);};
    canvas.onpointermove=e=>{const drag=localHandView.drag;if(!drag)return;localHandView.yaw+=(e.clientX-drag.x)*.01;localHandView.pitch=Math.max(-1.5,Math.min(1.5,localHandView.pitch+(e.clientY-drag.y)*.01));drag.x=e.clientX;drag.y=e.clientY;redraw();};
    canvas.onpointerup=canvas.onpointercancel=()=>{localHandView.drag=null;};
    canvas.addEventListener('wheel',e=>{e.preventDefault();localHandView.scale=Math.max(400,Math.min(3000,localHandView.scale*Math.exp(-e.deltaY*.001)));redraw();},{passive:false});
    $('localHandReset').onclick=()=>{Object.assign(localHandView,{yaw:-.55,pitch:.28,scale:1300});redraw();};
    $('localTactile').onchange=redraw;$('localPressure').onchange=redraw;
  }
  // "原始数据及手套映射关系": the read-only view of the 01 glove touch map the 03 methods read (hand03-glove-map-view.js,
  // 03-owned; the bound version, e.g. v3) is loaded when its part is opened. The old 03 touch-site editor
  // (hand03-touch-map.js, 15 calibration touch sites) is retired (file kept, not mounted; owner 2026-11-30).
  var gloveMap={load:null,editor:null,calibLoad:null,calib:null};
  function gloveMapLoad(){
    if(window.EgoHand03GloveMapView)return Promise.resolve(true);
    if(!gloveMap.load)gloveMap.load=new Promise(resolve=>{
      const script=document.createElement('script');script.src='viewer/hand03-glove-map-view.js?v=1';
      script.onload=()=>resolve(Boolean(window.EgoHand03GloveMapView));
      script.onerror=()=>{gloveMap.load=null;script.remove();resolve(false);};
      document.head.append(script);
    });
    return gloveMap.load;
  }
  async function syncGloveMap(){
    if(typeof document==='undefined'||typeof document.querySelector!=='function')return;
    const editorPart=$('gloveEditorPart');
    if(!editorPart||!editorPart.open)return;
    const clip=state.clip,seg=clip?.id,recordingId=clip?.recordingId||clip?.recording_id||clip?.session_id;
    if(!seg||gloveMap.editor?.seg===seg)return;
    if(!await gloveMapLoad()){ $('gloveMapEditor').textContent='手套触觉映射视图未能加载。';return; }
    if(state.clip?.id!==seg||gloveMap.editor?.seg===seg)return;
    gloveMap.editor?.destroy?.();
    const view=window.EgoHand03GloveMapView.mount($('gloveMapEditor'),{recordingId});
    gloveMap.editor=Object.assign({seg},view&&typeof view==='object'?view:{});
  }
  // 03 hand-camera calibration check (read only; hand03-calibration.js, 03-owned), mounted when its part is opened.
  function gloveCalibLoad(){
    if(window.EgoHand03Calibration)return Promise.resolve(true);
    if(!gloveMap.calibLoad)gloveMap.calibLoad=new Promise(resolve=>{
      const script=document.createElement('script');script.src='viewer/hand03-calibration.js?v=11';
      script.onload=()=>resolve(Boolean(window.EgoHand03Calibration));
      script.onerror=()=>{gloveMap.calibLoad=null;script.remove();resolve(false);};
      document.head.append(script);
    });
    return gloveMap.calibLoad;
  }
  async function syncGloveCalib(){
    if(typeof document==='undefined'||typeof document.querySelector!=='function')return;
    const part=$('gloveCalibPart');
    if(!part||!part.open)return;
    const clip=state.clip,seg=clip?.id,recordingId=clip?.recordingId||clip?.recording_id||clip?.session_id;
    if(!seg||gloveMap.calib?.seg===seg)return;
    if(!await gloveCalibLoad()){ $('gloveCalibCheck').textContent='标定检查未能加载。';return; }
    if(state.clip?.id!==seg||gloveMap.calib?.seg===seg)return;
    gloveMap.calib?.destroy();
    const config=window.REVIEW_COMPUTE_API||{};
    gloveMap.calib=window.EgoHand03Calibration.mount($('gloveCalibCheck'),{recordingId,seg,apiBase:config.baseUrl,token:config.token,onSeek:seekGloveContact});
    {const f=state.frames.length?displayedFrame():null;if(f&&Number.isFinite(f.time_s))gloveMap.calib?.setTimeS?.(f.time_s);}   // start on the page's current frame
  }
  // 03 触觉接触 (read only; hand03-touch-contact.js, 03-owned) in the 时间轴 part (gloveTimelinePart), 2026-11-30:
  // shown only on the 03 node for a seg- segment whose 03 触觉快速 pointer has a contactTraceUrl; otherwise the part
  // stays hidden, without an error. The curve's vertical line follows the current frame (setTime); a click seeks.
  function gloveContactSeg(){
    const seg=state.clip?.id;
    return document.body?.dataset?.pipelineStage==='skeleton'&&typeof seg==='string'&&/^seg-[0-9a-f]{32}$/.test(seg)
      &&window.EgoHand03TouchContact?seg:null;
  }
  function seekGloveContact(time){
    if(!state.frames.length||!Number.isFinite(time))return;
    seekReviewSourceTime(time,{start:M.frameTime(state.frames[0]),end:M.frameTime(state.frames[state.frames.length-1])+0.001});
  }
  async function syncGloveContact(){
    if(typeof document==='undefined'||typeof document.querySelector!=='function')return;
    const part=$('gloveTimelinePart'),box=$('gloveMapTimeline');
    if(!part||!box)return;
    const seg=gloveContactSeg();
    if((gloveMap.contact?.seg??null)===seg)return;
    gloveMap.contact?.destroy?.();
    gloveMap.contact=seg?{seg}:null;part.hidden=true;box.replaceChildren();
    if(!seg)return;
    let ready=false;
    try{
      const reply=await fetch('viewer/computed/'+encodeURIComponent(seg)+'/manifest-03-hand03_touch_fast-30hz.json',{cache:'no-store'});
      ready=reply.ok&&Boolean((await reply.json())?.contactTraceUrl);
    }catch{ready=false;}
    if(gloveMap.contact?.seg!==seg||gloveContactSeg()!==seg||!ready)return;
    const view=window.EgoHand03TouchContact.mount(box,{seg,computedBase:'viewer/computed/',onSeek:seekGloveContact});
    gloveMap.contact=Object.assign({seg},view&&typeof view==='object'?view:{});
    part.hidden=false;
    const frame=state.frames.length?displayedFrame():null;
    if(frame&&Number.isFinite(frame.time_s))gloveMap.contact.setTime?.(frame.time_s);
  }
  // 03 原始 SDK 手 + MANO 手，双目视角 (read only; hand03-hand-view.js, 03-owned), owner 2026-11-30: on the 03 node for a
  // seg- segment with a 01 delivery (any 03 method or none) it takes the place of the wrist-local canvas card (that card
  // stays for the 01 node and for other clips). Dragging rotates both eyes together; 回到相机视角 resets.
  var handView={load:null,view:null,seg:null};
  function handViewSeg(){
    const seg=state.clip?.id;
    return document.body?.dataset?.pipelineStage==='skeleton'&&typeof seg==='string'&&/^seg-[0-9a-f]{32}$/.test(seg)?seg:null;
  }
  function handViewLoad(){
    if(window.EgoHand03HandView)return Promise.resolve(true);
    if(!handView.load)handView.load=new Promise(resolve=>{
      const script=document.createElement('script');script.src='viewer/hand03-hand-view.js?v=16';
      script.onload=()=>resolve(Boolean(window.EgoHand03HandView));
      script.onerror=()=>{handView.load=null;script.remove();resolve(false);};
      document.head.append(script);
    });
    return handView.load;
  }
  function setHandViewActive(on){
    const section=$('localHandSection');if(!section)return;
    section.classList.toggle('hand-view-active',on);
    const box=$('handViewBox');if(box)box.hidden=!on;
    for(const node of section.querySelectorAll(':scope > .shape-card, :scope > #localHandNote'))node.hidden=on;
  }
  async function syncHandView(){
    if(typeof document==='undefined'||typeof document.querySelector!=='function'||!$('localHandSection'))return;
    const seg=handViewSeg();
    if(handView.seg===seg)return;
    handView.seg=seg;handView.view?.destroy?.();handView.view=null;setHandViewActive(false);
    if(!seg)return;
    let ready=false;
    try{ready=(await fetch('viewer/computed/'+encodeURIComponent(seg)+'/manifest-01-delivery.json',{cache:'no-store'})).ok;}catch{ready=false;}
    if(!ready||handView.seg!==seg||!await handViewLoad()||handView.seg!==seg)return;
    const section=$('localHandSection');
    let box=$('handViewBox');
    if(!box){box=document.createElement('div');box.id='handViewBox';section.prepend(box);}
    handView.view=window.EgoHand03HandView.mount(box,{seg,computedBase:'viewer/computed/'});
    setHandViewActive(true);section.hidden=false;
    const frame=state.frames.length?displayedFrame():null;
    if(frame&&Number.isFinite(frame.time_s))handView.view.setTime(frame.time_s);
  }
  function setupGloveMap(){
    if(typeof document==='undefined'||typeof document.querySelector!=='function'||typeof document.createElement!=='function'||!$('gloveEditorPart'))return;
    if(!document.querySelector('link[data-glove-map]')){const css=document.createElement('link');css.rel='stylesheet';css.href='viewer/hand03-touch-map.css?v=1';css.dataset.gloveMap='1';document.head.append(css);}
    for(const id of ['gloveEditorPart','localHandDetails'])$(id)?.addEventListener('toggle',()=>syncGloveMap());
    if(!document.querySelector('link[data-glove-calib]')){const css=document.createElement('link');css.rel='stylesheet';css.href='viewer/hand03-calibration.css?v=5';css.dataset.gloveCalib='1';document.head.append(css);}
    for(const id of ['gloveCalibPart','localHandDetails'])$(id)?.addEventListener('toggle',()=>syncGloveCalib());
    // The contact curve sizes itself to its container: redraw when the 时间轴 part opens; follow node changes.
    $('gloveTimelinePart')?.addEventListener('toggle',()=>{const f=state.frames.length?displayedFrame():null;gloveMap.contact?.setTime?.(f?.time_s);});
    if(typeof MutationObserver==='function')new MutationObserver(()=>{syncGloveContact();syncHandView();}).observe(document.body,{attributes:true,attributeFilter:['data-pipeline-stage']});
  }
  function updateFrameDetails(){if(!state.frames.length)return;const f=displayedFrame();$('frameDetails').textContent=JSON.stringify({clip:state.clip.id,frame:activeSource30()?source30Index:state.frame,time_s:source30Entry()?.time_s??M.frameTime(f),cameras:f.cameras,overlays:f.overlays,sdkSourceAvailableTime_s:f.sdkSourceAvailableTime_s,sdkSourceAge_s:f.sdkSourceAge_s},null,2);}
  function renderDetails(){
    if(!state.clip||!state.bundle&&!state.source&&!state.frames.length){
      $('coverageTable').replaceChildren();$('evidenceLinks').replaceChildren();
      $('scopeNotes').textContent=!state.clip||!$('loading').hidden?'正在读取录制与缓存，尚无可展示的输入。':'当前没有可展示的片段输入，请检查加载信息。';return;
    }
    const methods=methodIds();$('coverageTable').innerHTML='<thead><tr><th>方法</th><th>当前片段</th><th>范围</th></tr></thead><tbody>'+methods.map(id=>`<tr><td>${esc(methodInfo(id).label)}</td><td>${esc(coverageStatus(id,methods))}</td><td>${esc(methodInfo(id).note)}</td></tr>`).join('')+'</tbody>';$('scopeNotes').innerHTML=(state.bundle?.methods?.object_v5_posterior?.usesFutureObservations?'<p><strong>当前默认是离线联合估计，使用整段后续画面；模型相机与遮挡补全均为估计，不代表已经具备实时跟踪或实测位姿。</strong></p>':'')+'<p>原始画面和当前方法均按所选片段的来源时间展示。手型／物体叠加使用同一CAM0虚拟120°投影，绿色网格为估计参照平面，不是实测桌边。</p><p>没有相机配准的片段只单独显示腕局部SDK手型，不把它冒充全局骨架。触觉单位为原始响应counts，尚不是标定牛顿力或精确皮肤触点。</p><p>闭环跟踪候选、几何重定向和真实机器人执行是不同证据。旧版本在历史记录中保留；新方法的更多输出不代表已获得精确真值。</p><p>'+esc((state.clip.limitations||[]).join(' '))+'</p>';$('evidenceLinks').innerHTML='<a href="viewer/clip-catalog.json">完整片段目录</a><a href="provenance.json">来源记录</a><a href="viewer/report.md">当前网页与计算结果</a><a href="report.md">历史项目结果</a>'+(state.clip.id==='normal-8'?'<a href="contact-track-v5/validation-final.json">闭环跟踪检查</a><a href="contact-track-v5/tracking-results.json">逐帧跟踪结果</a>':'');}
  function setFrame(index,{preserveRequest=false}={}){if(!state.frames.length)return;if(!preserveRequest)pendingFrameRequest=null;state.frame=Math.max(0,Math.min(state.frames.length-1,index));if(state.playing){state.playClock=performance.now();state.playSourceTime=M.frameTime(state.frames[state.frame]);}if(sourcePlayer?.available()){nativeSourceTime=M.frameTime(state.frames[state.frame]);sourcePlayer.seekSource(nativeSourceTime);}paintFrame();try{const params=new URLSearchParams(location.search);if(params.get('clip')!==state.clip.id)params.delete('sourceFrame');params.set('clip',state.clip.id);params.set('frame',String(pendingFrameRequest?.clip===state.clip.id?pendingFrameRequest.index:state.frame));history.replaceState(null,'',location.pathname+'?'+params.toString());}catch{/* File URL history is optional. */}}
  function abcCameraMap(){
    if(pipelinePreview?.stage==='source_physics'&&pipelinePreview.method==='source04_abc'&&sourcePlayer?.available())
      return sourcePlayer.getRecord().eyes[0].map;
    return null;
  }
  function saveABCFrame(sourceFrame){
    if(!abcCameraMap()||!Number.isInteger(sourceFrame))return;
    try{
      const params=new URLSearchParams(location.search);
      if(params.get('clip')!==state.clip.id||params.get('stage')!=='source_physics')return;
      if(params.get('sourceFrame')===String(sourceFrame)&&params.get('frame')===String(state.frame))return;
      params.set('sourceFrame',String(sourceFrame));params.set('frame',String(state.frame));
      history.replaceState(null,'',location.pathname+'?'+params.toString());
    }catch{/* Offline file URLs may have no history support. */}
  }
  function stepReviewFrame(delta){
    pause();
    const map=abcCameraMap();
    if(map){
      const at=window.ReviewSourcePlayer.floorIndex(map,nativeSourceTime??map[0][1],1);
      sourcePlayer.seekMedia(map[Math.max(0,Math.min(at+delta,map.length-1))][0]+.000001);
    }else setReviewFrame((activeSource30()?source30Index:state.frame)+delta);
  }
  function setReviewFrame(index){
    const high=activeSource30();
    if(!high){setFrame(index);return;}
    source30Index=Math.min(high.entries.length-1,Math.max(0,index));
    source30Pinned=true;pendingFrameRequest=null;
    const entry=high.entries[source30Index],eyes=entry.frame.cameras;
    state.frame=M.frameAtTime(state.frames,entry.time_s);
    if(sourcePlayer?.available()){
      if(!sourcePlayer.seekDevicePair?.(eyes?.[0]?.deviceNs,eyes?.[1]?.deviceNs))sourcePlayer.seekSource(M.frameTime(entry.frame));
    }
    void paintFrame();
    try{
      const params=new URLSearchParams(location.search);
      params.set('frame',String(state.frame));
      if(isV7(high.method))params.set('v7Frame',String(source30Index+1));
      else params.delete('v7Frame');
      history.replaceState(null,'',location.pathname+'?'+params.toString());
    }catch{/* The review clock is independent from the source link. */}
  }
  function syncABCPlayback(time){
    if(pipelinePreview?.stage==='source_physics'&&Number.isFinite(time))
      window.Source04FrameReview?.update(time,state.playing,Number($('speed').value)||1);
  }
  function pause(){if(state.playing&&abcCameraMap()&&Number.isFinite(nativeSourceTime))saveABCFrame(window.ReviewSourcePlayer.floorIndex(abcCameraMap(),nativeSourceTime,1));const at=window.REVIEW_UI?.getABCTransport?.().time;sourcePlayer?.pause();sourceNodeVideo?.pause();fallbackPlaybackTime=null;state.playing=false;syncABCPlayback(at);emitInputPlayback(displayedFrame(),at);$('play').textContent='▶ 播放';$('play').setAttribute('aria-label','播放');}
  function play(){source30Pinned=false;if(sourcePlayer?.available()){state.playing=true;prefetchAlignment();$('play').textContent='Ⅱ 暂停';$('play').setAttribute('aria-label','暂停');emitInputPlayback(displayedFrame(),window.REVIEW_UI.getInputReviewTime());sourcePlayer.play();return;}if(!state.frames.length)return;const high=activeSource30();if(high?source30Index===high.entries.length-1:state.frame===state.frames.length-1)setReviewFrame(0);state.playing=true;prefetchAlignment();state.playClock=performance.now();state.playSourceTime=source30Entry()?.time_s??M.frameTime(state.frames[state.frame]);$('play').textContent='Ⅱ 暂停';$('play').setAttribute('aria-label','暂停');emitInputPlayback(displayedFrame(),state.playSourceTime);requestAnimationFrame(tick);}
  function tick(now){if(!state.playing)return;const target=state.playSourceTime+(now-state.playClock)/1000*Number($('speed').value),index=M.frameAtTime(state.frames,target);fallbackPlaybackTime=target;syncABCPlayback(target);const high=activeSource30(),oldIndex=source30Index;if(high)source30Index=source30AtTime(high,target);const comparisonMoved=comparisonClockMoved(target);if(index!==state.frame||oldIndex!==source30Index||comparisonMoved){state.frame=index;paintFrame();}else if(alignmentSelection().media)paintAlignment(state.frames[index],state.paintToken);if(target>=(high?.entries.at(-1).time_s??M.frameTime(state.frames[state.frames.length-1]))){pause();return;}requestAnimationFrame(tick);}
  async function selectClip(id){
    const clip=state.clips.find(c=>c.id===id);if(!clip)return;
    if(unaligned(clip)){setNotice(clipName(clip)+' · '+unalignedNote,'warn');return;}
    $('workflowWorkspace')?.removeAttribute('data-no-workflow-clip');
    const token=++state.loadToken;
    const requestedParams=new URLSearchParams(location.search),v7Frame=requestedParams.get('v7Frame');
    pendingV7Frame=requestedParams.get('clip')===id&&requestedParams.get('stage')==='tracking'&&isV7(requestedParams.get('tracking'))&&/^[1-9][0-9]{0,7}$/.test(v7Frame||'')?{clip:id,index:Number(v7Frame)-1}:null;
    inputHand=null;sourceV7Views.clear();v7LoadKeys.clear();source30View=null;source30Index=0;source30Pinned=false;comparisonClockIndex=-1;pause();sourcePlayer?.load(null);syncSourceTransport();nativeSourceTime=null;paintAlignment(null,++state.paintToken);state.clip=clip;state.bundle=null;state.source=null;state.resultBundleUrl=null;state.frames=[];state.baseFrames=[];state.retarget=null;state.trackId='object_historical';state.computeJob=null;state.computeEpoch++;state.activeMethod=null;state.methodJobs={};state.methodSnapshots.clear();state.dirtyMethods.clear();state.targetSaving=false;state.targetJobMethods=[];state.targetPreview=null;state.publishedTarget=null;state.targetDraft=null;state.targetProfileSaved='white_cup_2';state.targetProfileDraft='white_cup_2';state.targetProfileEditEpoch++;state.targetDragging=false;targetPoseDraft=null;targetGesture=null;targetView={scale:1,x:0,y:0};state.targetPreviewToken++;paintTarget();state.trackSelectionExplicit=false;if(state.computePoll)clearTimeout(state.computePoll);renderCompute();state.frame=0;state.selected.clear();$('methodGrid').replaceChildren();setSourceImage(0,null);setSourceImage(1,null);$('touchStrip').hidden=true;$('localHandSection').hidden=true;$('frameLabel').textContent='0 / 0';$('loading').hidden=false;updateHeading();$('capabilities').innerHTML='';$('transport').setAttribute('aria-busy','true');if(typeof window.dispatchEvent==='function'&&typeof CustomEvent==='function')window.dispatchEvent(new CustomEvent('review-clip-changing',{detail:{clip:id}}));
    try{
      let bundle=null,source=null,retarget=null;
      state.librarySource=clip.isAce?'ace':'current';window.LegacyRecordingLibrary?.setSource?.(state.librarySource);renderLibrary();window.BatchClipSelection?.refresh?.();
      if(clip.registered_capture){
        const query=new URLSearchParams(segmentReference(id));
        // Aligned segments open from the 01 display cache (immutable static files); no decoding on request.
        const cached=clip.frameCache?.overlayUrl;
        const response=await fetch(clip.externalPreviewUrl||cached||'/api/workflow/input-preview?'+query,{cache:cached?'default':'no-store'});
        const input=await response.json();
        if(!response.ok)throw Error(input.error||'未找到当前录制预览');
        const ref=segmentReference(id);
        if(input.clip!==id||!Object.keys(ref).every(k=>input.segmentIdentity?.[k]===ref[k]))
          throw Error('返回的输入与录制片段不匹配');
        source=input;
        void loadSegmentResults(clip);
        if(clip.aligned&&input.frameCache==='missing')setNotice('显示缓存未生成 · 当前显示的是质检预览画面（约 5 Hz）','warn');
        if(clip.externalPreviewUrl&&input.externalTracking){
          const {slots,sidecar,trajectoryUrl}=input.externalTracking;
          if(sidecar.outputHz!==30||sidecar.frames.length!==slots.length)throw Error('外部录制时间轴不匹配');
          const entries=sidecar.frames.map((sample,i)=>({time_s:sample.time_s,frame:slots[i]}));
          sourceV7Views.set(newV7Id,{clip:id,method:newV7Id,bundle:input,sidecar,entries,
            frames:new Set(slots),revision:clip.segmentRevision,index:{objectBundleUrl:trajectoryUrl}});
        }
      }else{
        await loadLearningResults(id,token);
      }
      if(token!==state.loadToken)return;
      if(clip.isAce)bundle=learningBundle();
      if(M.hasHandComparison(clip)){try{await script(`viewer/frames-${id}.js`);bundle=window.REVIEW_CLIPS?.[id]||null;}catch{/* Keep the source view available when a method bundle is missing. */}}
      if(!source&&!bundle?.frames?.length&&!clip.isAce){const metadata=window.REVIEW_SOURCE_INDEX?.[id]||window.REVIEW_SOURCE_CLIPS?.[id];const path=metadata?.bundleScript||metadata?.sourceScript||clip.sourceScript||`viewer/source-${id}.js`;await script(path.startsWith('viewer/')?path:'viewer/'+path);source=window.REVIEW_SOURCE_CLIPS?.[id]||null;}
      if(id==='normal-8'&&bundle){try{await script('viewer/retarget-tracks/normal-8.js');retarget=window.REVIEW_RETARGET_TRACKS?.[id]||null;}catch{/* Current historical output remains explicitly identified until new data exists. */}}
      if(token!==state.loadToken)return;state.bundle=bundle;state.source=source;state.retarget=retarget;
      updateInputCameraLabels();
      state.baseFrames=(state.bundle?.frames||state.source?.frames||[]);state.frames=state.baseFrames;setTab(clip.isAce&&!bundle?.frames?.length?'videos':'frames');restoreMethodSelection();state.group=document.body.classList.contains('pipeline-mode')?({tracking:'tracking',skeleton:'hand',retarget:'retarget'}[document.body.dataset.pipelineStage]||'all'):'all';setControls();updateCapabilities();renderMethodControls();renderCards();let requestedTrack=requestedParams.get('clip')===id?requestedParams.get('track'):null;if(isRegisteredSegment(clip)&&(!requestedTrack||window.WORKFLOW_DEFAULT_TRACK)){requestedTrack=registryDefaultTrack();window.WORKFLOW_DEFAULT_TRACK=false;}const requestedFrame=requestedParams.get('clip')===id?Number(requestedParams.get('frame')):0;pendingFrameRequest=requestedParams.has('frame')&&requestedParams.get('clip')===id&&Number.isInteger(requestedFrame)&&requestedFrame>=0?{clip:id,index:requestedFrame}:null;state.trackSelectionExplicit=Boolean(requestedTrack&&trackIds().includes(requestedTrack)&&!unsupportedRobotTrackMethods.includes(requestedTrack));selectRetargetTrack(state.trackSelectionExplicit?requestedTrack:(state.retarget?.defaultTrackId||'object_historical'),{initial:true});setFrame(Number.isInteger(requestedFrame)&&requestedFrame>=0?requestedFrame:0,{preserveRequest:true});
      const requestedMethod=requestedParams.get('method');if(methodIds().includes(requestedMethod)){setMethodVisible(requestedMethod,true);renderMethodControls();}
      if(state.bundle?.methods?.object_v5_posterior&&state.bundle.methods.object_v5_posterior.available!==false)pendingFrameRequest=null;
      const params=new URLSearchParams(location.search);params.set('clip',id);params.set('track',state.trackId);params.set('frame',String(pendingFrameRequest?.clip===id?pendingFrameRequest.index:state.frame));try{history.replaceState(null,'',location.pathname+'?'+params.toString());}catch{/* File URLs may restrict history; selection remains functional. */}
      if(!clip.isAce&&!clip.registered_capture){await loadExistingResults(token);if(token!==state.loadToken)return;await loadSource8(id);if(token!==state.loadToken)return;await loadHand03(id);if(token!==state.loadToken)return;try{await script('viewer/emf-local-estimates.js');}catch{/* Optional local shape estimate. */}if(token!==state.loadToken)return;try{await loadSpecialBundle(id,token);}catch{/* Historical archive is optional; never substitute another clip. */}if(token!==state.loadToken)return;try{await loadV2Diagnostics(id,token);}catch{/* Optional diagnostic files are not a compute request. */}if(token!==state.loadToken)return;try{await loadCleanScenes(id,token);}catch{/* Optional visualizations never trigger a solve. */}if(token!==state.loadToken)return;try{await loadPhysicsResults(id,token);}catch{/* Optional physical evidence never starts computation. */}if(token!==state.loadToken)return;restoreMethodSelection();renderMethodControls();renderCards();renderDetails();paintFrame();}if(token!==state.loadToken)return;if(!clip.registered_capture){loadTargetPreview(0);loadSourceVideo(requestedParams);}if(clip.isAce){setTab(learningBundle()?'frames':'videos');updateCapabilities();paintFrame();}
    }catch(error){if(token!==state.loadToken)return;setNotice(error.message+'。现有方法视频仍可单独查看。','error');setControls();renderMethodControls();renderCards();renderVideos();renderDetails();}
    finally{if(token===state.loadToken){$('loading').hidden=true;$('transport').setAttribute('aria-busy','false');}}
  }
  function bind(){configureSourcePlayer();
    if($('learningProduct'))$('learningProduct').onchange=async()=>{
      const [clip,method]=$('learningProduct').value.split('|');if(!clip||!method)return;
      const params=new URLSearchParams(location.search);params.set('clip',clip);params.set('method',method);params.set('frame','0');
      try{history.replaceState(null,'',location.pathname+'?'+params.toString());}catch{}
      await selectClip(clip);setMethodVisible(method,true);setGroup('hand');$('methodGrid').scrollIntoView?.({block:'start'});
    };bindTargetEditor();if($('computeRetry'))$('computeRetry').onclick=()=>state.targetJobMethods.length===2?startBothHands():startMethodCompute(state.activeMethod,true);if($('computeCancel'))$('computeCancel').onclick=cancelCompute;if($('retargetTrack'))$('retargetTrack').onchange=()=>{state.trackSelectionExplicit=true;selectRetargetTrack($('retargetTrack').value);};for(const id of ['search','categoryFilter','coverageFilter'])$(id).addEventListener(id==='search'?'input':'change',renderLibrary);$('previousClip').onclick=()=>{const list=visibleClips(),i=list.findIndex(c=>c.id===state.clip?.id);if(i>0)selectClip(list[i-1].id);};$('nextClip').onclick=()=>{const list=visibleClips(),i=list.findIndex(c=>c.id===state.clip?.id);if(i>=0&&i+1<list.length)selectClip(list[i+1].id);};$('copyLink').onclick=()=>{if(abcCameraMap()&&Number.isFinite(nativeSourceTime))saveABCFrame(window.ReviewSourcePlayer.floorIndex(abcCameraMap(),nativeSourceTime,1));const params=new URLSearchParams(location.search);params.set('clip',state.clip.id);params.set('track',state.trackId);if(isV7(activeSource30()?.method))params.set('v7Frame',String(source30Index+1));try{history.replaceState(null,'',location.pathname+'?'+params.toString());$('copyLink').textContent='当前片段已固定';}catch{$('copyLink').textContent=state.clip.id;}setTimeout(()=>$('copyLink').textContent='固定此片段',1500);};for(const b of document.querySelectorAll('[data-tab]'))b.onclick=()=>setTab(b.dataset.tab);$('play').onclick=()=>state.playing?pause():play();$('previousFrame').onclick=()=>stepReviewFrame(-1);$('nextFrame').onclick=()=>stepReviewFrame(1);$('frameRange').oninput=()=>{pause();setReviewFrame(Number($('frameRange').value));};$('speed').onchange=()=>{sourcePlayer?.setRate(Number($('speed').value));if(state.playing){state.playClock=performance.now();state.playSourceTime=source30Entry()?.time_s??M.frameTime(state.frames[state.frame]);}emitInputPlayback(displayedFrame(),window.REVIEW_UI.getInputReviewTime());};for(const id of ['showPlane','showTag','showMesh','lineWidth'])$(id).oninput=paintFrame;$('rectifySource').oninput=()=>{pause();sourcePlayer?.setEnabled(!$('rectifySource').checked);syncSourceTransport();if($('rectifySource').checked)$('sourceVideoStatus').textContent='去鱼眼目前显示已有计算帧；取消勾选可恢复原始帧率视频。';else if(sourcePlayer?.getRecord())$('sourceVideoStatus').textContent='原始帧率 '+M.fmt(sourcePlayer.getRecord().eyes[0].fps,2)+' FPS · 960×540显示预览 · 未补帧';paintFrame();};$('groupTracking').onclick=()=>setGroup('tracking');$('groupHand').onclick=()=>setGroup('hand');$('groupRetarget').onclick=()=>setGroup('retarget');$('groupAll').onclick=()=>setGroup('all');$('computeBothHands').onclick=()=>startBothHands();$('showAllMethods').onclick=()=>setAllMethodsVisible(true);$('hideMethods').onclick=()=>setAllMethodsVisible(false);document.addEventListener('keydown',event=>{if(document.body.classList?.contains('legacy-view-active')||(preparedSourceOnly&&document.body.dataset.workspace==='capture'))return;if(['INPUT','SELECT','TEXTAREA'].includes(event.target.tagName)||event.target.isContentEditable||event.target.closest?.('.pipeline-input-events'))return;if(event.code==='Space'){event.preventDefault();state.playing?pause():play();}if(event.key==='ArrowLeft'||event.key==='ArrowRight'){event.preventDefault();stepReviewFrame((event.key==='ArrowLeft'?-1:1)*(event.shiftKey?10:1));}});}
  function showEmptyWorkflow(){
    ++state.loadToken;
    ++state.computeEpoch;
    pause();
    sourcePlayer?.load(null);
    state.clip=null;
    state.bundle=null;
    state.frames=[];
    $('workflowWorkspace').setAttribute('data-no-workflow-clip','');
    $('sessionLabel').textContent='';
    $('clipTitle').textContent='暂无可回放片段';
    $('clipInfo').replaceChildren();
    $('capabilities').replaceChildren();
    $('methodGrid').replaceChildren();
    $('loading').hidden=true;
    setSourceImage(0,null);
    setSourceImage(1,null);
    const url=new URL(location.href);
    url.searchParams.delete('clip');
    history.replaceState(null,'',url);
    setNotice('请在采集与处理登记片段。');
    window.dispatchEvent(new CustomEvent('review-clip-changing',{detail:{clip:null}}));
  }
  let publicationPoll=null;
  function watchInputPublications(){
    clearTimeout(publicationPoll);
    if(!state.clips.some(({publication})=>['queued','running'].includes(publication?.state)||
        ['queued','running'].includes(publication?.stereo?.state)))return;
    publicationPoll=setTimeout(async()=>{
      try{await refreshPreparedCatalog();}catch{watchInputPublications();}
    },1600);
  }

  async function refreshPreparedCatalog(){
    if(!preparedSourceOnly||!/^https?:/.test(document.baseURI))return;
    const response=await fetch('/api/workflow/catalog',{cache:'no-store'});
    if(!response.ok)throw Error('无法读取已登记的片段目录');
    const catalog=await response.json();
    // Recordings come only from the shared registry; the static external catalog is not a source.
    window.REVIEW_CATALOG=catalog;
    state.clips=listFromCatalog();
    const current=state.clip&&state.clips.find(clip=>clip.id===state.clip.id);
    const removed=state.clip&&!current;
    if(current)Object.assign(state.clip,{publication:current.publication,aligned:current.aligned,
      alignmentReason:current.alignmentReason,deliveryStatus:current.deliveryStatus,frameCache:current.frameCache});
    watchInputPublications();
    if(removed||$('workflowWorkspace').hasAttribute('data-no-workflow-clip')){
      const replacement=state.clips.find(clip=>isPreparedClip(clip)&&!unaligned(clip));
      if(replacement)void selectClip(replacement.id);
      else if(removed)showEmptyWorkflow();
    }
    renderLibrary();
    window.BatchClipSelection?.refresh?.();
    window.dispatchEvent(new CustomEvent('review-catalog-updated'));
  }
  async function boot(){try{
    try{await refreshPreparedCatalog();}catch{/* Historical static previews are available offline. */}
    state.clips=listFromCatalog();$('catalogCount').textContent=preparedSourceOnly?`${state.clips.length} 个已准备片段`:`${state.clips.filter(c=>!c.isAce).length} 段录制 · ${state.clips.filter(c=>c.isAce).length} ACE短片`;bind();renderLibrary();if(preparedSourceOnly&&!state.clips.length)showEmptyWorkflow();const initialSelection=state.loadToken;try{await script('viewer/api-config.js');}catch{}try{await script('viewer/saved-results.js');}catch{}try{await script('viewer/source-clips.js');}catch{/* Clip bundles can still be loaded by canonical names. */}if(!state.clips.length||(preparedSourceOnly&&state.loadToken!==initialSelection))return;const query=new URLSearchParams(location.search),hash=location.hash.slice(1),wanted=query.get('clip')||hash;const selected=state.clips.find(c=>c.id===wanted&&!unaligned(c))||state.clips.find(c=>!unaligned(c));
    if(selected)await selectClip(selected.id);
    else if(preparedSourceOnly)showEmptyWorkflow();}catch(error){setNotice(error.message,'error');}}
  window.EgoSegmentReference=segmentReference;
  $('targetObjectModel').onchange=chooseTargetModel;
  function allMethodsContext(){
    const track=['object_v5_posterior','object_v5_forward'].includes(state.trackId)?state.trackId:'object_v5_posterior';
    const displayMethods=state.clip?.isAce?[]:recomputableMethods.filter(id=>
      (state.targetProfileSaved!=='white_cup_1'||['object_v5_posterior','object_v5_forward'].includes(id))&&
      (!id.startsWith('robot_')||robotHandSource(id)===state.handSource)&&
      (id!=='robot_topo_emf'||track==='object_v5_posterior'));
    const methods=[...new Set(displayMethods.map(id=>id==='object_contact_v6_fused'?'object_contact_v6':id))];
    return {clip:state.clip?.id,methodIds:methods,retargetTrackId:track,
      busy:computationBusy()||state.targetSaving||!$('loading').hidden,
      skipped:methodIds().filter(id=>!displayMethods.includes(id)).map(id=>methodInfo(id).label)};
  }
  async function refreshBatchResults(clip){
    if(state.clip?.id!==clip)return;
    const token=state.loadToken,epoch=state.computeEpoch;
    const response=await computeRequest('/api/jobs?clip='+encodeURIComponent(clip));
    if(state.clip?.id!==clip||token!==state.loadToken||epoch!==state.computeEpoch)return;
    const latest=[...(response.jobs||[])].reverse().find(job=>job.clip===clip&&job.status==='complete'&&job.resultBundleUrl);
    if(!latest)return;
    state.methodSnapshots.clear();
    await useComputedResult({...latest,readOnlySaved:true},token,epoch);
  }
  setupLocalHand();
  setupGloveMap();
  $('retargetHand').onchange=()=>{const hand=$('retargetHand').value;if(!['human_sdk','human_emf'].includes(hand)||state.targetSaving||computationBusy()){$('retargetHand').value=state.handSource;return;}state.handSource=hand;renderRetargetControls();renderMethodControls();renderCards();renderCompute();paintFrame();};
  if($('showPhysicsDiagnostics'))$('showPhysicsDiagnostics').onchange=()=>paintFrame();
  window.REVIEW_UI={loadSource8,loadHand03,startMethodCompute,startBothHands,selectClip,setFrame,setGroup,selectRetargetTrack,loadTargetPreview,commitTarget,getSourcePlayer:()=>sourcePlayer,getTarget:()=>({preview:state.targetPreview,draft:state.targetDraft,dragging:state.targetDragging,profileDraft:state.targetProfileDraft,profileSaved:state.targetProfileSaved}),getState:()=>({clip:state.clip?.id,frame:state.frame,frames:state.frames.length,methods:methodIds(),displayed:activeMethodIds(),playing:state.playing,trackId:state.trackId,handSource:state.handSource,trackIds:trackIds(),nativeVideoAvailable:Boolean(sourcePlayer?.available()),nativeSourceTime,computeStatus:state.computeJob?.status,activeMethod:state.activeMethod,dirtyMethods:[...state.dirtyMethods]})};
  // The workbench consumes this read-only view rather than parsing captions.
  window.REVIEW_UI.getPipelineSnapshot=()=>({
    clip:state.clip?.id,clipLabel:state.clip?clipName(state.clip):null,
    clipStart:state.clip?.start_s,clipEnd:state.clip?.end_s,loading:!$('loading').hidden,sourceBundle:state.resultBundleUrl,
    targetRevision:currentTargetRevision(),targetModel:state.clip?.registered_capture
      ? (state.source?.clip===state.clip.id ? state.source.recordingMetadata?.objectId ?? null : null)
      : state.targetProfileSaved,
    recordingFormat:state.clip?.recording_format,
    externalObjectModel:state.source?.clip===state.clip?.id?(state.source?.externalObjectModel||state.source?.recordingMetadata?.objectModel):null,
    externalTrackingReport:state.source?.clip===state.clip?.id?state.source?.recordingMetadata?.reportUrl:null,
    trackId:state.trackId,handSource:state.handSource,frame:state.frame,
    frames:state.frames.length,computeStatus:state.computeJob?.status,
    methods:methodIds().map(id=>({id,label:methodInfo(id).label,group:M.methodGroup(id),
      saved:hasSavedMethod(id),computable:canComputeMethod(id),
      reason:unavailableReason(id,hasSavedMethod(id)),
      validFrames:state.frames.filter(f=>touchscale()?f.recordedPerception?.[id]?.valid===true:methodFrame(id,f).frame?.overlays?.[id]?.valid===true).length,
      localDisplayFrames:id==='human_emf'&&!state.dirtyMethods.has(id)?state.frames.filter(f=>localEmfFrame(f)&&!methodFrame(id,f).frame?.overlays?.[id]?.valid).length:0})),
    tracks:trackIds().map(id=>({id,label:retargetTrackLabel(id),
      computable:robotTrackMethods.includes(id),saved:hasTrackSource(id)}))
  });
  window.REVIEW_UI.getOutputPreviewData=(selection={})=>{
    const hand=selection.skeleton||state.handSource,track=selection.tracking||state.trackId;
    const sameTrack=track===state.trackId,revision=currentTargetRevision();
    const stale=state.dirtyMethods.has(track)||Boolean(revision&&revision!==(state.bundle?.targetRevision||'default'));
    const copyPoints=points=>Array.isArray(points)?points.map(p=>Array.isArray(p)?p.slice(0,3):null):null;
    const originalEdges=[];for(const [start,end]of [[1,4],[5,9],[10,14],[15,19],[20,24]]){originalEdges.push([0,start]);for(let k=start;k<end;k++)originalEdges.push([k,k+1]);}
    const sourceFrames=state.frames,step=Math.max(1,Math.ceil(sourceFrames.length/800));
    const indices=[...new Set([...sourceFrames.keys()].filter(i=>i%step===0||i===sourceFrames.length-1||i===state.frame))];
    const rows=indices.map(index=>{
      const frame=sourceFrames[index],candidate=methodFrame(hand,frame).frame?.overlays?.[hand];
      const object=sameTrack&&!stale?methodFrame(track,frame).frame?.overlays?.[track]:null;
      const sample=localTactileSample(frame),scores=sample?.finger_scores;
      let grid=null;if(sample?.grid){const bytes=atob(sample.grid);if(bytes.length===460)grid=Array.from({length:23},(_,r)=>Array.from({length:20},(_,c)=>bytes.charCodeAt(r*20+c)));}
      const original=copyPoints(frame.sdkLocalPoints||frame.overlays?.human_sdk?.localSDK25_m);
      const local=hand==='human_sdk'?original:!stale&&candidate?.valid?copyPoints(candidate.localSDK25_m||candidate.localPoints_m||candidate.handLocalPoints):null;
      const camera=cameraData(frame,0);
      return {index,time_s:M.frameTime(frame),handPoints:local,originalHandPoints:original,
        handStatus:candidate?.status||'not_computed',handCoordinateFrame:'wrist_local_m',
        handPoints2d:!stale&&candidate?.valid?copyPoints(candidate.handPoints2d):null,
        handEdges:hand==='human_sdk'?originalEdges:candidate?.handEdges||[],originalHandEdges:originalEdges,
        objectCenter:object?.valid?copyPoints([object.center_reference_m])?.[0]:null,
        objectLines2d:object?.valid?object.cupLines2d:null,objectStatus:object?.status||'not_available',
        backgroundUrl:camera?.virtualUrl?asset(camera.virtualUrl):null,
        pressures:scores?['thumb','index','middle','ring','pinky'].map(k=>Number.isFinite(Number(scores[k]))?Number(scores[k]):null):Array.isArray(frame.touch?.fingerDeltaCounts)?frame.touch.fingerDeltaCounts.slice():null,
        pressureGrid:grid,sensorTime_s:sample?.time_s??frame.touch?.available_s??null,
        sensorAge_s:sample?M.frameTime(frame)-sample.time_s:null};
    });
    const record=window.REVIEW_SOURCE_VIDEOS?.[state.clip?.id];
    return {clip:state.clip?.id,source:{bundle:state.resultBundleUrl,targetRevision:revision,session:state.clip?.session_id,
      frameCount:sourceFrames.length,sourceHandedness:'left',handMethod:hand,trackingMethod:track,
      handLabel:methodInfo(hand).label,handStatus:stale?'target_revision_mismatch':'source_bound',handCoordinateFrame:'wrist_local_m',
      stale,physicalSyncVerified:false},frames:rows,frameIndex:Math.max(0,indices.indexOf(state.frame)),
      handLabel:methodInfo(hand).label,handCoordinateFrame:'wrist_local_m',
      videos:record?.status==='verified'&&record.clip===state.clip?.id?record.eyes.map((eye,i)=>({label:'CAM'+i+' · 原始帧率片段预览',url:eye.url,timeMap:eye.map.map(row=>[row[1],row[0]])})):[]};
  };
  window.REVIEW_UI.refreshInputLibrary=renderLibrary;
  window.REVIEW_UI.setRecordedInputHands=setRecordedInputHands;
  window.REVIEW_UI.getInputReviewScope=()=>{
    const clip=state.clip,ref=clip&&segmentReference(clip.id);
    return ref&&isPreparedClip(clip)&&ref.recordingId===clip.session_id
      ?{ref,label:clip.display_id||clip.id,start:clip.start_s,end:clip.end_s}:null;
  };
  window.REVIEW_UI.getInputReviewTime=()=>{
    const frame=state.frames[state.frame];
    return sourcePlayer?.available()&&Number.isFinite(nativeSourceTime)?nativeSourceTime:
      frame?M.frameTime(frame):null;
  };
  function seekReviewSourceTime(time,scope){
    if(!scope||!Number.isFinite(time)||!state.frames.length)return;
    const target=Math.max(scope.start,Math.min(time,scope.end-0.000001));
    pause();
    if(sourcePlayer?.available()){
      const rows=sourcePlayer.getRecord().eyes[0].map;
      const before=window.ReviewSourcePlayer.floorIndex(rows,target,1);
      const after=rows[before+1];
      const closest=after&&Math.abs(after[1]-target)<Math.abs(rows[before][1]-target)?after:rows[before];
      sourcePlayer.seekMedia(closest[0]+0.000001);
      return;
    }
    const before=M.frameAtTime(state.frames,target),after=state.frames[before+1];
    const closer=after&&Math.abs(M.frameTime(after)-target)<Math.abs(M.frameTime(state.frames[before])-target);
    setFrame(closer?before+1:before);
  };
  window.REVIEW_UI.seekRecordedInputTime=time=>{if(isInputStage())seekReviewSourceTime(time,window.REVIEW_UI.getInputReviewScope());};
  window.REVIEW_UI.getABCTransport=()=>({time:sourcePlayer?.available()?nativeSourceTime:
    fallbackPlaybackTime??(state.frames[state.frame]?M.frameTime(displayedFrame()):null),playing:state.playing,rate:Number($('speed').value)||1});
  window.REVIEW_UI.seekABCSourceTime=time=>{
    if(pipelinePreview?.stage==='source_physics'&&state.clip)seekReviewSourceTime(time,{start:state.clip.start_s,end:state.clip.end_s});
  };
  window.REVIEW_UI.getRecordedInputPlayback=()=>inputPlayback(displayedFrame(),window.REVIEW_UI.getInputReviewTime());
  window.REVIEW_UI.setRecordedInputCameraLabels=value=>{recordedCameraLabels=value;updateInputCameraLabels();};
  window.REVIEW_UI.getRecordedInputAlignment=()=>state.source?.clip===state.clip?.id
    ? state.source?.alignment : undefined;
  window.REVIEW_UI.setPipelinePreview=selection=>{const next={stage:selection.stage,method:selection.method||null,label:selection.label,media:selection.media||null,emptyLabel:selection.emptyLabel||null,emptyReason:selection.emptyReason||null,outputHz:Number(selection.outputHz)>0?Number(selection.outputHz):null};if(JSON.stringify(next)===JSON.stringify(pipelinePreview))return;if(next.stage==='input')inputHand=null;const hadHigh=activeSource30();pipelinePreview=next;updateInputCameraLabels();setTimelineBounds();if(hadHigh!==activeSource30())renderCards();if(sourceNodeVideo)sourceNodeVideo.pause();if(!restoreV7Frame())paintFrame();};
  window.REVIEW_UI.setSource30MethodOutput=setSource30MethodOutput;
  window.REVIEW_UI.refreshMethodJobs=renderMethodJobs;
  window.REVIEW_UI.setV7Job=(clip,job,id=v7Id)=>{
    v7Jobs.set(clip+'|'+id+'|'+(job.targetRevision||currentTargetRevision()),job);
    if(state.clip?.id===clip)renderMethodJobs();
  };
  window.REVIEW_UI.refreshV7=async(clip,jobId,id=v7Id)=>{
    const base=comparisonSource30();
    if(base?.clip!==clip||base.method!==source30Methods.tracking)return false;
    await loadV7Comparison(base,id,true);
    return comparisonV7(id)?.index.jobId===jobId;
  };
  window.REVIEW_UI.selectPipelineMethod=id=>{
    if(!methodIds().includes(id))return false;
    setMethodVisible(id,true);setGroup(M.methodGroup(id));renderMethodControls();return true;
  };
  window.REVIEW_UI.selectHandSource=hand=>{
    if(!['human_sdk','human_emf'].includes(hand)||state.targetSaving||computationBusy())return false;
    state.handSource=hand;$('retargetHand').value=hand;
    renderRetargetControls();renderMethodControls();renderCards();renderCompute();paintFrame();return true;
  };
  window.REVIEW_UI.showPipelineFrames=()=>setTab('frames');
  window.REVIEW_UI.pausePlayback=pause;
  if(preparedSourceOnly)Object.assign(window.REVIEW_UI,{
    getPreparedRecordings,getPreparedRecordingId,getPreparedClipIds,selectPreparedRecording,refreshPreparedCatalog,
    inputPublication:clipId=>state.clips.find(clip=>clip.id===clipId)?.publication,
    getSegmentResult:id=>isRegisteredSegment()?segmentResult(id):null,
  });
  window.REVIEW_UI.setLibrarySource=value=>{state.librarySource=value==='ace'?'ace':'current';renderLibrary();window.BatchClipSelection?.refresh?.();};
  window.REVIEW_UI.getLibrarySource=()=>state.librarySource||'current';
  window.REVIEW_UI.getAllMethodsContext=allMethodsContext;
  window.REVIEW_UI.selectComputationTrack=id=>{if(['object_v5_posterior','object_v5_forward'].includes(id)){state.trackSelectionExplicit=true;selectRetargetTrack(id);}};
  window.REVIEW_UI.refreshBatchResults=refreshBatchResults;
  boot();
})();
