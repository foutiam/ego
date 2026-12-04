/* Pure selection/time helpers shared by the viewer and its targeted checks. */
(function (global) {
  'use strict';
  const definitions = {
    object_rgbd_mesh: {label:'RGB-D · 物体模型追踪',group:'tracking',color:'#75edc2',note:'头部相机坐标下的网格拟合候选。'},
    human_rgbd_landmarks: {label:'RGB-D · 视觉手部关键点',group:'hand',color:'#b79be8',note:'视觉手型和局部深度支持。'},
    object_contact_v7_new: {label:'V7 新版 · 双目候选＋手物联合约束',group:'tracking',color:'#ffd08f',note:'使用核验过的双目杯体遮罩生成候选。缺失与条件推断沿用独立标记。'},
    object_contact_s1_sam2gd: {label:'S1 · GPU SAM2.1＋文本检测遮罩＋V7求解',group:'tracking',color:'#f7a6e0',note:'GPU SAM 2.1 视频记忆遮罩，Grounding DINO 文本框用于初始化和重检测，干扰杯作竞争对象；求解沿用 V7。置信度未校准。'},
    object_contact_s2_fpose: {label:'S2 · FoundationPose 6D（S1遮罩＋MoGe深度）',group:'tracking',color:'#9fe0ff',note:'07 参数杯网格的 RGB-D 渲染比对跟踪；深度为按双目尺度对齐的 MoGe-2；RTS 平滑。杯轴自旋不可观；平移在持握期可能漂移。'},
    object_contact_s12_fused: {label:'S12 · S1轮廓＋S2深度／杯轴融合',group:'tracking',color:'#c3f59a',note:'S1 图像位置＋S2 视线距离与杯轴，RTS 平滑并剔除离群；不使用 08 支撑面。置信度未校准。'},
    object_contact_v7: {label:'V7 旧版 · 短窗口运动约束＋双向候选',group:'tracking',color:'#a7c2ff',note:'双目候选经过保留边缘检查，在原有速度和加速度上限内联合优化短窗口。缺帧位姿单独标为推断。'},
    object_contact_v6_fused: {label:'v6 融合 · 双目候选＋接触模式＋整段优化',group:'tracking',color:'#91f0f3',note:'前后向候选与整段路径优化；接触模式为假设，身份和精度未独立核验。'},
    object_shared_v2: {label:'统一 v2 · 主轨（诊断）',group:'tracking',color:'#67d5ed',note:'未通过身份与前后向门控时保持未知；不是已验收轨迹，不用于训练。'},
    object_v2_temporal_hypothesis: {label:'统一 v2 · 视觉时序候选',group:'tracking',color:'#6ecfff',note:'离线多候选时序选择；目标身份未独立验证，不是精确真值。'},
    object_v2_unconfirmed_visual: {label:'统一 v2 · 未确认视觉候选',group:'tracking',color:'#b6a1ff',note:'逐帧轮廓拟合候选，目标身份可能有误，仅供诊断。'},
    object_v2_if_grasped: {label:'统一 v2 · 条件随手候选',group:'tracking',color:'#ffbe70',note:'假定已抓住且无滑移时的有限预测；不证明物体接触或当前位姿。'},
    object_v2_if_stationary: {label:'统一 v2 · 条件静止候选',group:'tracking',color:'#c7c6a7',note:'假定物体保持静止时的候选；不代表实际静止。'},
    object_v5_previous: {label:'修复前v5 · 原始追踪结果', group:'tracking', color:'#f59ca3', archived:true, note:'同一录制的旧版本，保留用于同帧对照'},
    object_v5_contact_repair: {label:'上轮捏持修复 · 已确认局部回归', group:'tracking', color:'#e897a2', archived:true, note:'保留失败修复的原始轨迹和实际动作，用于同帧比较'},
    object_v5_offline_v9: {label:'离线联合 v9 · 保留回归对照', group:'tracking', color:'#b3a4ec', archived:true, note:'第55与222–223帧已发现杯口和深度回归；保留原始轨迹及实际动作'},
    human_sdk: {label:'原始数据输入 · SDK手型与既有定位', group:'hand', color:'#68b5ff', note:'SDK运动学25点是原始记录输入，不是本页新计算算法；相机全局定位为未合格估计。'},
    object_cad_silhouette_8hz: {label:'固定杯形 · 单目轮廓拟合（8 Hz 对照）',group:'tracking',color:'#a0cef7',note:'借鉴 FoundationPose 的模型驱动候选细化。只拟合左目完整轮廓，共享目标掩膜和相机配准；右目作留出检查。遮挡或证据不足时留空。'},
    human_emf_contact_8hz: {label:'EMF＋有界接触微调（8 Hz 对照）',group:'hand',color:'#f4bca4',note:'借鉴 ContactOpt 的接触约束。仅在已有抓持证据时做毫米级平移并保留骨长，触觉和杯形代理不等于指垫真值。'},
    human_emf_clean_v2: {label:'03 清洗手型 · 腕标签／EMF坏帧修补＋触觉接触（30 Hz）', group:'hand', color:'#8ff0d0', note:'基于 human_emf 的 30 Hz 结果：去除 cam1 腕标签偏移和突跳，按前后好帧插值缺失腕位，修补 EMF 指节坏帧（保持骨长），触觉经基线、滞回、最短时长和多指一致性得到逐指连续接触置信度。每帧标明观测／插值／修补／保持及置信度；不覆盖原 human_emf。'},
    human_emf_clean_v3: {label:'03 清洗手型 v3 · 关节角＋解剖限位（30 Hz）', group:'hand', color:'#7fd6ff', note:'在 clean_v2 上逐帧计算有符号分自由度关节角（屈曲朝掌心为正），按解剖限位夹紧（接触时放宽 DIP／拇指 IP 下限），投影到骨长固定的手模型；投影残差 >15 mm 的手指在关节角空间插值。'},
    human_emf_tip_ik: {label:'03 EMF 指尖 IK · 四元数＋指尖偏移＋关节限位（30 Hz，默认）', group:'hand', color:'#ffb3e6', note:'EMF 传感器位置＋四元数＋厂商标定的指尖偏移得到指尖目标和末节方向，在 clean_v3 的关节角模型和限位内求 IK；腕与触觉接触沿用 clean_v2。'},
    human_sdk_raw30: {label:'原始 SDK 手型（30 Hz）', group:'hand', color:'#ffd27a', note:'录制的 OpenXR SDK 腕局部关节原样使用（不经 EMF、FABRIK 或清洗），按 01 交付的腕位姿（腕标签×标定档案）放入世界系；缺腕位姿或 SDK 包的帧保持缺失。'},
    human_emf: {label:'EMF＋有界腕＋固定骨长FABRIK手型', group:'hand', color:'#dfacff', note:'基于五个EMF传感器原点、有界腕Kabsch和固定骨长FABRIK生成派生估计；传感器原点不是人体指尖，原SDK另行保留。按标题计算需要该片段的EMF记录、SDK和相机配准。'},
    robot_direction: {label:'方向手型对照 · 共同腕约束', group:'hand', color:'#ffbc80', note:'同源输入，修正腕边界后的运动学结果'},
    robot_topo: {label:'TopoRetarget · 共同腕约束', group:'hand', color:'#70dfc4', note:'机器人FK骨链／已有实体渲染'},
    robot_topo_emf: {label:'TopoRetarget · EMF派生输入', group:'hand', color:'#b2a4ff', note:'按标题计算需要该片段的EMF派生手型、相机配准及当前目标对应的v5物体轨迹；输入不足时明确提示。机器人动作是运动学候选。'},
    robot_direction_clean: {label:'方向法 · 机械手／物体／平面',group:'retarget',color:'#ffbc80',note:'同一方向法运动学结果的纯场景显示，未额外求解。'},
    robot_topo_clean: {label:'TopoRetarget · 机械手／物体／平面',group:'retarget',color:'#70dfc4',note:'同一TopoRetarget运动学结果的纯场景显示，未额外求解。'},
    robot_topo_emf_clean: {label:'TopoRetarget EMF · 机械手／物体／平面',group:'retarget',color:'#b2a4ff',note:'同一EMF派生Topo运动学结果的纯场景显示，未额外求解。'},
    physics_window_r0: {label:'物理回放 R0 · 整段原始动作',group:'retarget',color:'#e9b56d',note:'仅在整段每帧均有联合可信输入时执行原始重定向动作；任一缺失即跳过整段，不补造轨迹。'},
    object_historical: {label:'原历史物体轨迹', group:'tracking', color:'#ff929b', note:'历史估计；normal-8已发现错误，不作合格基准'},
    object_v3: {label:'v3 · 可见估计／最后已知位置', group:'tracking', color:'#c5b592', note:'遮挡时保留未知，虚线只显示最后位置'},
    object_v4_static: {label:'无接触约束 · 保持原位', group:'tracking', color:'#9baabc', note:'静止假设对照'},
    object_v4_blind_tag: {label:'无条件随手', group:'tracking', color:'#f4a2b9', note:'盲跟手对照，接触前／退出后可能错移'},
    object_v4_contact_tag: {label:'v4 · 触觉门控＋手背标签', group:'tracking', color:'#f6bf67', note:'近似无滑移运动候选；后段B是离线联合参考'},
    object_v4_contact_proxy: {label:'v4 · 触觉＋指端运动代理', group:'tracking', color:'#cb9aff', note:'EMF传感器原点代理，不是标定皮肤触点'},
    object_v5_contact_only: {label:'v5 · 仅接触运动预测', group:'tracking', color:'#f2c781', note:'关闭新视觉更新的同结构对照'},
    object_v5_posterior: {label:'v5 · 触觉／手姿态／视觉闭环', group:'tracking', color:'#75edc2', note:'当帧质量门控、接触状态与视觉修正'},
    object_v5_forward: {label:'v5 · 视觉／触觉前向更新', group:'tracking', color:'#9bdfb2', note:'追踪器逐帧前向更新视觉和接触信息；上游参考坐标与时间链的完整实时因果性尚待核验。'}
    ,object_special_normal8_v3: {label:'normal-8 专项 · v3 可见估计／最后已知',group:'tracking',color:'#c5b592',note:'历史人工分段和可见锚点；遮挡未知，非统一算法；只读。'}
    ,object_special_normal8_v4_tag: {label:'normal-8 专项 · v4 触觉门控＋标签',group:'tracking',color:'#f6bf67',note:'历史人工锚点及后段未来位姿；只读候选，不是全片实时真值。'}
    ,object_special_normal8_v4_emf: {label:'normal-8 专项 · v4 触觉＋EMF代理',group:'tracking',color:'#cb9aff',note:'历史片段的EMF传感器原点代理；不是已标定的真实指腹触点；只读。'}
    ,object_special_normal8_v4_blind: {label:'normal-8 专项 · v4 无条件标签随手',group:'tracking',color:'#f4a2b9',note:'历史片段的无门控随手消融，含人工帧段；只读。'}
    ,object_special_normal8_v4_static: {label:'normal-8 专项 · v4 保持原位',group:'tracking',color:'#9baabc',note:'历史片段的固定位置假设，含人工帧段；只读。'}
    ,object_special_normal8_v5_contact: {label:'normal-8 专项 · v5 仅接触预测',group:'tracking',color:'#f2c781',note:'历史片段专用接触预测与人工参考；不等同通用v5消融，只读。'}
    ,object_special_normal8_v5_full: {label:'normal-8 专项 · v5 视触联合',group:'tracking',color:'#75edc2',note:'历史片段手动参考的视触联合候选，不等同当前通用v5，只读。'}
    ,object_special_sync7_v11: {label:'sync-7 专项 · v11 离线视觉＋接触拟合',group:'tracking',color:'#75edc2',note:'使用指定帧段、人工审阅及后续画面的离线专项结果，不是统一算法；只读。'}
    ,object_special_sync7_v9: {label:'sync-7 专项 · v9 离线联合（回归）',group:'tracking',color:'#b3a4ec',note:'历史v9存在已发现的画面回归，保留原结果用于比较；只读。'}
    ,object_special_sync7_pinch: {label:'sync-7 专项 · 捏持修复 v1（回归）',group:'tracking',color:'#e897a2',note:'历史捏持修复在部分区间比原版差；保留失败结果，只读。'}
    ,object_special_sync7_oldv5: {label:'sync-7 专项 · 原始 v5',group:'tracking',color:'#f59ca3',note:'该片段原始v5保存结果，几何及相机配准未验收，只读。'}
    ,object_generic_contact_motion: {label:'对照算法 v1 · 视觉初始化＋触觉门控标签刚体', group:'tracking', color:'#d6afff', note:'接触时依据手背标签作刚体运动候选，接触外仅短暂初始静止假设；证据不足标未知。首次当帧视觉初始化，此后不采用视觉；不是旧v4或严格v5消融，候选非真值。'}
  };
  const order = ['object_contact_v6_fused','object_v5_posterior','object_v5_forward','object_generic_contact_motion','human_sdk','human_emf','robot_direction','robot_topo','robot_topo_emf','robot_direction_clean','robot_topo_clean','robot_topo_emf_clean','physics_window_r0'];
  function category(clip) {
    if (clip.isAce) return 'ace';
    const value = [clip.category,clip.segment_kind,clip.kind,clip.id].filter(Boolean).join(' ').toLowerCase();
    for (const k of ['normal','miss','adjust','abort']) if (value.includes(k)) return k;
    return 'reference';
  }
  const categoryLabels = {normal:'正常操作', miss:'抓取失败', adjust:'调整操作', abort:'中止操作', reference:'标定／参考', ace:'ACE短片'};
  const methodGroups=[{id:'tracking',label:'物体跟踪与视觉闭环',note:'物体位置、接触约束与视觉修正'},{id:'hand',label:'真人手型还原',note:'原始SDK及已有派生手型'},{id:'retarget',label:'灵巧手重定向',note:'TopoRetarget、方向法与机械手还原'}];
  function methodGroup(id){return id.startsWith('robot_')||id.startsWith('physics_')?'retarget':id.startsWith('human_')?'hand':'tracking';}
  function frameTime(frame) {return Number(frame.time_s ?? frame.source_time_s ?? frame.timestamp_s);}
  function containRect(sourceWidth,sourceHeight,width,height){
    if(![sourceWidth,sourceHeight,width,height].every(value=>Number.isFinite(value)&&value>0))return null;
    const scale=Math.min(width/sourceWidth,height/sourceHeight),w=sourceWidth*scale,h=sourceHeight*scale;
    return {x:(width-w)/2,y:(height-h)/2,width:w,height:h};
  }
  function previewFrameRate(media){
    if(Number.isFinite(media?.outputHz)&&media.outputHz>0)return media.outputHz;
    const rows=media?.frames||[],steps=rows.slice(1,8).map((row,i)=>row[0]-rows[i][0]).filter(value=>value>0).sort((a,b)=>a-b);
    return steps.length?1/steps[Math.floor(steps.length/2)]:null;
  }
  function frameAtTime(frames, target) {
    if (!frames.length) return 0;
    let lo=0,hi=frames.length-1;
    while(lo<hi){const mid=Math.ceil((lo+hi)/2);if(frameTime(frames[mid])<=target)lo=mid;else hi=mid-1;}
    return lo;
  }
  function finitePoint(point) {return Array.isArray(point)&&point.length>=2&&Number.isFinite(point[0])&&Number.isFinite(point[1]);}
  function fmt(value,digits=3){return value!==null&&value!==undefined&&Number.isFinite(Number(value))?Number(value).toFixed(digits):'—';}
  function escape(value) {return String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
  function hasTracking(clip) {return clip.id==='normal-8' || Boolean(clip.availability?.contact_visual_closed_loop===true || clip.availability?.closed_loop_tracking===true || clip.availability?.tracking_v5===true);}
  function hasHandComparison(clip){return Boolean(clip.availability?.hand_comparison)||['normal-1','normal-8','miss-8'].includes(clip.id);}
  function hasRetarget(clip){return Boolean(clip.availability?.robot_kinematic_comparison)||['normal-1','normal-8','miss-8'].includes(clip.id);}
  function filtered(clips,query,kind,coverage) {
    const q=query.trim().toLowerCase();
    return clips.filter(c=>(kind==='all'||category(c)===kind)&&(coverage==='all'||(coverage==='tracking'?hasTracking(c):hasHandComparison(c)))&&(!q||[c.id,categoryLabels[category(c)],c.start_s,c.end_s,...(c.case_flags||[])].join(' ').toLowerCase().includes(q)));
  }
  function savedRetarget(overlay){
    return Boolean(overlay?.valid===true&&Array.isArray(overlay.jointValues)&&overlay.jointValues.length>0&&overlay.jointValues.every(Number.isFinite));
  }
  // Visibility is keyed by stable method identity, independent of clip/data
  // availability. Empty preferences are different from an explicit hide-all.
  const methodVisibilityStorageKey='human-pilot.method-visibility.v1';
  function normalizeMethodVisibility(raw){
    const result={version:1,showNewCore:true,methods:{}};
    try{if(typeof raw==='string')raw=JSON.parse(raw);}catch{return result;}
    if(!raw||raw.version!==1)return result;
    if(typeof raw.showNewCore==='boolean')result.showNewCore=raw.showNewCore;
    if(raw.methods&&typeof raw.methods==='object'&&!Array.isArray(raw.methods)){
      for(const [id,visible]of Object.entries(raw.methods))if(/^[a-zA-Z0-9_-]{1,100}$/.test(id)&&!['__proto__','constructor','prototype'].includes(id)&&typeof visible==='boolean')result.methods[id]=visible;
    }
    return result;
  }
  function methodVisible(preferences,id,metadata={}){
    if(Object.prototype.hasOwnProperty.call(preferences.methods,id))return preferences.methods[id];
    const archived=metadata.archived===true||metadata.isArchived===true||metadata.status==='saved_prior_version'||metadata.lifecycle==='archived'||definitions[id]?.archived===true;
    return preferences.showNewCore&&!archived;
  }
  function canvasPoint(clientX,clientY,rect,width=960,height=540){
    if(!rect||!(rect.width>0)||!(rect.height>0)||!Number.isFinite(clientX)||!Number.isFinite(clientY))return null;
    // Canvas CSS preserves its native aspect ratio; reject points outside the actual canvas.
    const x=(clientX-rect.left)*width/rect.width,y=(clientY-rect.top)*height/rect.height;
    return x>=0&&y>=0&&x<=width&&y<=height?[Math.max(0,Math.min(width-1,x)),Math.max(0,Math.min(height-1,y))]:null;
  }
  function retargetNote(overlay,sourceLabel){
    if(!savedRetarget(overlay))return (sourceLabel?'依据：'+sourceLabel+' · ':'')+'当前帧没有已求解动作';
    if(['object_v5_previous','object_v5_contact_repair','object_v5_offline_v9'].includes(overlay.conditionedObjectMethodId))return '依据：'+sourceLabel+' · 旧版本已保存的求解动作';
    return '依据：'+sourceLabel+(overlay.conditionedObjectMethodId==='object_historical'?' · 历史求解结果':' · 当前帧已有实际重算结果');
  }
  function retargetFrames(baseFrames, track, trackId, assetBaseUrl) {
    const indexed=new Map((track.frames||[]).map(row=>[Number(row.index??row.frame_index),row]));
    return baseFrames.map((base,i)=>{
      const row=indexed.get(i),overlays={...base.overlays};
      if(row&&Math.abs(Number(row.time_s)-frameTime(base))>1e-6)throw new Error('重定向来源时间不对应：'+trackId+' / '+i);
      for(const id of ['robot_direction','robot_topo']){
        const incoming=row?.overlays?.[id];
        if(incoming){overlays[id]={...incoming,conditionedObjectMethodId:trackId};if(incoming.backgroundUrl)overlays[id].backgroundUrl=new URL(incoming.backgroundUrl,assetBaseUrl).href;}
        else overlays[id]={available:true,valid:false,status:'not_solved_source_pose_unknown',poseValidity:'no_retarget_result',conditionedObjectMethodId:trackId};
      }
      // EMF solutions can use a different physical source and object track.
      // A base-frame historical solve must never be carried into a new track.
      const emf=row?.overlays?.robot_topo_emf;
      if(emf&&emf.conditionedObjectMethodId===trackId){
        overlays.robot_topo_emf={...emf};
        if(emf.backgroundUrl)overlays.robot_topo_emf.backgroundUrl=new URL(emf.backgroundUrl,assetBaseUrl).href;
      } else overlays.robot_topo_emf={available:true,valid:false,status:'not_solved_source_pose_unknown',poseValidity:'no_matching_emf_retarget_result',conditionedObjectMethodId:trackId};
      return {...base,overlays};
    });
  }
  global.ReviewModel = {definitions,order,methodGroups,methodGroup,category,categoryLabels,frameTime,frameAtTime,containRect,previewFrameRate,finitePoint,fmt,escape,hasTracking,hasHandComparison,hasRetarget,filtered,savedRetarget,retargetNote,retargetFrames,methodVisibilityStorageKey,normalizeMethodVisibility,methodVisible,canvasPoint};
})(typeof window!=='undefined'?window:globalThis);
