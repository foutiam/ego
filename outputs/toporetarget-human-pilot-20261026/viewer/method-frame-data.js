/* Lazy, source-bound frame diagnostics for the existing 02/03 review cards. */
(function(){
  'use strict';
  const files=new Map(), hashPattern=/^[a-f0-9]{64}$/i;
  const savedNames={object_contact_v6_fused:'contact-v6-fused.json',object_contact_v6:'contact-v6.json',
    object_v5_posterior:'tracking-results.json',object_v5_forward:'forward-comparator.json',
    human_sdk:'resolved-hand.json',human_emf:'emf-hand-candidate.json'};
  const pilotNames={human_emf_contact_8hz:'hand-8hz.json'};
  const labels={thumb:'拇指',index:'食指',middle:'中指',ring:'无名指',little:'小指',pinky:'小指'};
  const finite=Number.isFinite, present=v=>v!==undefined&&v!==null&&v!=='';
  const fmt=(v,d=3)=>finite(v)?v.toFixed(d):'—';
  const vector=(v,d=4)=>Array.isArray(v)&&v.length>0&&v.every(finite)?v.map(x=>fmt(x,d)).join(' / '):'—';
  const text=v=>v===true?'是':v===false?'否':present(v)?String(v):'—';
  const near=(a,b)=>finite(a)&&finite(b)&&Math.abs(a-b)<1e-6;
  function element(tag,cls='',content=''){
    const node=document.createElement(tag);
    if(cls)node.className=cls;
    if(content)node.textContent=content;
    return node;
  }
  function optional(p){return p.catch(()=>null);}
  function read(path,expected=''){
    const key=path+'|'+expected;
    if(!files.has(key)){
      const promise=(async()=>{
        const response=await fetch(new URL(path,document.baseURI));
        if(!response.ok)throw Error('无法读取独立帧文件');
        if(!expected)return response.json();
        if(!hashPattern.test(expected)||!window.crypto?.subtle)throw Error('无法校验帧文件');
        const bytes=await response.arrayBuffer();
        const actual=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),
          x=>x.toString(16).padStart(2,'0')).join('');
        if(actual!==expected.toLowerCase())throw Error('帧文件校验失败');
        return JSON.parse(new TextDecoder().decode(bytes));
      })();
      files.set(key,promise);promise.catch(()=>files.delete(key));
      if(files.size>16)files.delete(files.keys().next().value);
    }
    return files.get(key);
  }
  function versionFolder(path,clip){
    if(!/^[a-z][a-z0-9_-]{0,47}$/.test(clip||'')||typeof path!=='string')return null;
    const prefix='viewer/computed/'+clip+'/versions/';
    if(!path.startsWith(prefix)||path.includes('..'))return null;
    const tail=path.slice(prefix.length);
    const [version,file,extra]=tail.split('/');
    return /^[A-Za-z0-9_.-]+$/.test(version)&&/^[A-Za-z0-9_.-]+[.]js$/.test(file||'')&&extra===undefined?
      path.slice(0,path.lastIndexOf('/')+1):null;
  }
  function exposureRow(doc,ctx){
    const rows=Array.isArray(doc)?doc:doc?.frames||doc?.clips?.[ctx.clip];
    if(!Array.isArray(rows)||!ctx.frame)return null;
    const f=ctx.frame, row=rows[f.index];
    const matches=r=>near(r?.time_s,ctx.exposureTime)&&
      (r.device_ns==null||String(r.device_ns)===String(f.cameras?.[0]?.deviceNs));
    if(matches(row))return row;
    const matching=rows.filter(matches);
    return matching.length===1?matching[0]:null;
  }
  const v7Methods=new Set(['object_contact_v7','object_contact_v7_new','object_contact_s1_sam2gd','object_contact_s2_fpose','object_contact_s12_fused']);
  const motionMethods=new Set(['object_contact_v6_fused',...v7Methods]);
  function exposureRecord(row,path,doc,id){
    if(!row)return null;
    const record={row,path};
    if(motionMethods.has(id)&&Array.isArray(doc.frames)){
      Object.defineProperty(record,'motionFrames',{value:doc.frames});
      const before=doc.provenance?.identityRefinement?.preJointTrack;
      if(Array.isArray(before)&&before.length===doc.frames.length&&before.every((r,i)=>near(r.time_s,doc.frames[i].time_s))){
        Object.defineProperty(record,'motionBefore',{value:before});
      }
    }
    return record;
  }
  async function savedRow(ctx){
    if(!ctx.sameExposure||ctx.stale)return null;
    const {id,clip,bundleUrl,bundle,pilot}=ctx, name=savedNames[id];
    if(pilotNames[id]&&pilot){
      const summary=pilot.summary, job=summary?.jobId;
      if(!/^[a-f0-9]{16}$/.test(job||''))return null;
      const folder='viewer/computed/'+clip+'/versions/'+job+'-source8-pilot/';
      const [receipt,rows]=await Promise.all([read(folder+'comparison.json'),read(folder+pilotNames[id])]);
      if(receipt.clip!==clip||receipt.fps!==8||receipt.jobId!==job||receipt.sourceBundleUrl!==summary.sourceBundleUrl||
          receipt.sourceBundleSha256!==summary.sourceBundleSha256||receipt.targetRevision!==pilot.targetRevision||
          receipt.samplingIdentitySha256!==summary.samplingIdentitySha256||!Array.isArray(rows)||
          rows.length!==pilot.frames.length||!rows.every((r,i)=>near(r?.time_s,pilot.frames[i]?.time_s)))return null;
      const row=exposureRow(rows,ctx);
      return row?{row,path:folder+pilotNames[id]}:null;
    }
    if(v7Methods.has(id)&&ctx.highIndex){
      const index=ctx.highIndex,path=index.v7ExposureUrl;
      if(typeof path!=='string'||!path.endsWith('/contact-v7.json')||
        !versionFolder(path.slice(0,-5)+'.js',clip)||!hashPattern.test(index.v7ExposureSha256||''))return null;
      const data=await read(path,index.v7ExposureSha256);
      if(data.clip!==clip||data.methodId!=='object_contact_v7'||data.provenance?.samplingIdentitySha256!==index.samplingIdentitySha256)return null;
      return exposureRecord(exposureRow(data,ctx),path,data,id);
    }
    const folder=versionFolder(bundleUrl,clip);
    if(!name||!folder)return null;
    const manifest=await read(folder+'manifest.json');
    if(manifest.clip!==clip||manifest.resultBundleUrl!==bundleUrl||
      (manifest.targetRevision||'default')!==(bundle?.targetRevision||'default')||
      manifest.samplingIdentitySha256!==bundle?.samplingIdentitySha256)return null;
    const path=folder+name;
    const matches=new Set((manifest.source_bindings||[]).filter(x=>
      String(x.path).replace(/\\/g,'/').endsWith('/'+path)&&hashPattern.test(x.sha256||'')).map(x=>x.sha256.toLowerCase()));
    if(matches.size!==1)return null;
    const doc=await read(path,[...matches][0]);
    const methodLabel={object_contact_v6_fused:'contact-visual-v6-fused',object_contact_v6:'contact-visual-v6'}[id]||id;
    if((doc.clip!=null&&doc.clip!==clip)||(doc.methodId!=null&&![id,methodLabel].includes(doc.methodId)))return null;
    return exposureRecord(exposureRow(doc,ctx),path,doc,id);
  }
  async function handReference(ctx){
    const idx=ctx.highIndex, path=idx?.handReferenceUrl;
    if(ctx.id!=='human_emf'||!ctx.sample||!path||!hashPattern.test(idx.handReferenceSha256||'')||
        !path.endsWith('/emf-hand-reference-30hz.json')||
        !versionFolder(path.slice(0,-5)+'.js',ctx.clip))return null;
    const doc=await read(path,idx.handReferenceSha256), row=doc.frames?.[ctx.sample.index];
    if(doc.clip!==ctx.clip||doc.sourceKind!=='hand'||doc.referenceOnly===false||doc.referenceIsNotGroundTruth!==true||doc.outputHz!==30||
        doc.samplingIdentitySha256!==idx.samplingIdentitySha256||!near(row?.time_s,ctx.sample.time_s))return null;
    return {row,path,referenceFrame:doc.referenceFrame,coordinateConvention:doc.coordinateConvention};
  }
  function pairs(node,entries){
    const data=entries.filter(([,value])=>present(value));
    if(!data.length)return;
    const dl=element('dl','method-frame-pairs');
    for(const [key,value] of data)dl.append(element('dt','',key),element('dd','',String(value)));
    node.append(dl);
  }
  function jointTable(panel,node,title,points,names,valid){
    if(!Array.isArray(points)||!points.length)return;
    const detail=element('details','method-frame-joints'),table=element('table'),head=element('thead'),body=element('tbody');
    detail.append(element('summary','',title+' · '+points.length+' 点'));
    const header=element('tr');
    for(const s of ['点','X','Y','Z'])header.append(element('th','',s));
    head.append(header);
    points.forEach((p,i)=>{
      const row=element('tr');
      row.append(element('th','',String(i)+(names?.length===points.length?' '+names[i]:'')));
      for(let k=0;k<3;k++)row.append(element('td','',valid?.[i]===false?'—':fmt(p?.[k],5)));
      body.append(row);
    });
    table.append(head,body);detail.append(table);node.append(detail);
    detail.open=panel.openJointTables.has(title);
    detail.addEventListener('toggle',()=>{if(detail.isConnected){
      if(detail.open)panel.openJointTables.add(title);else panel.openJointTables.delete(title);
    }});
  }
  function section(root,title){
    const el=element('section','method-frame-section');
    el.append(element('h4','',title));root.append(el);
    return el;
  }
  function withoutCandidateTrace(row){
    if(!row)return row;
    const visible={...row};
    for(const key of ['candidate_source','candidate_count','candidateSource','candidateCount',
      'min_marginal_gap','pathScoreGap','identity_refinement'])delete visible[key];
    return visible;
  }
  const motionCache=new WeakMap();
  const motionCharts=[
    ['杯心速度','m/s',1.5],
    ['杯轴角速度','rad/s',8],
    ['杯心加速度','m/s²',12],
    ['杯轴角加速度','rad/s²',80],
  ];
  const length=v=>Math.hypot(...v);
  const subtract=(a,b)=>a.map((v,i)=>v-b[i]);
  const validVector=v=>Array.isArray(v)&&v.length===3&&v.every(finite);
  function axisRate(a,b,dt){
    if(!validVector(a)||!validVector(b)||length(a)<1e-9||length(b)<1e-9)return null;
    const al=length(a),bl=length(b);
    a=a.map(v=>v/al);b=b.map(v=>v/bl);
    const cross=[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
    const sin=length(cross),cos=Math.max(-1,Math.min(1,a.reduce((q,v,i)=>q+v*b[i],0)));
    if(sin<1e-9)return cos>0?[0,0,0]:null;
    const k=Math.atan2(sin,cos)/(sin*dt);
    return cross.map(v=>v*k);
  }
  function exposureMotion(rows){
    if(motionCache.has(rows))return motionCache.get(rows);
    const m=rows.map(r=>({time:r.time_s,values:[null,null,null,null],inferred:[false,false,false,false]}));
    const inferred=r=>r?.joint_window?.inferred===true||r?.mode==='v7_joint_window_inferred';
    let previous=null;
    for(let i=1;i<rows.length;i++){
      const a=rows[i-1],b=rows[i],dt=b.time_s-a.time_s;
      if(!a.valid||!b.valid||!finite(dt)||dt<=0||(Number.isInteger(a.index)&&Number.isInteger(b.index)&&b.index!==a.index+1)){
        previous=null;continue;
      }
      const velocity=validVector(a.center_reference_m)&&validVector(b.center_reference_m)?
        subtract(b.center_reference_m,a.center_reference_m).map(v=>v/dt):null;
      const rotation=axisRate(a.axis_reference,b.axis_reference,dt);
      const predicted=Boolean(inferred(a)||inferred(b));
      for(const [k,value] of [velocity,rotation].entries()){
        if(value){m[i].values[k]=length(value);m[i].inferred[k]=predicted;}
        const prior=previous?.values[k];
        if(value&&prior){
          m[i].values[k+2]=length(subtract(value,prior))/((dt+previous.dt)*.5);
          m[i].inferred[k+2]=predicted||previous.predicted;
        }
      }
      previous={values:[velocity,rotation],dt,predicted};
    }
    motionCache.set(rows,m);
    return m;
  }
  function svgNode(tag,attributes={},label=''){
    const node=document.createElementNS('http://www.w3.org/2000/svg',tag);
    for(const [name,value] of Object.entries(attributes))node.setAttribute(name,String(value));
    node.textContent=label;
    return node;
  }
  function renderMotion(root,saved){
    const rows=saved.motionFrames, index=rows.indexOf(saved.row);
    const series=exposureMotion(rows);
    if(index<0||!finite(series[index].time))return;
    const panel=section(root,'杯子运动曲线');
    const legend=saved.motionBefore?'绿线是联合后，金线是联合前。':'';
    panel.append(element('p','method-motion-note',legend+'按真实曝光时间计算。竖线是当前帧，横虚线是 V7 上限。空心点含推断帧，断线表示缺帧。'));
    const plots=element('div','method-motion-grid');
    panel.append(plots);
    const start=Math.max(0,index-20),stop=index+21;
    const local=series.slice(start,stop);
    const before=saved.motionBefore?exposureMotion(saved.motionBefore).slice(start,stop):[];
    const t0=local[0].time,t1=local[local.length-1].time;
    if(!finite(t0)||!finite(t1)||t1<=t0)return;
    for(const [k,[name,unit,limit]] of motionCharts.entries()){
      const card=element('figure','method-motion-chart');
      const current=series[index].values[k];
      const tag=finite(current)?fmt(current,2)+' '+unit:'该帧无估计';
      card.append(element('figcaption','',name+' · '+tag));
      const svg=svgNode('svg',{viewBox:'0 0 236 81',role:'img',
        'aria-label':name+'，当前帧 '+tag+'，上限 '+limit+' '+unit});
      const max=Math.max(limit,...local.concat(before).map(p=>p.values[k]??0))*1.12;
      const px=t=>29+199*(t-t0)/(t1-t0);
      const py=v=>60-51*v/max;
      const line=(x1,y1,x2,y2,cls)=>svgNode('line',{x1,y1,x2,y2,class:cls});
      const yl=py(limit);
      svg.append(line(29,60,228,60,'motion-axis'),line(29,yl,228,yl,'motion-limit'),
        line(px(series[index].time),7,px(series[index].time),60,'motion-highlight'),
        svgNode('text',{x:24,y:yl+3,'text-anchor':'end'},String(limit)),
        svgNode('text',{x:24,y:63,'text-anchor':'end'},'0'),
        svgNode('text',{x:29,y:76},fmt(t0,3)+' s'),
        svgNode('text',{x:228,y:76,'text-anchor':'end'},fmt(t1,3)+' s'));
      for(let j=1;j<before.length;j++){
        const a=before[j-1],b=before[j];
        if(finite(a.values[k])&&finite(b.values[k])){
          svg.append(line(px(a.time),py(a.values[k]),px(b.time),py(b.values[k]),'motion-before'));
        }
      }
      let prev=null;
      for(const p of local){
        const value=p.values[k];
        if(!finite(value)){prev=null;continue;}
        if(prev)svg.append(line(px(prev.time),py(prev.values[k]),px(p.time),py(value),
          p.inferred[k]||prev.inferred[k]?'motion-path motion-estimate':'motion-path'));
        const dot=svgNode('circle',{cx:px(p.time),cy:py(value),r:p.time===series[index].time?3.2:1.65,
          class:p.inferred[k]?'motion-point motion-estimate':'motion-point'});
        dot.append(svgNode('title',{},fmt(p.time,3)+' s · '+fmt(value,3)+' '+unit+(p.inferred[k]?' · 含推断帧':'')));
        svg.append(dot);
        prev=p;
      }
      card.append(svg);plots.append(card);
    }
  }
  function render(panel,ctx,saved,ref,pending){
    const {body,status,raw,pre,download}=panel, {id,frame,overlay:o,sample:g}=ctx;
    const row=saved?.row, r=ref?.row;
    const hideTrace=motionMethods.has(id);
    body.replaceChildren();
    status.textContent=ctx.beforeFirst?'当前视频尚未到达该帧，不提前取结果。':
      !ctx.sameExposure?'此方法在这个时段没有匹配结果。':
      ctx.stale?'此方法的缓存不适用于当前目标。':
      !o&&!row&&id!=='human_sdk'?'此帧没有该方法的已保存结果。':
      pending?'正在校验此方法的独立数值文件…':
      saved?'已读取此方法的完整同曝光记录。':'仅有当前数据包保存的字段；未找到独立数值文件。';
    let numbers=body;
    if(hideTrace&&saved?.motionFrames){
      renderMotion(body,saved);
      numbers=element('details','method-frame-joints');
      numbers.open=panel.openTrackingNumbers;
      numbers.append(element('summary','','来源与数值'));
      numbers.ontoggle=()=>{if(numbers.isConnected)panel.openTrackingNumbers=numbers.open;};
      body.append(numbers);
    }
    const timing=section(numbers,'时间和来源');
    pairs(timing,[['该方法帧号',ctx.displayIndex],
      ['该方法时间 (s)',fmt(ctx.displayTime,6)],
      ['该方法曝光 (s)',ctx.sameExposure&&!ctx.beforeFirst?fmt(ctx.exposureTime,6):null],
      ['来源曝光索引（从 0 起）',ctx.sameExposure&&!ctx.beforeFirst?frame?.index:null],
      ['CAM0 设备时间 (ns)',ctx.sameExposure&&!ctx.beforeFirst?frame?.cameras?.[0]?.deviceNs:null],
      ['实际来源',saved?.path??(g?'经校验的 30 Hz 结果及同曝光包':null)]]);
    if(ctx.beforeFirst||!ctx.sameExposure||ctx.stale){
      panel.payload=null;raw.hidden=true;download.hidden=true;return;
    }
    const pose=section(numbers,ctx.group==='tracking'?'同曝光物体位姿与观测':'同曝光手型与传感器');
    pairs(pose,[['状态 / 缺失原因',row?.reason||row?.visual_rejection_reason||row?.mode||o?.status],
      ['算法输出有效',present(row?.valid??o?.valid)?text(row?.valid??o.valid):null]]);
    if(ctx.group==='tracking'){
      pairs(pose,[['中心 · 共同参考系 (m)',vector(row?.center_reference_m??o?.center_reference_m)],
        ['杯轴 · 共同参考系（单位向量）',vector(row?.axis_reference??o?.axis_reference)],
        ['接触状态',row?.contact_state??o?.contactState],['视觉更新通过',present(row?.visual_update_accepted??o?.visualUpdateAccepted)?text(row?.visual_update_accepted??o.visualUpdateAccepted):null],
        ...(!hideTrace?[
          ['选中候选',row?.candidate_source??o?.candidateSource],
          ['候选数量',row?.candidate_count??o?.candidateCount],
          ['路径分差（非概率）',finite(row?.min_marginal_gap??o?.pathScoreGap)?fmt(row?.min_marginal_gap??o.pathScoreGap):null]]:[]),
        ['左目轮廓拟合残差 (px)',finite(row?.left_fit_rms_px)?fmt(row.left_fit_rms_px):null]]);
      if(Array.isArray(row?.visual_metrics))for(const m of row.visual_metrics){
        pairs(pose,[['CAM'+m.eye+' 边缘 RMS (px)',finite(m.exposed_edge_rms_px??m.rms_px)?fmt(m.exposed_edge_rms_px??m.rms_px):null],
          ['CAM'+m.eye+' 轮廓外侧 RMS (px)',finite(m.outside_rms_px)?fmt(m.outside_rms_px):null],
          ['CAM'+m.eye+' 可见边缘点数',m.exposed_count]]);
      }
    }else{
      const sdk=ctx.sdk;
      pairs(pose,[['SDK 样本索引',sdk?.sampleIndex],['SDK 到达时间 (s)',finite(sdk?.availableTime_s)?fmt(sdk.availableTime_s,6):null],
        ['EMF 样本索引',row?.raw_emf_index??o?.sourceRecordIndex],
        ['EMF 时差 (ms)',finite(row?.raw_emf_sample_age_s??o?.sourceAge_s)?fmt((row?.raw_emf_sample_age_s??o.sourceAge_s)*1000):null],
        ['腕平移 · CAM0 (m)',row?.translation_cam_from_wrist_m?vector(row.translation_cam_from_wrist_m):null],
        ['腕部拟合修正',row?.wrist_check?fmt(row.wrist_check.rotation_delta_deg)+'° / '+fmt(row.wrist_check.translation_delta_m*1000)+' mm':null],
        ['接触微调 · CAM0 (m)',row?.translation_delta_cam0_m?vector(row.translation_delta_cam0_m):null]]);
      if(Array.isArray(row?.fingers))pairs(pose,row.fingers.map(f=>[(labels[f.finger]||f.finger)+' · 末端拟合残差 (mm)',fmt(f.endpoint_error_m*1000,4)]));
      jointTable(panel,pose,'腕局部关节 (m)',sdk?.points??row?.derived_xyz_local_m??ctx.localEmf?.points,sdk?.names,sdk?.valid);
      jointTable(panel,pose,'CAM0 关节 (m)',row?.xyz_cam0_m??g?.nearest_source_candidate?.xyz_cam0_m);
      jointTable(panel,pose,'CAM0 EMF 传感器原点 (m)',row?.raw_emf_tip_cam0_m,Object.values(labels).slice(0,5),row?.raw_emf_valid);
    }
    if(g){
      const target=section(numbers,'30 Hz 网格输出 · 与曝光数据分列');
      pairs(target,[['目标时刻 (s)',fmt(g.time_s,6)],['目标时刻有效',text(g.valid)],
        ['采样来源',g.sample_origin],['插值',text(g.interpolated)],
        ['来源锚点 (s)',fmt(g.source_left_time_s,6)+' / '+fmt(g.source_right_time_s,6)],
        ['最近候选时差 (ms)',finite(g.nearest_source_candidate?.time_offset_s)?fmt(g.nearest_source_candidate.time_offset_s*1000):null],
        ['中心 · 共同参考系 (m)',g.center_reference_m?vector(g.center_reference_m):null],
        ['杯轴（单位向量）',g.axis_reference?vector(g.axis_reference):null],
        ['参考系来源锚点 (s)',r?fmt(r.source_left_time_s,6)+' / '+fmt(r.source_right_time_s,6):null],
        ['共同参考系候选',r?(r.valid?(r.interpolated?'有效 · 插值推断':'有效 · 同时刻估计'):'无有效参考'):(id==='human_emf'?'未读取到匹配参考':null)]]);
      jointTable(panel,target,'网格腕局部关节 (m)',g.derived_xyz_local_m);
      jointTable(panel,target,'共同参考系关节 · 条件参考 (m)',r?.hand_xyz_reference_m);
    }
    const publicRecord=hideTrace&&saved?{...saved,row:withoutCandidateTrace(row)}:saved;
    panel.payload={clip:ctx.clip,method:id,displayFrame:ctx.displayIndex,displayTime_s:ctx.displayTime,
      exposureTime_s:ctx.exposureTime,exposureIndex:frame?.index,cam0_device_ns:frame?.cameras?.[0]?.deviceNs,
      samplingIdentitySha256:ctx.bundle?.samplingIdentitySha256,methodBundle:ctx.bundleUrl,
      fullExposureRecord:publicRecord??null,targetTime30Hz:g??null,conditionalHandReference:ref??null,
      sdkInput:ctx.sdk??null,localEmf:ctx.localEmf??null,overlay:(hideTrace?withoutCandidateTrace(o):o)??null};
    raw.hidden=download.hidden=!(saved||ref||g||ctx.sdk||ctx.localEmf||o);
    if(raw.open)pre.textContent=JSON.stringify(panel.payload,null,2);
  }
  function refresh(panel){
    if(!panel.el.open||!panel.context)return;
    const ctx=panel.context, stamp=++panel.stamp, pending=Boolean(ctx.sameExposure&&!ctx.stale&&!ctx.beforeFirst&&
      ((ctx.bundleUrl&&(savedNames[ctx.id]||v7Methods.has(ctx.id)))||(ctx.pilot&&pilotNames[ctx.id])||(ctx.sample&&ctx.id==='human_emf')));
    render(panel,ctx,null,null,pending);
    if(!pending)return;
    void Promise.all([optional(savedRow(ctx)),optional(handReference(ctx))]).then(([saved,ref])=>{
      if(stamp===panel.stamp&&panel.el.open&&panel.el.isConnected)render(panel,ctx,saved,ref,false);
    });
  }
  function create(id,label,opened,onToggle,video){
    const el=element('details','method-frame-data'), summary=element('summary','','当前帧数据');
    summary.setAttribute('aria-label','当前帧数据 · '+label);
    const status=element('p','method-frame-status'),body=element('div','method-frame-content'),
      raw=element('details','method-frame-raw'),pre=element('pre'),download=element('button','method-frame-download','下载本帧 JSON');
    download.type='button';download.hidden=raw.hidden=true;
    raw.append(element('summary','','完整数值（JSON）'),pre);
    const actions=element('div','method-frame-actions'),videoButton=element('button','method-frame-download','下载视频'),
      videoStatus=element('span','method-video-status');
    videoButton.type='button';videoButton.hidden=!video;
    videoButton.disabled=!video?.available();
    videoButton.title=videoButton.disabled?'当前方法暂无可下载的视频结果':'下载当前片段此方法的整段视频';
    videoStatus.setAttribute('role','status');
    actions.append(download,videoButton,videoStatus);
    el.append(summary,status,body,actions,raw);el.open=opened;
    if(video)videoButton.onclick=async()=>{
      videoButton.disabled=true;
      videoStatus.textContent='准备视频…';
      try{
        const format=await video.download((done,total)=>{
          videoStatus.textContent='正在生成 '+done+' / '+total+' 帧';
        });
        videoStatus.textContent=format+' 已开始下载';
      }catch(error){
        videoStatus.textContent=error.message;
      }finally{
        videoButton.disabled=!video.available();
      }
    };
    const panel={el,status,body,raw,pre,download,context:null,stamp:0,payload:null,openTrackingNumbers:false,openJointTables:new Set()};
    raw.ontoggle=()=>{if(raw.open&&panel.payload)pre.textContent=JSON.stringify(panel.payload,null,2);};
    el.ontoggle=()=>{onToggle(id,el.open);if(el.open)refresh(panel);else panel.stamp++;};
    download.onclick=()=>{
      if(!panel.payload)return;
      const data=panel.payload;
      const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
      const a=element('a');
      a.href=url;a.download=data.clip+'-'+id+'-frame-'+data.displayFrame+'.json';a.click();
      setTimeout(()=>URL.revokeObjectURL(url),1000);
    };
    return panel;
  }
  function update(panel,ctx){
    if(!panel)return;
    const old=panel.context;
    if(old&&old.frame===ctx.frame&&old.bundle===ctx.bundle&&old.overlay===ctx.overlay&&old.sample===ctx.sample&&
        old.sameExposure===ctx.sameExposure&&old.stale===ctx.stale&&old.beforeFirst===ctx.beforeFirst&&old.pilot===ctx.pilot&&old.displayIndex===ctx.displayIndex)return;
    panel.context=ctx;
    if(panel.el.open)refresh(panel);
  }
  window.ReviewMethodFrameData={create,update};
})();
