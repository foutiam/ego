/* 1.5 物体模型 node and the 06 模型库 view (2026-12-01, workflow owner; computation by 02: compute/s015_object_model.py).
   The card shows the segment's manifest-015-object-model.json (via 8796 GET /api/segments/<seg>/object-model), lets the
   user choose a library model for this segment or the whole recording, or start a Point2Pose reconstruction from any
   segment / time range of the same recording. The reconstruct prompt is drawn on the source segment's left-eye frame at
   the range start (8796 GET .../object-model/frames; preview 960x540, sent in original left-eye pixels). Confirmations
   are in-page (no alert / confirm). Display only otherwise. */
(function(global){
  'use strict';
  const SOURCE={library:'模型库',reconstruction:'片段重建',recording_target:'录制目标提示'};
  const FROM={segment_override:'本片段指定',recording_default:'整条录制默认',recording_target:'01 录制目标提示',recommended:'物体推荐版本（录制未指定）'};
  const STATUS={selected:'已选定',missing:'未选择',reconstructing:'重建中',failed:'失败'};
  const ORIGIN={parametric:'参数化',reconstruction:'重建',primitive_completion:'补全',import:'导入',scan:'扫描'};
  const TOOLS=[['box','框选'],['click','点选'],['auto_wrist','按手腕自动']];
  const state={byClip:{},catalog:null,busy:{},message:{},draft:{},frames:{},mode:{},scope:{},pickedModel:{},role:{},pendingTargets:{},polls:{},instanceEditor:{}};
  const el=(tag,cls,text)=>{const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n;};
  const isSegment=key=>typeof key==='string'&&/^seg-[0-9a-f]{32}$/.test(key);
  const SVG='http://www.w3.org/2000/svg';
  const svg=(tag,attrs)=>{const n=document.createElementNS(SVG,tag);for(const k in attrs)n.setAttribute(k,attrs[k]);return n;};
  const sha12=v=>typeof v==='string'?v.slice(0,12):'—';
  const fmt=v=>Number.isFinite(v)?v.toFixed(2):'—';
  function size(m){const g=m.geometryMeters||{};const mm=v=>Number.isFinite(v)?Math.round(v*1000):'?';
    if(g.width_m&&g.depth_m&&g.height_m)return `长方体 ${mm(g.width_m)} × ${mm(g.depth_m)} × ${mm(g.height_m)} mm`;   // 2026-12-01: box models
    return g.height_m?`高 ${mm(g.height_m)} · 口径 ${mm(g.rim_diameter_m)} · 底径 ${mm(g.bottom_diameter_m)} mm`:'';}
  const segLabel=key=>{const c=(state.catalog||[]).find(x=>x.id===key);return c?.display_id||(typeof key==='string'?key.slice(0,12):'—');};
  /* library model name: a reconstruction without its own name reads 「重建模型 · <来源片段> <时间段>」 */
  function modelName(m){
    const src=m.source&&typeof m.source==='object'?m.source:null,label=m.descriptorLabel||m.label;
    if(m.origin==='reconstruction'&&src&&(!label||label==='an object'||label===m.modelId))
      return `重建模型 · ${segLabel(src.segment)} ${fmt(src.startS)}–${fmt(src.endS)} s`;
    return label||m.modelId;
  }
  function quality(q){
    if(!q||typeof q!=='object')return '';
    const e=Array.isArray(q.fittedExtentM)?q.fittedExtentM:null,ext=e?e.map(v=>Math.round(v*1000)).join('×')+' mm（拟合）':null;   // 2026-12-01: old extentM is skewed on open meshes
    return [Number.isFinite(q.frames)?`${q.frames} 帧`:null,Number.isFinite(q.trackedFraction)?`跟踪 ${Math.round(100*q.trackedFraction)}%`:null,
      ext?`尺寸 ${ext}`:null,Number.isFinite(q.depthResidualMm)?`深度残差 ${fmt(q.depthResidualMm)} mm`:null].filter(Boolean).join(' · ');
  }
  /* one line of an error (the last exception line, known causes in plain words) + the log tail folded away */
  function errorLine(text){
    const lines=String(text||'').split(/\r?\n/).map(l=>l.trim()).filter(Boolean);
    const exc=[...lines].reverse().find(l=>/^[A-Za-z_.]*(Error|Exception)\b/.test(l));
    let line=exc||lines[lines.length-1]||'未知错误';
    const mod=line.match(/No module named '([^']+)'/);
    if(mod)line=(mod[1]==='av'?'缺少 PyAV 模块':`缺少 Python 模块 ${mod[1]}`)+`（No module named '${mod[1]}'）`;
    return line.length>200?line.slice(0,200)+'…':line;
  }
  function errorBlock(parent,text){
    parent.appendChild(el('span','pipeline-object-model-error',errorLine(text)));
    const lines=String(text||'').split(/\r?\n/);
    if(lines.length>1||String(text).length>200){const det=el('details','pipeline-object-model-errlog');det.appendChild(el('summary',null,'展开日志'));
      det.appendChild(el('pre','pipeline-object-model-log',lines.slice(-30).join('\n')));parent.appendChild(det);}
  }
  function catalog(){
    if(state.catalogRequest)return state.catalogRequest;
    state.catalogRequest=fetch('/api/workflow/catalog',{cache:'no-store'}).then(r=>{if(!r.ok)throw Error('片段清单读取失败');return r.json();})
      .then(d=>(state.catalog=(d.clips||[]).filter(c=>typeof c.id==='string'&&c.id.startsWith('seg-')))).finally(()=>{state.catalogRequest=null;});
    return state.catalogRequest;
  }
  function pollModel(clip,request,rerender){
    if(state.polls[clip])return;
    state.polls[clip]=setTimeout(()=>{delete state.polls[clip];load(clip,request,rerender);},5000);
  }
  function load(clip,request,rerender){
    state.busy[clip]=true;
    return Promise.all([request('/api/segments/'+clip+'/object-model'),catalog()])
      .then(([value])=>{state.byClip[clip]=value;const keys=state.pendingTargets[clip]||value.reconstruction?.request?.targets;
        if(value.reconstruction&&keys){state.pendingTargets[clip]=keys;pollModel(clip,request,rerender);}
        if(!value.reconstruction&&keys&&value.lastReconstruction){
          delete state.pendingTargets[clip];if(value.lastReconstruction.code==='complete')changedModels(keys,clip);
        }})
      .catch(e=>{state.byClip[clip]={error:e.message};})
      .finally(()=>{state.busy[clip]=false;rerender();});
  }
  function loadFrames(seg,request,rerender){
    if(state.frames[seg])return;
    state.frames[seg]={loading:true};
    request('/api/segments/'+seg+'/object-model/frames').then(v=>{state.frames[seg]={data:v};})
      .catch(e=>{state.frames[seg]={error:e.message};}).finally(rerender);
  }
  function confirmRow(box,text,onYes){
    box.querySelector(':scope > .pipeline-object-model-confirm')?.remove();
    const row=el('div','pipeline-object-model-confirm');row.appendChild(el('span',null,text));
    const yes=el('button','small','确认'),no=el('button','small quiet','取消');yes.type=no.type='button';
    no.onclick=()=>row.remove();yes.onclick=()=>{row.remove();onYes();};row.append(yes,no);box.appendChild(row);
  }
  function changedModels(keys,clip){
    for(const key of keys)if(key!==clip)delete state.byClip[key];
    library.models=null;
    global.dispatchEvent(new CustomEvent('object-models-applied',{detail:{keys}}));
  }
  function post(clip,path,body,request,rerender){
    state.busy[clip]=true;state.message[clip]='正在提交…';rerender();
    return request('/api/segments/'+clip+'/object-model'+path,body)
      .then(value=>{for(const key of body.targets||[])if(key!==clip)delete state.byClip[key];
        state.byClip[clip]=value;
        if(body.removeInstance||body.updateInstance&&Object.hasOwn(body,'prompt'))delete state.instanceEditor[clip];
        state.message[clip]=path==='/reconstruct'?'已开始重建，完成后自动更新':path==='/import'?'已导入 06 模型库':(body.removeInstance||body.removeAdditional)?'已从本片段移除附加物体':body.updateInstance?'已更新实例':(body.role==='additional'?'已添加附加物体到 ':'已设置主物体到 ')+(body.targets?.length||1)+' 个片段';
        if(path==='/reconstruct'){state.pendingTargets[clip]=body.targets||[clip];pollModel(clip,request,rerender);}
        else changedModels(body.targets||[clip],clip);})
      .catch(e=>{state.message[clip]=e.message;})
      .finally(()=>{state.busy[clip]=false;rerender();});
  }
  const nearest=(frames,t)=>{let best=frames[0];for(const f of frames)if(Math.abs(f.t-t)<Math.abs(best.t-t))best=f;return best;};

  function frameStage(parent,W,H,alt){
    const stage=el('div','pipeline-object-model-frame');
    const img=el('img');img.alt=alt;img.draggable=false;
    const overlay=svg('svg',{viewBox:'0 0 '+W+' '+H,preserveAspectRatio:'none','aria-hidden':'true'});
    stage.append(img,overlay);parent.appendChild(stage);
    const raw=e=>{
      const bounds=stage.getBoundingClientRect();
      return [Math.max(0,Math.min(W,(e.clientX-bounds.left)/bounds.width*W)),
        Math.max(0,Math.min(H,(e.clientY-bounds.top)/bounds.height*H))].map(v=>Math.round(v*10)/10);
    };
    return {stage,img,overlay,raw};
  }
  function bindBox(stage,raw,enabled,draw){
    let anchor=null;
    stage.onpointerdown=e=>{
      if(!enabled()||e.button!==0)return;
      e.preventDefault();stage.setPointerCapture(e.pointerId);anchor=raw(e);draw([...anchor,...anchor],false);
    };
    stage.onpointermove=e=>{if(anchor)draw([...anchor,...raw(e)],false);};
    stage.onpointerup=e=>{
      if(!anchor)return;
      const [x,y]=anchor,[u,v]=raw(e);anchor=null;
      draw(Math.abs(x-u)<8||Math.abs(y-v)<8?null:[Math.min(x,u),Math.min(y,v),Math.max(x,u),Math.max(y,v)],true);
    };
    stage.onpointercancel=()=>{if(anchor){anchor=null;draw(null,true);}};
  }
  const MODE_LABELS=[['none','不跟踪'],['static','固定位姿'],['dynamic','逐帧跟踪']];
  function renderInstancePicker(parent,clip,item,ctx){
    const {request,rerender}=ctx;
    const fr=state.frames[clip];
    if(!fr)loadFrames(clip,request,rerender);
    if(!fr||fr.loading){parent.appendChild(el('p','pipeline-settings-note','正在读取 01 曝光画面…'));return;}
    const data=fr.data;
    if(!data||!data.instanceFrames?.length){
      parent.appendChild(el('p','pipeline-settings-note',fr.error||'没有与 01 曝光编号对应的画面。'));
      const retry=el('button','small quiet','重新读取');retry.type='button';
      retry.onclick=()=>{delete state.frames[clip];rerender();};parent.appendChild(retry);return;
    }
    const draft=state.instanceEditor[clip];
    const eyes=['left','right'].filter(eye=>data.instanceFrames.some(frame=>frame.urls[eye]));
    if(!eyes.includes(draft.eye)){draft.eye=eyes[0];draft.box=null;draft.point=null;}
    const frames=data.instanceFrames.filter(frame=>frame.urls[draft.eye]);
    let selected=frames.findIndex(frame=>frame.frame===draft.frame);
    if(selected<0){selected=0;draft.frame=frames[0].frame;draft.box=null;draft.point=null;}

    const tools=el('div','pipeline-object-model-tools');
    const eye=el('select');eye.setAttribute('aria-label','标注视角');
    for(const side of eyes){const option=el('option',null,side==='left'?'左目':'右目');option.value=side;eye.appendChild(option);}
    eye.value=draft.eye;
    eye.onchange=()=>{draft.eye=eye.value;draft.box=null;draft.point=null;rerender();};
    const tool=el('select');tool.setAttribute('aria-label','标注方式');
    for(const [id,name] of [['box','框选'],['point','点选']]){const option=el('option',null,name);option.value=id;tool.appendChild(option);}
    tool.value=draft.tool;
    tool.onchange=()=>{draft.tool=tool.value;draft.box=null;draft.point=null;rerender();};
    tools.append(eye,tool);parent.appendChild(tools);

    const [W,H]=data.rawSizeByEye[draft.eye];
    const {stage,img,overlay,raw}=frameStage(parent,W,H,'01 原始曝光预览');
    stage.style.aspectRatio=W+' / '+H;
    const time=el('span','pipeline-object-model-meta');
    const slider=el('input');slider.type='range';slider.min='0';slider.max=String(frames.length-1);slider.step='1';
    slider.value=String(selected);slider.setAttribute('aria-label','实例标注帧');
    const controls=el('div','pipeline-object-model-times');
    const save=el('button','small','保存标注'),cancel=el('button','small quiet','取消');
    save.type=cancel.type='button';
    const redraw=()=>{
      overlay.replaceChildren();
      const p=draft.box;
      if(p)overlay.appendChild(svg('rect',{x:Math.min(p[0],p[2]),y:Math.min(p[1],p[3]),
        width:Math.abs(p[2]-p[0]),height:Math.abs(p[3]-p[1]),class:'box'}));
      if(draft.point)overlay.appendChild(svg('circle',{cx:draft.point[0],cy:draft.point[1],r:14,class:'pos'}));
      save.disabled=state.busy[clip]||!(draft.box||draft.point);
    };
    const setFrame=()=>{
      const current=frames[selected];
      img.src=current.urls[draft.eye];
      draft.frame=current.frame;
      time.textContent='帧 '+(current.frame+1)+' · '+current.t.toFixed(3)+' s';
      redraw();
    };
    slider.oninput=()=>{selected=slider.valueAsNumber;draft.box=null;draft.point=null;setFrame();};
    bindBox(stage,raw,()=>draft.tool==='box',(p,done)=>{
      draft.box=p;redraw();
      if(!done)save.disabled=true;
    });
    stage.onclick=e=>{
      if(draft.tool!=='point'||e.button!==0)return;
      const [x,y]=raw(e);
      draft.point=[Math.min(W-1,x),Math.min(H-1,y)];redraw();
    };
    cancel.onclick=()=>{delete state.instanceEditor[clip];rerender();};
    save.onclick=()=>{
      const current=frames[selected];
      const prompt={frame:current.frame,frameS:current.t,eye:draft.eye,imageSize:[W,H]};
      if(draft.box)prompt.box=draft.box;else if(draft.point)prompt.point=draft.point;else return;
      post(clip,'',{updateInstance:item.instanceId,prompt},request,rerender);
    };
    controls.append(slider,time,save,cancel);parent.appendChild(controls);setFrame();
  }
  function renderInstances(box,clip,value,ctx,libOf){
    const {request,rerender}=ctx;
    const m=value.manifest||{},instances=m.additionalSelections||[];
    if(!instances.length)return;
    const list=el('fieldset','pipeline-object-model-choose');
    list.appendChild(el('legend',null,'本片段的附加物体'));
    const writable=value.runner?.commands?.includes('instance')&&!state.busy[clip]&&!value.reconstruction&&m.status!=='reconstructing';
    for(const item of instances){
      const name=item.label||item.instanceId;
      const model=modelName(libOf(item.modelId)||{modelId:item.modelId});
      const row=el('div','pipeline-object-model-times');
      const mode=el('select');mode.setAttribute('aria-label',name+' 跟踪模式');
      const modes=item.trackMode==='auto'?[...MODE_LABELS,['auto','自动 · 待设置']]:MODE_LABELS;
      for(const [id,text] of modes){
        const option=el('option',null,text);option.value=id;option.disabled=id==='auto';mode.appendChild(option);
      }
      mode.value=item.trackMode||'none';mode.disabled=!writable;
      mode.onchange=()=>post(clip,'',{updateInstance:item.instanceId,trackMode:mode.value},request,rerender);
      const prompt=el('button','small quiet','标注提示'),remove=el('button','small quiet','移除');
      prompt.type=remove.type='button';prompt.disabled=remove.disabled=!writable;
      prompt.setAttribute('aria-label','标注 '+name);
      remove.setAttribute('aria-label','移除附加物体 '+name);
      prompt.onclick=()=>{
        const current=item.prompt||{};
        state.instanceEditor[clip]={id:item.instanceId,eye:current.eye||'left',frame:current.frame,
          box:current.box||null,point:current.point||null,tool:current.point?'point':'box'};
        rerender();
      };
      remove.onclick=()=>confirmRow(row,'从本片段移除「'+name+'」的绑定？',
        ()=>post(clip,'',{removeInstance:item.instanceId},request,rerender));
      row.append(el('strong',null,name),el('span','pipeline-object-model-meta',model),mode,
        el('span','pipeline-object-model-meta',item.prompt?'已标注':item.reasonCode==='same_model_no_prompt'?'需要标注':'未标注'),
        prompt,remove);
      if(item.status==='needs_input'){
        const status=el('span','pipeline-object-model-meta',item.reasonText||'需要输入');
        status.style.color='var(--warn, #f4c06a)';status.setAttribute('role','status');row.appendChild(status);
      }
      if(item.warnings?.includes('physics_missing'))row.appendChild(el('span','pipeline-object-model-meta','缺少物性资料'));
      list.appendChild(row);
      if(state.instanceEditor[clip]?.id===item.instanceId)renderInstancePicker(list,clip,item,ctx);
    }
    box.appendChild(list);
  }

  /* the prompt picker: the source segment's left-eye frame at the range start, a time slider, box drag or clicks */
  function renderPicker(recon,d,ctx,runner){
    const {request,rerender}=ctx;
    const fr=state.frames[d.sourceSeg];
    if(!fr){loadFrames(d.sourceSeg,request,rerender);}
    if(!fr||fr.loading){recon.appendChild(el('p','pipeline-settings-note','正在读取来源片段的左目画面…'));return;}
    if(fr.error){recon.appendChild(el('p','pipeline-settings-note','画面读取失败：'+fr.error));
      const retry=el('button','small quiet','重新读取');retry.type='button';retry.onclick=()=>{delete state.frames[d.sourceSeg];rerender();};
      recon.appendChild(retry);return;}
    const data=fr.data,frames=data.frames||[];
    if(!frames.length){recon.appendChild(el('p','pipeline-settings-note','来源片段没有左目画面缓存。'));return;}
    const [W,H]=data.rawSize||[1920,1080];
    if(!Number.isFinite(d.startS)||d.startS<data.startS||d.startS>data.endS)d.startS=data.startS;
    if(!Number.isFinite(d.endS)||d.endS<=d.startS||d.endS>data.endS)d.endS=data.endS;
    // tools
    const tools=el('div','pipeline-object-model-tools');tools.setAttribute('role','radiogroup');tools.setAttribute('aria-label','提示方式');
    for(const [v,t] of TOOLS){const b=el('button','small'+(d.tool===v?' active':' quiet'),t);b.type='button';b.setAttribute('role','radio');
      b.setAttribute('aria-checked',String(d.tool===v));b.onclick=()=>{d.tool=v;rerender();};tools.appendChild(b);}
    const clear=el('button','small quiet','清除标注');clear.type='button';clear.onclick=()=>{d.box=null;d.points=[];d.negative=[];rerender();};
    tools.appendChild(clear);
    recon.appendChild(tools);
    recon.appendChild(el('p','pipeline-settings-note',d.tool==='box'?'在画面上拖一个框，框住要重建的物体。':
      d.tool==='click'?'左键点在物体上（正点），右键或勾选「反选」点在背景上（负点）。':
      '按 01 的手腕位置自动框出手中物体：仅当起点时物体已在手中。'));
    // frame + overlay
    const {stage,img,overlay,raw}=frameStage(recon,W,H,'来源片段左目画面');
    const draw=()=>{
      overlay.replaceChildren();
      if(d.tool==='box'&&d.box){const [x0,y0,x1,y1]=d.box;
        overlay.appendChild(svg('rect',{x:Math.min(x0,x1),y:Math.min(y0,y1),width:Math.abs(x1-x0),height:Math.abs(y1-y0),class:'box'}));}
      if(d.tool==='click'){for(const [x,y] of d.points)overlay.appendChild(svg('circle',{cx:x,cy:y,r:14,class:'pos'}));
        for(const [x,y] of d.negative)overlay.appendChild(svg('circle',{cx:x,cy:y,r:14,class:'neg'}));}
    };
    const setFrame=t=>{const f=nearest(frames,t);img.src=f.url;stage.dataset.t=f.t;return f.t;};
    d.startS=setFrame(d.startS);draw();
    bindBox(stage,raw,()=>d.tool==='box',(p,done)=>{d.box=p;draw();if(done)rerender();});
    stage.onclick=e=>{if(d.tool!=='click')return;const p=raw(e);(e.shiftKey||d.negativeMode?d.negative:d.points).push(p);rerender();};
    stage.oncontextmenu=e=>{if(d.tool!=='click')return;e.preventDefault();d.negative.push(raw(e));rerender();};
    if(d.tool==='click'){const l=el('label','pipeline-object-model-inline');const c=el('input');c.type='checkbox';c.checked=Boolean(d.negativeMode);
      c.onchange=()=>{d.negativeMode=c.checked;};l.append(c,document.createTextNode(' 反选（点背景）'));recon.appendChild(l);
      recon.appendChild(el('span','pipeline-object-model-meta',`正点 ${d.points.length} · 负点 ${d.negative.length}`));}
    // time: start slider (moves the prompt frame) and end
    const times=el('div','pipeline-object-model-times');
    const slider=el('input');slider.type='range';slider.min=data.startS;slider.max=data.endS;slider.step='0.01';slider.value=d.startS;
    slider.setAttribute('aria-label','起点（提示画面）');
    const startOut=el('span','pipeline-object-model-meta');
    const showStart=()=>{startOut.textContent=`起点 ${fmt(d.startS)} s（提示画面）`;};showStart();
    slider.oninput=()=>{d.startS=setFrame(slider.valueAsNumber);d.box=null;d.points=[];d.negative=[];draw();showStart();};
    slider.onchange=()=>{if(d.endS<=d.startS)d.endS=Math.min(data.endS,d.startS+1);rerender();};
    const end=el('input');end.type='number';end.step='0.01';end.min=data.startS;end.max=data.endS;end.value=fmt(d.endS);end.setAttribute('aria-label','终点 s');
    end.onchange=()=>{d.endS=end.valueAsNumber;rerender();};
    const endLabel=el('label',null,'终点 s ');endLabel.appendChild(end);
    times.append(slider,startOut,endLabel,el('span','pipeline-object-model-meta',`片段 ${fmt(data.startS)}–${fmt(data.endS)} s`));
    recon.appendChild(times);
    d.rawSize=[W,H];
  }

  /* 1.5 node inspector. ctx: {clip, recordingId, range:[start,end], request, rerender} */
  function renderCard(form,ctx){
    const {clip,request,rerender}=ctx;
    const box=el('div','pipeline-object-model-node');form.appendChild(box);
    if(!clip||!clip.startsWith('seg-')){box.appendChild(el('p','pipeline-settings-note','选择一个已登记的片段后，可为它指定物体模型。'));return;}
    const value=state.byClip[clip];
    if(!value){box.appendChild(el('p','pipeline-settings-note','正在读取 1.5 物体模型…'));if(!state.busy[clip])load(clip,request,rerender);return;}
    if(value.error){box.appendChild(el('p','pipeline-settings-note','读取失败：'+value.error));
      const retry=el('button','small','重新读取');retry.type='button';retry.onclick=()=>load(clip,request,rerender);box.appendChild(retry);return;}
    const m=value.manifest||{status:'missing'},sel=m.selection||m.previousSelection||{};
    const lib=value.library||[],libOf=id=>lib.find(x=>x.modelId===id);
    const recording=ctx.recordingId||m.recordingId||(state.catalog||[]).find(c=>c.id===clip)?.recording_id;
    const siblings=(state.catalog||[]).filter(c=>isSegment(c.id)&&c.recording_id===recording);
    const withinRecording=new Set(siblings.map(c=>c.id));withinRecording.add(clip);
    // current model
    const head=el('div','pipeline-object-model-current');
    head.appendChild(el('strong',null,sel.modelId?'主物体 · '+modelName(libOf(sel.modelId)||{modelId:sel.modelId,label:sel.label}):'主物体 · 未选择'));
    head.appendChild(el('span','pipeline-object-model-meta',[STATUS[m.status]||m.status,SOURCE[sel.source]||sel.source,FROM[sel.resolvedFrom]||sel.resolvedFrom,
      m.modelHash?'sha '+sha12(m.modelHash):null].filter(Boolean).join(' · ')));
    if(!m.selection&&m.previousSelection)head.appendChild(el('span','pipeline-object-model-meta','02 继续使用上次选定的模型'));
    if(m.error)errorBlock(head,m.error);
    const rec=sel.reconstruction;
    if(rec)head.appendChild(el('span','pipeline-object-model-meta',`重建自 ${segLabel(rec.sourceSegment)} ${fmt(rec.startS)}–${fmt(rec.endS)} s`+
      (rec.quality?' · '+quality(rec.quality):'')));
    const runner=value.runner||{},commands=runner.commands||[],cur=value.current||{};
    // a reconstruction used here but not in the 06 library: import it afterwards (02's s015 import)
    if(sel.source==='reconstruction'&&cur.imported===false){
      const imp=el('button','small','导入到 06 模型库');imp.type='button';
      imp.disabled=state.busy[clip]||!commands.includes('import');
      if(!commands.includes('import'))imp.title='02 的程序还不支持导入';
      imp.onclick=()=>confirmRow(head,`把这个重建模型导入 06 模型库？导入后其他片段也能选用它（模型本身不变）。`,
        ()=>post(clip,'/import',{modelId:sel.modelId},request,rerender));
      head.append(el('span','pipeline-object-model-meta','已绑定所选片段 · 未入 06 模型库'),imp);
    }else if(sel.source==='reconstruction'&&cur.imported)head.appendChild(el('span','pipeline-object-model-meta','已在 06 模型库'));
    box.appendChild(head);
    renderInstances(box,clip,value,ctx,libOf);
    if(!runner.installed)box.appendChild(el('p','pipeline-settings-note','02 的 1.5 计算程序尚未安装：可以查看，暂不能更换或重建。'));
    // two explicit choices: a 06 library model, or a model computed from the footage
    const activeReconstruction=value.reconstruction||m.status==='reconstructing';
    const mode=state.mode[clip]||(activeReconstruction?'15-output':m.sourceMode||value.source?.default||'15-output');
    const modes=el('div','pipeline-object-model-modes');modes.setAttribute('role','radiogroup');modes.setAttribute('aria-label','物体模型来源');
    for(const [v,t] of [['06-model','使用 06 模型库'],['15-output','使用 1.5 重建输出']]){
      const b=el('button','small'+(mode===v?' active':' quiet'),t);b.type='button';b.setAttribute('role','radio');b.setAttribute('aria-checked',String(mode===v));
      b.onclick=()=>{state.mode[clip]=v;rerender();};modes.appendChild(b);}
    box.appendChild(modes);
    const scopes=el('select','pipeline-model-scope');
    const scopeLabel=el('label','pipeline-scope-label','模型用于 ');
    scopeLabel.appendChild(scopes);
    box.appendChild(scopeLabel);
    const targets=()=>{
      if(scopes.value==='checked')return [...new Set(global.BatchClipSelection?.getSelected?.()||[])].filter(key=>withinRecording.has(key));
      if(scopes.value==='all')return [...withinRecording];
      return [clip];
    };
    for(const [key,label] of [['current','本片段'],['checked','本录制中已勾选的片段'],['all','当前录制全部片段']]){
      const option=el('option',null,label); option.value=key;scopes.appendChild(option);
    }
    scopes.value=state.scope[clip]||'current';
    const use=el('select');
    for(const [key,label] of [['primary','设为主物体（供 02 追踪）'],['additional','添加为附加物体']]){
      const option=el('option',null,label);option.value=key;use.appendChild(option);
    }
    use.value=state.role[clip]||'primary';
    const useLabel=el('label','pipeline-scope-label','物体用途 ');
    useLabel.appendChild(use);box.appendChild(useLabel);
    const extraNote=el('span','pipeline-object-model-meta','先在目标片段设好主物体。');
    extraNote.hidden=use.value!=='additional';box.appendChild(extraNote);
    use.onchange=()=>{state.role[clip]=use.value;rerender();};
    const scopeCount=el('span','pipeline-object-model-meta');
    scopeLabel.appendChild(scopeCount);
    const refreshScope=()=>{
      const n=targets().length;
      scopeCount.textContent=n+' 个片段';
      for(const action of box.querySelectorAll('[data-model-apply]'))action.disabled=!n||action.dataset.ready!=='yes';
      box.querySelectorAll('.pipeline-object-model-confirm').forEach(row=>row.remove());
    };
    scopes.onchange=()=>{state.scope[clip]=scopes.value;refreshScope();};
    scopes.addEventListener('targetschange',refreshScope);
    const setReady=(button,ready)=>{button.dataset.modelApply='';button.dataset.ready=ready?'yes':'no';button.disabled=!ready||!targets().length;};
    const summary=keys=>keys.length===1?segLabel(keys[0]):keys.length+' 个片段（'+keys.slice(0,3).map(segLabel).join('、')+(keys.length>3?' 等':'')+'）';
    // choose from the library
    const choose=el('fieldset','pipeline-object-model-choose');choose.appendChild(el('legend',null,'从模型库选择'));
    const pick=el('select');pick.setAttribute('aria-label','模型库');
    for(const item of lib){
      if((item.archived||item.pending)&&item.modelId!==sel.modelId)continue;
      const recommended=item.recommended&&lib.filter(x=>x.objectKey===item.objectKey).length>1?'（推荐）':'';
      const option=el('option',null,[modelName(item)+recommended,size(item),item.mesh?.descriptor?'':'缺少追踪网格'].filter(Boolean).join(' · '));
      option.value=item.modelId;option.disabled=!!(item.archived||item.pending||!item.mesh?.descriptor);pick.appendChild(option);
    }
    const chosenModel=state.pickedModel[clip]||sel.modelId;
    if([...pick.options].some(o=>o.value===chosenModel&&!o.disabled))pick.value=chosenModel;
    const apply=el('button','small',use.value==='additional'?'添加这个模型':'使用这个模型');apply.type='button';
    const canApply=()=>setReady(apply,!state.busy[clip]&&commands.includes('set')&&Boolean(pick.selectedOptions[0]&&!pick.selectedOptions[0].disabled));
    const instanceChoice=el('select');instanceChoice.setAttribute('aria-label','添加方式');
    const instanceLabel=el('input');instanceLabel.type='text';instanceLabel.maxLength=120;
    instanceLabel.placeholder='实例名称（可选）';instanceLabel.setAttribute('aria-label','新实例名称');
    const updateInstanceChoice=()=>{
      if(use.value!=='additional')return;
      instanceChoice.replaceChildren();
      const create=el('option',null,'新实例');create.value='';instanceChoice.appendChild(create);
      for(const [id,instance] of Object.entries(value.instances||{})){
        if(instance.modelId!==pick.value)continue;
        const option=el('option',null,instance.label?instance.label+' · '+id:id);
        option.value=id;instanceChoice.appendChild(option);
      }
      instanceLabel.hidden=Boolean(instanceChoice.value);
    };
    instanceChoice.onchange=()=>{instanceLabel.hidden=Boolean(instanceChoice.value);};
    pick.onchange=()=>{state.pickedModel[clip]=pick.value;canApply();updateInstanceChoice();refreshScope();};
    canApply();updateInstanceChoice();
    apply.onclick=()=>{
      const keys=targets(), model=pick.value;
      if(!keys.length||!model)return;
      const role=use.value;
      const body={modelId:model,targets:keys,role};
      if(role==='additional'){
        if(instanceChoice.value)body.instanceId=instanceChoice.value;
        else if(instanceLabel.value.trim())body.label=instanceLabel.value.trim();
      }
      confirmRow(choose,`把「${pick.selectedOptions[0].textContent}」${role==='additional'?'添加为':'设为'}${summary(keys)}的${role==='additional'?'附加物体':'主物体'}？`,
        ()=>post(clip,'',body,request,rerender));
    };
    choose.appendChild(pick);
    if(use.value==='additional')choose.append(instanceChoice,instanceLabel);
    choose.appendChild(apply);if(mode==='06-model')box.appendChild(choose);
    // reconstruct from a segment of the same recording
    const recon=el('fieldset','pipeline-object-model-recon');recon.appendChild(el('legend',null,'从片段重建（Point2Pose）'));
    // a reconstruction started outside this page (02 running s015 directly) only shows in manifest-015
    const external=!value.reconstruction&&m.status==='reconstructing'&&m.reconstructing?m.reconstructing:null;
    const running=value.reconstruction||(external&&{request:{sourceSeg:external.sourceSegment,startS:external.startS,endS:external.endS},
      elapsedS:Math.max(0,(Date.now()-Date.parse(external.startedAt||''))/1000)||0,external:true});
    if(running){
      const r=running.request||{};
      recon.appendChild(el('p','pipeline-object-model-meta',`重建运行中 · 已用 ${Math.round(running.elapsedS)} s · 来源 ${segLabel(r.sourceSeg)} ${fmt(r.startS)}–${fmt(r.endS)} s${running.external?' · 由 02 直接运行（页面看不到日志）':''}`));
      const prog=el('progress');const est=60*(r.endS-r.startS)*((runner.minutesPerSecond||{})[r.stride||2]||.6);
      prog.max=1;prog.value=Math.min(.95,running.elapsedS/Math.max(1,est));recon.appendChild(prog);
      if((running.logTail||[]).length)recon.appendChild(el('pre','pipeline-object-model-log',running.logTail.join('\n')));
    }else{
      const d=state.draft[clip]||(state.draft[clip]={sourceSeg:clip,tool:'box',box:null,points:[],negative:[],stride:2,label:'',detectionText:''});
      const src=el('select');src.setAttribute('aria-label','重建来源片段');
      for(const c of siblings.length?siblings:[{id:clip,display_id:'本片段'}]){const o=el('option',null,c.display_id||c.id);o.value=c.id;src.appendChild(o);}
      src.value=d.sourceSeg;
      src.onchange=()=>{d.sourceSeg=src.value;d.startS=d.endS=undefined;d.box=null;d.points=[];d.negative=[];rerender();};
      const srcLabel=el('label',null,'来源片段 ');srcLabel.appendChild(src);recon.appendChild(srcLabel);
      if(mode==='15-output')renderPicker(recon,d,ctx,runner);
      // name, detection text, stride
      const flags=runner.reconstructFlags||[];
      const text=(label,key,placeholder,flag)=>{const l=el('label',null,label+' ');const i=el('input');i.type='text';i.maxLength=80;i.placeholder=placeholder;
        i.value=d[key]||'';i.disabled=!flags.includes(flag);if(i.disabled)l.title='02 的程序暂不支持';i.oninput=()=>{d[key]=i.value;};l.appendChild(i);return l;};
      const meta=el('div','pipeline-object-model-times');
      meta.append(text('名称','label','如：白色杯子','label'),text('英文检测词（可选）','detectionText','e.g. white cup','detection-text'));
      const stride=el('select');stride.setAttribute('aria-label','抽帧间隔');stride.disabled=!flags.includes('stride');
      for(const v of runner.strides||[2]){const o=el('option',null,`每 ${v} 帧取 1`);o.value=v;stride.appendChild(o);}
      stride.value=String(d.stride);stride.onchange=()=>{d.stride=Number(stride.value);rerender();};
      const strideLabel=el('label',null,'抽帧 ');strideLabel.appendChild(stride);meta.appendChild(strideLabel);
      recon.appendChild(meta);
      // import the result into the 06 library (default: this segment only)
      if(flags.includes('library')){
        const l=el('label','pipeline-object-model-inline');const c=el('input');c.type='checkbox';c.checked=Boolean(d.library);
        c.onchange=()=>{d.library=c.checked;};l.append(c,document.createTextNode(' 同时保存到 06 模型库'));
        recon.appendChild(l);
      }else recon.appendChild(el('span','pipeline-object-model-meta','02 的程序暂不支持选择是否导入 06 模型库'));
      const seconds=d.endS-d.startS,minutes=seconds*((runner.minutesPerSecond||{})[d.stride]||.6);
      const go=el('button','small','开始重建');go.type='button';
      const missing=d.tool==='box'&&!d.box?'请先在画面上框出物体':d.tool==='click'&&!d.points.length?'请先在物体上点一个正点':
        !(Number.isFinite(seconds)&&seconds>0)?'起止时间无效':null;
      setReady(go,!state.busy[clip]&&runner.reconstructReady&&!missing);
      go.title=runner.reconstructBlocked?.message||missing||'';
      go.onclick=()=>{
        const prompt={type:d.tool,frame:0,frameS:d.startS};
        if(d.tool==='box')prompt.box=d.box;
        if(d.tool==='click'){prompt.points=d.points;prompt.negative=d.negative;}
        const keys=targets();if(!keys.length)return;
        const body={source:'15-output',targets:keys,role:use.value,sourceSeg:d.sourceSeg,startS:d.startS,endS:d.endS,prompt,stride:d.stride,rawSize:d.rawSize};
        if(d.label?.trim())body.label=d.label.trim();
        if(d.detectionText?.trim())body.detectionText=d.detectionText.trim();
        if(flags.includes('library'))body.library=Boolean(d.library);
        confirmRow(recon,`用「${segLabel(d.sourceSeg)}」${fmt(d.startS)}–${fmt(d.endS)} s 重建一次，${body.role==='additional'?'添加为附加物体':'设为主物体'}，应用到 ${summary(keys)}${flags.includes('library')?(d.library?'，完成后导入 06 模型库':'，不导入 06 模型库'):''}？预计约 ${Math.max(1,Math.round(minutes))} 分钟，会占用 GPU；进行中不能重启服务。`,
          ()=>post(clip,'/reconstruct',body,request,rerender));};
      const est=el('span','pipeline-object-model-meta',Number.isFinite(minutes)&&minutes>0?`预计约 ${Math.max(1,Math.round(minutes))} 分钟（${fmt(seconds)} s，占用 GPU）`:'');
      const row=el('div','pipeline-object-model-times');row.append(go,est);recon.appendChild(row);
      if(missing&&runner.reconstructReady)recon.appendChild(el('span','pipeline-object-model-meta',missing));
      if(runner.installed&&runner.reconstructBlocked)recon.appendChild(el('p','pipeline-settings-note',runner.reconstructBlocked.message));
    }
    const last=value.lastReconstruction;
    if(last&&!running){
      if(last.code==='complete'){const q=last.result?.quality;
        recon.appendChild(el('p','pipeline-object-model-meta','上次重建完成'+(last.result?.modelId?`：${modelName(libOf(last.result.modelId)||{modelId:last.result.modelId})}`:'')+
          (last.result?.applied?' · 已应用到 '+last.result.applied+' 个片段':'')+(q?' · '+quality(q):'')));}
      else{recon.appendChild(el('p','pipeline-object-model-error','上次重建失败：'+errorLine((last.logTail||[]).join('\n')||last.message)));
        if((last.logTail||[]).length){const det=el('details');det.appendChild(el('summary',null,'展开日志'));
          det.appendChild(el('pre','pipeline-object-model-log',last.logTail.slice(-30).join('\n')));recon.appendChild(det);}}
    }
    if(mode==='15-output'){
      if(value.reconstructionAvailable&&m.sourceMode!=='15-output'){
        const reuse=el('button','small','使用已有重建');
        reuse.type='button';reuse.disabled=!!state.busy[clip]||!!value.reconstruction;
        reuse.onclick=()=>post(clip,'',{source:'15-output'},request,rerender);
        box.appendChild(reuse);
      }
      box.appendChild(recon);
    }
    if(state.message[clip])box.appendChild(el('p','pipeline-settings-note',state.message[clip]));
    const refresh=el('button','small quiet','刷新');refresh.type='button';refresh.onclick=()=>load(clip,request,rerender);box.appendChild(refresh);
    refreshScope();
    if(running)pollModel(clip,request,rerender);
  }

  /* 06 模型库: every model in the library with origin, size and reconstruction source. ctx: {request, rerender} */
  const library={models:null,busy:false,error:null};
  function renderLibrary(form,ctx){
    const box=el('div','pipeline-model-library');form.appendChild(box);
    box.appendChild(el('h4',null,'模型库'));
    if(library.message)box.appendChild(el('p','pipeline-settings-note',library.message));
    if(!library.models&&!library.error){box.appendChild(el('p','pipeline-settings-note','正在读取模型库…'));
      if(!library.busy){library.busy=true;Promise.all([ctx.request('/api/object-models'),catalog().catch(()=>[])]).then(([v])=>{library.models=v.models||[];})
        .catch(e=>{library.error=e.message;library.retryAt=Date.now()+2500;}).finally(()=>{library.busy=false;ctx.rerender();});}
      return;}
    if(library.error){
      // the 8796 connection settings may arrive after the first render: retry a few seconds later
      if(Date.now()>library.retryAt&&global.REVIEW_COMPUTE_API?.baseUrl){library.error=null;library.models=null;return renderLibrary(form.lastChild?.remove()||form,ctx);}
      box.appendChild(el('p','pipeline-settings-note','读取失败：'+library.error));
      const retry=el('button','small quiet','重新读取');retry.type='button';retry.onclick=()=>{library.error=null;ctx.rerender();};box.appendChild(retry);
      if(!library.timer)library.timer=setTimeout(()=>{library.timer=null;ctx.rerender();},3000);
      return;}
    const imports=el('div','library-imports');
    imports.append(packageForm(ctx),importForm(ctx));box.appendChild(imports);
    box.appendChild(libraryToolbar(ctx));
    if(!library.models.length){box.appendChild(el('p','pipeline-settings-note','模型库为空。'));return;}
    // 2026-12-01 (1.5 owner): grouped by kind, with a mesh preview, symmetry, closure and which recordings use it
    // 2026-12-01 (1.5 owner): one block per physical object (06 library index objects07/library.json): the recommended
    // version first, other versions folded unless in use, archived models in their own folded list at the end
    const pending=library.models.filter(m=>m.pending&&!m.archived);
    if(pending.length){box.appendChild(el('h5','pipeline-model-library-group pipeline-model-library-pending',`待确认（${pending.length}，1.5 计算的结果，确认后才进入模型库）`));
      const lp=el('ul','pipeline-model-library-list');for(const m of pending)lp.appendChild(libraryRow(m,ctx));box.appendChild(lp);}
    const live=library.models.filter(m=>!m.archived&&!m.pending),archived=library.models.filter(m=>m.archived);
    const objects=[];for(const m of live){const k=m.objectKey||m.modelId;let o=objects.find(x=>x.key===k);if(!o)objects.push(o={key:k,label:m.objectLabel||modelName(m),rows:[]});o.rows.push(m);}
    for(const o of objects){
      o.rows.sort((a,b)=>Number(b.recommended)-Number(a.recommended)||Number((b.usedBy||[]).length>0)-Number((a.usedBy||[]).length>0));
      box.appendChild(el('h5','pipeline-model-library-group',o.rows.length>1?`${o.label}（${o.rows.length} 个版本）`:o.label));
      const list=el('ul','pipeline-model-library-list');
      const main=o.rows.filter((m,i)=>i===0||m.recommended||(m.usedBy||[]).length),rest=o.rows.filter(m=>!main.includes(m));
      for(const m of main)list.appendChild(libraryRow(m,ctx));
      box.appendChild(list);
      if(rest.length){const det=el('details','pipeline-model-library-more');det.appendChild(el('summary',null,`其他版本（${rest.length}，未被使用）`));
        const l2=el('ul','pipeline-model-library-list');for(const m of rest)l2.appendChild(libraryRow(m,ctx));det.appendChild(l2);box.appendChild(det);}
    }
    if(archived.length){const det=el('details','pipeline-model-library-more');det.appendChild(el('summary',null,`已归档（${archived.length}，文件保留）`));
      const l2=el('ul','pipeline-model-library-list');for(const m of archived)l2.appendChild(libraryRow(m,ctx));det.appendChild(l2);box.appendChild(det);}

  }
  /* library packages: export the ticked models (or all) to one zip, import such a zip from another workbench.
     8796 POST /api/object-models/export {modelIds?|all} -> {downloadUrl}; POST /api/object-models/import-package
     {filename, dataBase64} -> s015_library_package.py (same model bytes, same hashes) */
  function updateChecks(input,ctx){
    const box=input.closest('.pipeline-model-library');
    for(const row of box.querySelectorAll('.library-model-check'))row.checked=Boolean(library.picked[row.dataset.modelId]);
    box.querySelector('.library-bulk').replaceWith(libraryToolbar(ctx));
  }
  function libraryToolbar(ctx){
    const bar=el('div','library-bulk');
    const models=library.models||[];
    const valid=new Set(models.map(m=>m.modelId));
    const ids=Object.keys(library.picked||{}).filter(id=>library.picked[id]&&valid.has(id));
    const inUse=models.filter(m=>ids.includes(m.modelId)&&m.usedBy?.length);
    const all=el('input');all.type='checkbox';
    all.checked=!!models.length&&ids.length===models.length;
    all.indeterminate=ids.length>0&&ids.length<models.length;
    all.disabled=library.working||!models.length;
    all.onchange=()=>{library.picked=Object.fromEntries(all.checked?models.map(m=>[m.modelId,true]):[]);updateChecks(all,ctx);};
    const label=el('label','library-check','');label.append(all,document.createTextNode('全选'));
    const count=el('span','pipeline-object-model-meta',`已选 ${ids.length} / ${models.length}`);
    const exp=el('button','small','导出所选');exp.type='button';exp.disabled=!ids.length||library.working;
    exp.onclick=async()=>{
      library.working=true;library.download=null;library.message='正在生成模型包…';ctx.rerender();
      try{
        const result=await ctx.request('/api/object-models/export',{modelIds:ids});
        library.download=result;library.message='已打包 '+ids.length+' 个模型';
      }catch(error){library.message='导出失败：'+error.message;}
      finally{library.working=false;ctx.rerender();}
    };
    const remove=el('button','small library-remove','删除所选');remove.type='button';
    remove.disabled=!ids.length||inUse.length>0||library.working;
    remove.onclick=()=>confirmRow(bar,'从模型库删除 '+ids.length+' 个模型（'+ids.slice(0,3).join('、')+(ids.length>3?' 等':'')+'）？',async()=>{
      library.working=true;library.message='正在移出模型库…';ctx.rerender();
      try{
        const out=await ctx.request('/api/object-models/delete',{modelIds:ids});
        library.models=out.models;library.picked={};library.download=null;state.byClip={};
        library.message='已从模型库删除 '+out.removed.length+' 个模型';
      }catch(error){library.message='删除失败：'+error.message;}
      finally{library.working=false;ctx.rerender();}
    });
    bar.append(label,count,exp,remove);
    if(inUse.length)bar.appendChild(el('span','pipeline-object-model-meta','其中 '+inUse.length+' 个模型正在使用，换绑后可删除'));
    if(library.download){
      const link=el('a','small','下载模型包');link.href='/'+library.download.downloadUrl.replace(/^outputs\//,'');
      link.download=library.download.filename;bar.appendChild(link);
    }
    return bar;
  }
  function packageForm(ctx){
    const det=el('details','pipeline-model-library-more');det.appendChild(el('summary',null,'导入模型包'));
    const f=el('div','pipeline-model-library-import');
    const file=el('input');file.type='file';file.accept='.zip';file.setAttribute('aria-label','模型库包');
    const im=el('button','small quiet','导入包');im.type='button';
    im.onclick=()=>{const fl=file.files&&file.files[0];if(!fl){library.message='请先选择 zip 包';ctx.rerender();return;}
      if(fl.size>200*1024*1024){library.message='包超过 200 MB';ctx.rerender();return;}
      im.disabled=true;im.textContent='导入中…';const rd=new FileReader();rd.onload=()=>{
        ctx.request('/api/object-models/import-package',{filename:fl.name,dataBase64:String(rd.result).split(',')[1]||''})
          .then(v=>{library.models=v.models||null;const r=v.result||{};library.message=`导入完成：新增 ${(r.added||[]).length}，跳过 ${(r.skipped||[]).length}，拒绝 ${(r.refused||[]).length}`;})
          .catch(e=>{library.message='导入失败：'+e.message;}).finally(()=>ctx.rerender());};rd.readAsDataURL(fl);};
    f.append(file,im);det.appendChild(f);return det;
  }
  /* import an external mesh (CAD export or any model) into the library: 8796 POST /api/object-models/import
     {filename, dataBase64, units, label, object?} -> s015_object_model.py library-import */
  function importForm(ctx){
    const det=el('details','pipeline-model-library-more');det.appendChild(el('summary',null,'导入外部模型（CAD 导出或任意网格）'));
    const f=el('div','pipeline-model-library-import');
    f.appendChild(el('p','pipeline-settings-note','支持 OBJ / STL / PLY / GLB / GLTF / OFF。CAD 软件请先导出成其中一种（STEP / IGES 不能直接读）。模型以包围盒中心为原点，保留文件里的坐标轴。'));
    const file=el('input');file.type='file';file.accept='.obj,.stl,.ply,.glb,.gltf,.off';file.setAttribute('aria-label','模型文件');
    const name=el('input');name.type='text';name.maxLength=60;name.placeholder='模型名称';name.setAttribute('aria-label','模型名称');
    const units=el('select');units.setAttribute('aria-label','文件单位');for(const [v,t] of [['mm','毫米 mm'],['cm','厘米 cm'],['m','米 m'],['in','英寸 in']]){const o=el('option',null,t);o.value=v;units.appendChild(o);}
    const objects=[...new Map((library.models||[]).filter(m=>m.objectKey).map(m=>[m.objectKey,m.objectLabel||m.objectKey])).entries()];
    const obj=el('select');obj.setAttribute('aria-label','归入的物体');{const o=el('option',null,'新物体');o.value='';obj.appendChild(o);}
    for(const [k,t] of objects){const o=el('option',null,'作为「'+t+'」的一个版本');o.value=k;obj.appendChild(o);}
    const go=el('button','small','导入');go.type='button';
    go.onclick=()=>{const fl=file.files&&file.files[0];if(!fl){library.message='请先选择文件';ctx.rerender();return;}
      if(fl.size>50*1024*1024){library.message='文件超过 50 MB，请先简化模型';ctx.rerender();return;}
      const label=name.value.trim()||fl.name.replace(/\.[^.]+$/,'');go.disabled=true;go.textContent='导入中…';
      const rd=new FileReader();rd.onload=()=>{const b64=String(rd.result).split(',')[1]||'';
        ctx.request('/api/object-models/import',{filename:fl.name,dataBase64:b64,units:units.value,label,...(obj.value?{object:obj.value}:{})})
          .then(v=>{library.models=v.models||null;library.message='已导入：'+label;}).catch(e=>{library.message='导入失败：'+e.message;})
          .finally(()=>ctx.rerender());};rd.readAsDataURL(fl);};
    f.append(file,name,units,obj,go);det.appendChild(f);return det;
  }
  const SYM={continuous_axis:'绕轴连续对称',discrete:'离散对称（180°）',none:'无对称'};
  function libraryRow(m,ctx){
    const li=el('li','library-model-row');
    const check=el('input','library-model-check');check.type='checkbox';check.dataset.modelId=m.modelId;
    check.setAttribute('aria-label','选择模型 '+(m.versionLabel||modelName(m))+' · '+m.modelId);
    check.checked=Boolean(library.picked?.[m.modelId]);check.disabled=library.working;
    check.onchange=()=>{library.picked={...(library.picked||{}),[m.modelId]:check.checked};updateChecks(check,ctx);};
    li.appendChild(check);
    const thumb=el('span','library-model-thumb');li.appendChild(thumb);
    if(m.thumbnail){const img=el('img');img.src=m.thumbnail;img.alt='';img.loading='lazy';thumb.appendChild(img);}
    else if(m.mesh?.path)thumb.appendChild(meshPreview(m.mesh.path));
    const text=el('div');text.appendChild(el('strong',null,(m.versionLabel||modelName(m))+(m.recommended?'　★ 推荐':'')));
    const origin=ORIGIN[m.origin]?m.origin:'parametric';
    text.appendChild(el('span','pipeline-object-model-meta',[ORIGIN[origin],size(m),m.material,
      m.symmetry?SYM[m.symmetry]||m.symmetry:null,m.watertight===true?'封闭':m.watertight===false?'未封闭（背面空）':null].filter(Boolean).join(' · ')));
    const src=m.source&&typeof m.source==='object'?m.source:null;
    if(origin==='reconstruction'&&src)text.appendChild(el('span','pipeline-object-model-meta',
      `来源 ${segLabel(src.segment)} · ${fmt(src.startS)}–${fmt(src.endS)} s`+(m.quality&&Object.keys(m.quality).length?' · '+quality(m.quality):'')));
    if(origin==='primitive_completion'){
      const c=m.completion?.checks||{};
      text.appendChild(el('span','pipeline-object-model-meta',[m.sourceModel?'补全自 '+m.sourceModel:null,
        Number.isFinite(c.outsideFraction)?`表面在外 ${Math.round(100*c.outsideFraction)}%`:null,
        Number.isFinite(c.carvedFraction)?`被视线穿透 ${Math.round(100*c.carvedFraction)}%`:null].filter(Boolean).join(' · ')));
    }
    const used=m.usedBy||[];
    if(used.length){const usage=el('details','library-model-usage');usage.appendChild(el('summary',null,'使用位置（'+used.length+'）'));text.appendChild(usage);usage.appendChild(el('span','pipeline-object-model-meta',used.length?'使用中：'+used.map(u=>u.scope==='recording'?`录制 ${u.recording}（整条）`:`录制 ${u.recording} · ${segLabel(u.segment)}`).join('；'):'未被使用'));}
    text.appendChild(el('span','pipeline-object-model-meta','sha '+sha12(m.modelSha256)));
    li.appendChild(text);
    if(ctx){const actions=el('details','library-model-actions');actions.open=library.editing===m.modelId;
      actions.appendChild(el('summary',null,'管理'));actions.appendChild(libraryActions(m,ctx));li.appendChild(actions);}
    return li;
  }
  /* library management (8796 POST /api/object-models/<id>/library -> s015 library): rename, recommend, archive /
     restore. Only the library index changes; the model, its hash and every selection stay as they are. */
  function libraryActions(m,ctx){
    const row=el('span','pipeline-model-library-actions');
    const send=(body,done)=>{library.message=null;ctx.request('/api/object-models/'+encodeURIComponent(m.modelId)+'/library',body)
      .then(v=>{library.models=v.models||library.models;library.message=done;}).catch(e=>{library.message='没有改成：'+e.message;}).finally(()=>ctx.rerender());};
    if(library.editing===m.modelId){
      const input=el('input');input.type='text';input.maxLength=80;input.value=m.versionLabel||'';input.placeholder='版本名（留空则用原名）';input.setAttribute('aria-label','版本名');
      const ok=el('button','small','保存');ok.type='button';ok.onclick=()=>{library.editing=null;send({label:input.value.trim()},'已改名');};
      const no=el('button','small quiet','取消');no.type='button';no.onclick=()=>{library.editing=null;ctx.rerender();};
      row.append(input,ok,no);return row;}
    if(m.pending){const ok=el('button','small','确认加入模型库');ok.type='button';ok.onclick=()=>send({confirm:true},'已加入模型库');row.appendChild(ok);}
    if(m.mesh?.path){const u='/'+String(m.mesh.path).replace(/^outputs\//,'');const a=el('a','small quiet','下载网格');a.href=u;a.download=m.modelId+'.obj';row.appendChild(a);
      if(m.mesh.descriptor){const d=el('a','small quiet','下载说明');d.href='/'+String(m.mesh.descriptor).replace(/^outputs\//,'');d.download=m.modelId+'.descriptor.json';row.appendChild(d);}}
    const rename=el('button','small quiet','改名');rename.type='button';rename.onclick=()=>{library.editing=m.modelId;ctx.rerender();};row.appendChild(rename);
    if(!m.recommended&&!m.archived&&!m.pending){const rec=el('button','small quiet','设为推荐');rec.type='button';rec.title='把它设为这个物体的推荐版本';
      rec.onclick=()=>send({recommend:true},'已设为推荐');row.appendChild(rec);}
    if(m.archived){const back=el('button','small quiet','恢复');back.type='button';back.onclick=()=>send({archive:false},'已恢复');row.appendChild(back);}
    else if(!m.recommended){const arc=el('button','small quiet','归档');arc.type='button';
      arc.title=(m.usedBy||[]).length?'仍有录制在使用它：归档只是从列表里隐藏，已选的录制不受影响':'从列表里隐藏，文件保留，可随时恢复';
      arc.onclick=()=>send({archive:true},'已归档（文件保留）');row.appendChild(arc);}
    return row;
  }
  /* a small point preview of the mesh (vertices of the OBJ, oblique view), drawn once per mesh path */
  const previews={};
  function meshPreview(path){
    const c=el('canvas','pipeline-model-preview');c.width=72;c.height=72;c.title='模型预览（顶点）';
    const url='/'+String(path).replace(/^outputs\//,'');
    const draw=(V,cv=c)=>{const g=cv.getContext('2d');if(!g||!V.length)return;
      const mn=[0,1,2].map(k=>Math.min(...V.map(v=>v[k]))),mx=[0,1,2].map(k=>Math.max(...V.map(v=>v[k])));
      const ctr=mn.map((v,k)=>(v+mx[k])/2),span=Math.max(...mx.map((v,k)=>v-mn[k]))||1;
      const a=0.6,b=0.45,ca=Math.cos(a),sa=Math.sin(a),cb=Math.cos(b),sb=Math.sin(b);
      g.fillStyle='#8fd3c1';
      for(const v of V){const x=(v[0]-ctr[0])/span,y=(v[1]-ctr[1])/span,z=(v[2]-ctr[2])/span;
        const x1=ca*x+sa*y,y1=-sa*x+ca*y,y2=cb*z-sb*y1;g.fillRect(36+58*x1,36-58*y2,1,1);}};
    if(previews[url]&&previews[url].V)draw(previews[url].V);
    else if(!previews[url]){previews[url]={};fetch(url,{cache:'force-cache'}).then(r=>r.ok?r.text():'').then(t=>{
      const V=[];for(const line of t.split('\n'))if(line.startsWith('v ')){const p=line.split(/\s+/);V.push([+p[1],+p[2],+p[3]]);}
      const step=Math.max(1,Math.floor(V.length/3000));previews[url].V=V.filter((_,i)=>i%step===0);
      for(const cv of document.querySelectorAll('canvas.pipeline-model-preview[data-url="'+url+'"]'))draw(previews[url].V,cv);}).catch(()=>{});}
    c.dataset.url=url;return c;
  }
  global.EgoObjectModelNode={renderCard,renderLibrary,libraryModels:()=>library.models||[],status:m=>m?[m.modelId||STATUS[m.status]||m.status,SOURCE[m.source]].filter(Boolean).join(' · '):''};
})(window);
