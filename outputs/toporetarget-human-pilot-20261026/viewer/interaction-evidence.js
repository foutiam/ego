/* Source-bound interaction evidence. Rendering never submits computation. */
(function(){
  'use strict';
  const list=value=>Array.isArray(value)?value:[];
  const finite=value=>typeof value==='number'&&Number.isFinite(value);
  const node=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=String(text);return e;};
  const idOf=e=>e.execution_id||e.executionId||e.id;
  const clipOf=e=>e.source_operation_id||e.clip||e.binding?.request?.clip;
  function filterEpisodes(data,clip,scope='clip',robot){
    return list(data?.episodes).filter(e=>(scope==='all'||clipOf(e)===clip)&&(!robot||e.target_robot===robot));
  }
  function cellStatus(cell){
    if(cell.verified===true||['verified','occupied','success'].includes(cell.status)||(!cell.status&&cell.episode_id&&cell.descriptor))return'verified';
    if(cell.excluded===true||cell.status==='excluded')return'excluded';
    if(['searched_without_success','search_failed','search_unsuccessful','failed'].includes(cell.status))return'failed';
    return'unknown';
  }
  function projectCoverage(data,clip,scope='clip',source='union',scene='all'){
    const domain=data?.domain||{},archive=data?.archive||{};
    const ys=list(domain.axes).find(a=>a.id==='contact_height')?.bins||['下部','中部','上部'];
    const xs=list(domain.axes).find(a=>a.id==='reference_finger_sector')?.bins||['0–90°','90–180°','180–270°','270–360°'];
    const scenes=list(domain.scene_ids).filter(id=>(scope==='all'||id.split(':')[0]===clip)&&(scene==='all'||id===scene));
    const records=source==='human'?[]:[...list(archive.cells),...list(archive.gaps)];
    return scenes.map(sceneId=>({scene_id:sceneId,rows:ys,columns:xs,cells:ys.flatMap((_,y)=>xs.map((__,x)=>{
      const matches=records.filter(c=>c.scene_id===sceneId&&Number(c.height_bin)===y&&Number(c.azimuth_bin)===x);
      return{scene_id:sceneId,height_bin:y,azimuth_bin:x,status:matches.some(c=>cellStatus(c)==='verified')?'verified':matches.some(c=>cellStatus(c)==='excluded')?'excluded':matches.some(c=>cellStatus(c)==='failed')?'failed':'unknown',records:matches};
    }))}));
  }
  function coverageCounts(data,clip,scope='clip',source='union',scene='all'){
    const cells=projectCoverage(data,clip,scope,source,scene).flatMap(f=>f.cells),episodes=filterEpisodes(data,clip,scope);
    const allowedIds=new Set(episodes.map(idOf));
    return{domain:cells.length,verified:source==='human'?null:cells.filter(c=>c.status==='verified').length,unrun:source==='human'?null:cells.filter(c=>c.status==='unknown').length,failed:source==='human'?null:cells.filter(c=>c.status==='failed').length,excluded:source==='human'?null:cells.filter(c=>c.status==='excluded').length,unlocalized:source==='human'?null:list(data?.archive?.unknown_attempts).filter(e=>allowedIds.has(e.execution_id)).length};
  }
  function localSummary(methods){
    const rows=list(methods),identity=m=>m.executionId||m.execution_id;
    const identities=rows.map(identity).filter(Boolean),qualified=rows.filter(m=>m.qualified===true&&identity(m)).map(identity);
    return{items:rows.length,distinct:new Set(identities).size,qualified:new Set(qualified).size,unbound:rows.filter(m=>!identity(m)).length,allHaveExecutionId:rows.every(m=>Boolean(identity(m)))};
  }
  function safeUrl(value){
    if(typeof value!=='string'||!value)return null;
    try{const u=new URL(value,document.baseURI);if(u.protocol==='file:')return u.href;if(['http:','https:'].includes(u.protocol)&&['127.0.0.1','localhost'].includes(u.hostname))return u.href;}catch{}return null;
  }
  function fileUrl(local,http){return safeUrl(location.protocol==='file:'?local:http||local);}
  function sceneLabel(id){return String(id).replace(':offset-left',' · 左移场景').replace(':offset-right',' · 右移场景');}
  function methodLabel(e){if(e.sensitivity_of)return'步长敏感性（非新增独立成功）';if(e.binding?.reference_strategy==='hand_relative_contact')return e.task_pass?'有界末端修复':'接触参考修复';return(e.method==='cem'?'有界物理搜索':'有界接触修正')+(e.proposal==='coverage_guided'?' · 覆盖提案':' · 纯搜索提案');}
  function metric(parent,label,value){const item=node('div','ie-metric');item.append(node('strong',null,value===null||value===undefined?'—':value),node('span',null,label));parent.appendChild(item);}
  function link(parent,label,url,download){url=safeUrl(url);if(!url)return;const a=node('a',null,label);a.href=url;a.target='_blank';a.rel='noopener';if(download)a.download=download;parent.appendChild(a);}
  function status(parent,label,value){parent.appendChild(node('span','ie-status '+(value===true?'pass':value===false?'fail':'unknown'),label+'：'+(value===true?'通过':value===false?'未通过':'未知')));}
  function selectControl(parent,label,options,value,onchange){const wrap=node('label','ie-control'),select=node('select');wrap.appendChild(node('span',null,label));select.setAttribute('aria-label',label);for(const [key,text]of options){const option=node('option',null,text);option.value=key;select.appendChild(option);}select.value=value;select.onchange=()=>onchange(select.value);wrap.appendChild(select);parent.appendChild(wrap);return select;}
  let context=null,panel=null,lastClip=null,signature='',scope='clip',source='union',scene='all',selected='',tactile='target',executionOpen=false;
  function renderLocal(parent,ctx){
    const rows=list(ctx.physicalMethods),summary=localSummary(rows),card=node('section','ie-local');
    card.appendChild(node('h4',null,(ctx.clip||'当前片段')+' · 当前节点匹配的物理结果'));
    card.appendChild(node('p','ie-note',summary.items?`${summary.items}个结果项 · ${summary.distinct}条已登记执行 · ${summary.qualified}条动作监督合格${summary.unbound?'；另有'+summary.unbound+'项未登记执行身份':''}。仅统计当前来源、方法、本体和配置；不与小试档案相加。`:'当前选择无匹配物理缓存；沿用上方“一键计算”补齐依赖。其他片段的成功不会作为本片段结果。'));
    if(rows.length){const table=node('table','ie-local-table'),head=node('tr');for(const label of ['方法／本体','拿放验收','来源一致性','抬升／终点／穿透','文件'])head.appendChild(node('th',null,label));table.appendChild(head);
      const mm=x=>finite(x)?(x*1000).toFixed(1)+'mm':'—';
      for(const m of rows){const unknown=m.sourceFinalGoalObserved===false,tr=node('tr');tr.appendChild(node('td',null,(m.id||m.label)+' · '+(m.embodiment||'未登记本体')));tr.appendChild(node('td',!unknown&&m.physicalPass?'ie-good':'ie-warn',unknown?'终点未观测 · 任务状态未知':m.physicalPass===true?'通过':m.physicalPass===false?'未通过':'未知'));tr.appendChild(node('td',null,m.reconstructionAssessment?.passesDevelopmentResidualScreen===true?'开发残差通过':'未通过／未验收'));tr.appendChild(node('td',null,[mm(m.metrics?.maximum_object_lift_m),mm(m.metrics?.final_reference_error_m),mm(m.metrics?.maximum_penetration_m)].join(' / ')));const files=node('td');for(const a of list(m.artifacts).filter(a=>/报告|动作|触觉/.test(a.label)).slice(0,3))link(files,a.label,a.url);tr.appendChild(files);table.appendChild(tr);}const scroll=node('div','ie-table-scroll');scroll.appendChild(table);card.appendChild(scroll);
    }
    parent.appendChild(card);
  }
  function drawCoverage(parent,data,ctx){
    const counts=coverageCounts(data,ctx.clip,scope,source,scene),details=node('details','ie-coverage'),summary=node('summary',null,'交互覆盖与缺口 · Wuji左手工具档案');details.open=scope==='all'||counts.domain>0;details.appendChild(summary);
    if(!counts.domain){details.appendChild(node('p','ie-empty',`${ctx.clip} 未纳入这轮有限小试域，尚无其交互覆盖档案。可明确切换“全部小试参考”查看 normal-1／adjust-10；不替代本片段结果。`));parent.appendChild(details);return;}
    const tools=node('div','ie-tools');selectControl(tools,'覆盖来源',[['union','H ∪ Sim · 合集'],['sim','Sim only · 仿真'],['human','H only · 真人']],source,value=>{source=value;draw();});
    const available=projectCoverage(data,ctx.clip,scope,'union','all');selectControl(tools,'场景分面',[['all','全部场景 · 分面显示'],...available.map(f=>[f.scene_id,sceneLabel(f.scene_id)])],scene,value=>{scene=value;draw();});details.appendChild(tools);
    const metrics=node('div','ie-metrics');for(const [key,label]of [['domain','配置域格数'],['verified','已发现格'],['unrun','无已定位试算的格'],['failed','搜索未成功的格'],['unlocalized','无法定位到格的试算'],['excluded','明确排除格']])metric(metrics,label,counts[key]);details.appendChild(metrics);
    if(source==='human')details.appendChild(node('p','ie-note','真人接触区域没有独立核验，H-only保持未知。原始压力计数不直接成为杯面接触点或牛顿级真值。'));
    const grid=node('div','ie-facets');for(const facet of projectCoverage(data,ctx.clip,scope,source,scene)){const card=node('section','ie-facet');card.appendChild(node('h5',null,sceneLabel(facet.scene_id)));const table=node('table');let tr=node('tr');tr.appendChild(node('th',null,'高度／方位'));for(const x of facet.columns)tr.appendChild(node('th',null,x.label||x));table.appendChild(tr);facet.rows.forEach((y,yi)=>{tr=node('tr');tr.appendChild(node('th',null,y.label||y));for(const cell of facet.cells.filter(c=>c.height_bin===yi)){const td=node('td','ie-cell '+cell.status,cell.status==='verified'?'✓':cell.status==='failed'?'×':cell.status==='excluded'?'−':'·');td.title=sceneLabel(cell.scene_id)+' · '+(cell.height_bin+1)+'/'+(cell.azimuth_bin+1)+' · '+({verified:'已发现',failed:'搜索未成功',excluded:'明确排除',unknown:'未测试／未知'})[cell.status];tr.appendChild(td);}table.appendChild(tr);});card.appendChild(table);grid.appendChild(card);}details.appendChild(grid);
    details.appendChild(node('p','ie-note','✓ 已发现　× 搜索未成功　· 未测试／未知　− 明确排除。已发现格数只是所声明域的下界，搜索未成功不代表不可行，也不代表策略能力。'));
    details.appendChild(node('p','ie-probe','尚未运行冻结档案后的独立 probe；不生成完备性置信区间。触觉证据不清的缺口优先采集，事件可信但执行覆盖不足的缺口优先仿真。'));parent.appendChild(details);
  }
  function tactilePlot(parent,episode){
    const series=episode.tactile_series||{},times=list(series.time),values=list(tactile==='target'?series.target_normal:series.normal);
    if(!times.length||!values.length){parent.appendChild(node('p','ie-note','此执行未导出模拟触觉序列。'));return;}
    const tools=node('div','ie-tools');selectControl(tools,'触觉接触类别',[['target','目标杯专属接触'],['all','全部接触 · 含桌面／自碰']],tactile,value=>{tactile=value;draw();});parent.appendChild(tools);
    const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 700 180');svg.setAttribute('role','img');svg.setAttribute('aria-label','五指模拟法向接触力时间序列');svg.classList.add('ie-tactile');
    const max=Math.max(.1,...values.flat().filter(finite)),start=times[0],duration=Math.max(.001,times.at(-1)-start),colors=['#8de0d3','#7bacde','#cfabf4','#e2bc7c','#e48f99'];
    for(let i=0;i<4;i++){const y=150-i*44,line=document.createElementNS(ns,'path');line.setAttribute('d',`M40 ${y} H690`);line.setAttribute('class','ie-chart-grid');svg.appendChild(line);const label=document.createElementNS(ns,'text');label.setAttribute('x','4');label.setAttribute('y',String(y+4));label.textContent=(max*i/3).toFixed(2);svg.appendChild(label);}
    for(let finger=0;finger<5;finger++){const path=document.createElementNS(ns,'path'),points=[];values.forEach((row,i)=>{if(finite(row?.[finger])&&finite(times[i]))points.push((points.length?'L':'M')+(40+650*(times[i]-start)/duration).toFixed(1)+' '+(150-132*row[finger]/max).toFixed(1));});path.setAttribute('d',points.join(' '));path.setAttribute('stroke',colors[finger]);path.setAttribute('fill','none');path.setAttribute('stroke-width','1.7');svg.appendChild(path);}
    const end=document.createElementNS(ns,'text');end.setAttribute('x','635');end.setAttribute('y','174');end.textContent=times.at(-1).toFixed(2)+'s';svg.appendChild(end);parent.appendChild(svg);
    const legend=node('div','ie-legend');['拇指','食指','中指','无名指','小指'].forEach((name,i)=>{const label=node('span',null,name);label.style.color=colors[i];legend.appendChild(label);});parent.appendChild(legend);parent.appendChild(node('p','ie-note',(tactile==='target'?'目标杯专属：排除桌面／自碰。':'全部碰撞：含桌面／自碰。')+'纵轴为模拟法向载荷 N；人体原始压力仍为独立 counts，不能互换。'));
  }
  function drawEpisode(parent,data,ctx){
    const episodes=filterEpisodes(data,ctx.clip,scope);if(!episodes.length)return;
    if(!episodes.some(e=>idOf(e)===selected))selected=idOf(episodes.find(e=>e.independent_task_success===true)||episodes[0]);
    const selectedEpisode=episodes.find(e=>idOf(e)===selected),details=node('details','ie-execution');details.open=executionOpen;details.ontoggle=()=>{executionOpen=details.open;};details.appendChild(node('summary',null,'配对回放、模拟触觉与执行证据 · '+episodes.length+' 次本轮试算'));
    const tools=node('div','ie-tools');selectControl(tools,'小试执行记录',episodes.map(e=>[idOf(e),clipOf(e)+' · '+methodLabel(e)+' · '+sceneLabel(e.scene_id)]),selected,value=>{selected=value;draw();});details.appendChild(tools);
    details.appendChild(node('p','ie-note',`来源 ${clipOf(selectedEpisode)}（${selectedEpisode.source_handedness==='left'?'左手':selectedEpisode.source_handedness||'未知'}） · 实际目标 ${selectedEpisode.target_robot||'未登记'}（${selectedEpisode.target_handedness||'未知'}） · ${selectedEpisode.purpose==='task_augmentation'?'任务保持增广':'来源重建'}。当前录制选择 ${ctx.clip}；本档案不会改写当前节点输入。`));
    const badges=node('div','ie-badges');status(badges,'物理',selectedEpisode.physics_pass);status(badges,'完整任务',selectedEpisode.task_pass);status(badges,'来源一致性',selectedEpisode.source_consistency?.pass);details.appendChild(badges);
    if(selectedEpisode.sensitivity_of)details.appendChild(node('p','ie-note','此项为同初态、同目标的步长敏感性复核，不增加独立任务成功或覆盖格。'));
    const files=location.protocol==='file:'?selectedEpisode.files:selectedEpisode.http_files,grid=node('div','ie-videos'),videos=[];
    for(const [key,label]of [['source_video','原相机分析缓存（约8Hz）'],['retarget_video','重定向目标'],['clean_video','真实物理执行'],['diagnostic_video','接触与来源诊断']]){const card=node('article');card.appendChild(node('h5',null,label));const url=safeUrl(files?.[key]);if(url){const video=node('video');video.src=url;video.controls=true;video.preload='metadata';video.playsInline=true;card.appendChild(video);videos.push(video);const links=node('div','ie-links');link(links,'打开',url);if(!window.ReviewVideoDownloads)link(links,'下载视频',url,clipOf(selectedEpisode)+'-'+key+'.mp4');card.appendChild(links);}else card.appendChild(node('p','ie-note','没有此画面'));grid.appendChild(card);}details.appendChild(grid);
    const media=node('div','ie-tools'),play=node('button',null,'联动播放');let playing=false;
    const setPlaying=value=>{playing=value;play.textContent=value?'暂停':'联动播放';play.setAttribute('aria-pressed',String(value));};setPlaying(false);
    const stop=()=>{setPlaying(false);videos.forEach(v=>v.pause());};
    for(const video of videos)video.onended=()=>{if(videos.every(v=>v.ended))setPlaying(false);};
    play.onclick=async()=>{if(playing){stop();return;}if(videos.every(v=>v.ended))for(const v of videos)v.currentTime=0;setPlaying(true);const result=await Promise.allSettled(videos.map(v=>v.play()));if(result.some(r=>r.status==='rejected'))stop();};
    media.append(play,node('span','ie-note','从各视频起点联动；不作为逐帧物理同步证据。'));details.appendChild(media);
    const stats=node('div','ie-metrics');metric(stats,'最大抬升',finite(selectedEpisode.maximum_lift_m)?(selectedEpisode.maximum_lift_m*1000).toFixed(1)+'mm':null);metric(stats,'终点误差',finite(selectedEpisode.task_error_m)?(selectedEpisode.task_error_m*1000).toFixed(1)+'mm':null);metric(stats,'最大穿透',finite(selectedEpisode.maximum_penetration_m)?(selectedEpisode.maximum_penetration_m*1000).toFixed(2)+'mm':null);metric(stats,'执行ID',String(idOf(selectedEpisode)).slice(0,12)+'…');details.appendChild(stats);
    tactilePlot(details,selectedEpisode);const artifacts=node('div','ie-links');link(artifacts,'物理报告',fileUrl(selectedEpisode.report_url,selectedEpisode.http_report_url));link(artifacts,'动作／状态与触觉',files?.trace);link(artifacts,'逐接触物理证据',files?.contacts);details.appendChild(artifacts);
    details.appendChild(node('p','ie-note','原画面是分析采样缓存，不是完整原始录制；完整双目／原SDK／EMF／压力请使用本页01或09的对齐 Ego 数据导出。Wuji左手工具轨迹未获得Sharpa动作监督资格。'));
    const lineage=node('details','ie-lineage');lineage.appendChild(node('summary',null,'执行血缘与首错'));lineage.appendChild(node('pre',null,JSON.stringify({execution_id:idOf(selectedEpisode),initial_state_id:selectedEpisode.initial_state_id,source:clipOf(selectedEpisode),target_robot:selectedEpisode.target_robot,purpose:selectedEpisode.purpose,first_failure:selectedEpisode.first_failure_assessment||selectedEpisode.first_failure,source_consistency:selectedEpisode.source_consistency,binding:selectedEpisode.binding},null,2)));details.appendChild(lineage);parent.appendChild(details);
  }
  function draw(){
    if(!context||!panel)return;const data=window.EGO_INTERACTION_EVIDENCE||{};
    for(const video of panel.querySelectorAll('video'))video.pause();panel.replaceChildren();
    const head=node('div','ie-heading');head.appendChild(node('h3',null,'交互覆盖、执行与缺口'));head.appendChild(node('span','ie-scope-tag',scope==='all'?'全局小试参考 · 非当前节点结果':(context.clip||'正在读取录制')+' · 当前片段'));panel.appendChild(head);
    const tools=node('div','ie-tools');selectControl(tools,'证据范围',[['clip','当前片段'],['all','全部小试参考']],scope,value=>{scope=value;scene='all';selected='';draw();});tools.appendChild(node('span','ie-note','查看与筛选不启动计算。'));panel.appendChild(tools);
    renderLocal(panel,context);
    if(!data.schema){panel.appendChild(node('p','ie-empty','小试档案未载入；当前片段的计算与原有缓存仍可使用。'));return;}
    const episodes=filterEpisodes(data,context.clip,scope),budget=data.budget||{},archive=data.archive||{},cost=node('div','ie-cost');
    cost.appendChild(node('strong',null,'小试总成本：'+(budget.actual_attempts??'—')+' 次真实执行（8次比较＋2次修复＋1次敏感性）'));
    cost.appendChild(node('span',null,`${archive.N_source_operations??'—'}条来源 · ${archive.N_initial_states??'—'}个配置初态 · ${archive.N_episodes_unique??'—'}份不同轨迹含5条历史；不等于16次新计算。`));panel.appendChild(cost);
    panel.appendChild(node('p','ie-note',scope==='clip'?`本片段在该轮小试中有 ${episodes.length} 次试算；与上方当前配置的同源回放分开。`:'当前显示全部有限小试，仅供比较；不把其他片段的轨迹当成当前录制结果。'));
    if(data.generated_at)panel.appendChild(node('p','ie-note','档案快照：'+new Date(data.generated_at).toLocaleString('zh-CN',{timeZone:'Asia/Singapore',hour12:false})+'（新加坡时间）；源文件指纹见导出记录。'));drawCoverage(panel,data,context);drawEpisode(panel,data,context);
    const exports=node('details','ie-exports');exports.appendChild(node('summary',null,'档案与来源导出'));const links=node('div','ie-links');for(const [key,label]of [['domain','有限工作域'],['coverage','覆盖档案'],['episodes','执行血缘'],['summary','成本与结论'],['tool_package','Wuji工具包 · 非Sharpa监督']]){const value=data.exports?.[key];if(value)link(links,label,fileUrl(value.file_url,value.http_url),key==='tool_package'?'wuji-left-tool-packet.zip':undefined);}link(links,'档案来源指纹','viewer/interaction-evidence-provenance.json');exports.appendChild(links);exports.appendChild(node('p','ie-note','本轮原始8次比较为0/8任务通过；两次修复得到1条条件增广候选，敏感性复核不算第二个独立成功。未证明覆盖提案优势。Sharpa是新生成器默认目标，但跨侧生成桥接尚未接通；此档案保持实际Wuji左手身份。'));panel.appendChild(exports);
  }
  function render(ctx){
    if(!ctx?.host)return;if(!panel){panel=node('section','interaction-evidence');panel.id='interactionEvidence';ctx.host.appendChild(panel);}else if(panel.parentNode!==ctx.host)ctx.host.appendChild(panel);
    panel.hidden=!['physics','improve','output'].includes(ctx.stage);if(panel.hidden){for(const video of panel.querySelectorAll('video'))video.pause();return;}
    if(lastClip!==ctx.clip){scope='clip';source='union';scene='all';selected='';lastClip=ctx.clip;}
    context=ctx;const next=JSON.stringify([ctx.clip,ctx.stage,ctx.selection,ctx.snapshot?.sourceBundle,ctx.snapshot?.targetRevision,list(ctx.physicalMethods).map(m=>[m.id,m.executionId,m.clean,m.qualified,m.physicalPass,m.sourceFinalGoalObserved]),window.EGO_INTERACTION_EVIDENCE?.generated_at]);if(next===signature)return;signature=next;draw();
  }
  function invalidate(){signature='';lastClip=null;context=null;if(panel){for(const video of panel.querySelectorAll('video'))video.pause();panel.replaceChildren();panel.hidden=true;}}
  window.EgoInteractionEvidence={render,invalidate,filterEpisodes,cellStatus,projectCoverage,coverageCounts,localSummary,safeUrl};
})();
