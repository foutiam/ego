(() => {
'use strict';
const $ = id => document.getElementById(id), canvas = $('worldCanvas'), ctx = canvas.getContext('2d');
let state = null, config = null, token = null, ready = false, receivedAt = 0, lastSaved = '', lastPreview = 0;
const display = new WorldDisplay(), egoDisplay = new WorldDisplay.EgoDisplay();
let viewAim=null, fittedEgo=false;
let yaw = -1.05, pitch = .85, distance = .75, drag = null;
const color = ['#ffbc6b','#77cdeb','#80d3b1','#a8a4f8','#eb8fbc'];
const chains = [['wrist','thumb_metacarpal','thumb_proximal','thumb_distal','thumb_tip'],
...['index','middle','ring','little'].map(f=>['wrist',f+'_metacarpal',f+'_proximal',f+'_intermediate',f+'_distal',f+'_tip'])];
const sub=(a,b)=>a.map((x,i)=>x-b[i]),dot=(a,b)=>a.reduce((v,x,i)=>v+x*b[i],0);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const unit=a=>{let n=Math.hypot(...a);return a.map(x=>x/n);};
const transform=(T,p)=>T.slice(0,3).map(r=>dot(r.slice(0,3),p)+r[3]);
function rotation(x,y,z){const [a,b,c]=[x,y,z].map(d=>d*Math.PI/180),cx=Math.cos(a),sx=Math.sin(a),cy=Math.cos(b),sy=Math.sin(b),cz=Math.cos(c),sz=Math.sin(c);return [[cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx],[sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx],[-sy,cy*sx,cy*cx]];}
function fill(c){lastSaved=JSON.stringify(c);config=structuredClone(c);$('config').value=JSON.stringify(c,null,2);$('source').value=c.camera;$('profile').value=c.exo_profile;$('square').value=c.table_square_mm;$('tableConfirmed').checked=c.table_confirmed;$('egoEnabled').checked=c.ego_enabled;$('egoImuEnabled').checked=c.ego_imu_enabled;$('mountMode').value=c.mount_confirmed?'confirmed':c.mount_preview?'rough_preview':'disabled';$('mountNote').value=c.mount_note||'';$('offset').value=c.glove_time_offset_ms;const T=c.T_wrist_from_block;['px','py','pz'].forEach((id,i)=>$(id).value=T?+(T[i][3]*1000).toFixed(3):'');const angles=T?[Math.atan2(T[2][1],T[2][2]),Math.asin(Math.max(-1,Math.min(1,-T[2][0]))),Math.atan2(T[1][0],T[0][0])]:null;['rx','ry','rz'].forEach((id,i)=>$(id).value=angles?+(angles[i]*180/Math.PI).toFixed(3):'');}
function status(){if(!state)return;const showing=display.sample(performance.now());$('status').textContent=showing?.holding?'短时保持上一有效姿态，等待标签恢复；当前没有新的定位测量':state.reason||'等待定位';$('mode').textContent=showing?.holding?'短时保持 · 等待重识别':state.available?(state.mount_quality==='rough_preview'?'世界系手骨架 · 粗量预览':'世界系手套已定位'):state.tracking_fresh?'标定块已定位':'待定位 / 标定';const m=state;$('mountNotice').hidden=m.mount_quality!=='rough_preview';$('mountNotice').textContent='安装未验证：'+(m.mount_note||'使用估计安装参数');const fields=[`桌面格长 ${m.config.table_square_mm} mm · 当前相机 ${m.config.camera}`,`桌面角点 ${m.board_corner_count??0} · 标签 ${(m.detected_marker_ids||[]).join(', ')||'未检测到'}`];if(m.skeleton)fields.push(`手套骨架 ${m.skeleton.names.length} 节点 · 桌面世界坐标`);if(m.board_corners_by_eye)fields.push(`A / B 角点 ${m.board_corners_by_eye.join(' / ')}`);if(m.table_quality)fields.push(`桌面重投影 ${m.table_quality.reprojection_rms_px.toFixed(2)} px`);if(m.hand_quality)fields.push(`标定块重投影 ${m.hand_quality.reprojection_rms_px.toFixed(2)} px`);if(Number.isFinite(m.pairing_delta_ms))fields.push(`接收时间配对差 ${m.pairing_delta_ms.toFixed(1)} ms（不是实际同步精度）`);if(Number.isFinite(m.processing_ms))fields.push(`定位处理 ${m.processing_ms.toFixed(1)} ms`);if(m.latency_ms)fields.push(`EXO 接收到位姿 ${m.latency_ms.receipt_to_pose_ms.toFixed(1)} ms · 当前位姿年龄 ${m.frame_age_ms.toFixed(1)} ms`);if(Number.isFinite(m.glove_age_ms))fields.push(`手指输入年龄 ${(m.glove_input_age_ms??m.glove_age_ms).toFixed(1)} ms · 最新手指＋最近实测腕位姿（异步显示）`);fields.push('低延迟显示 · 无插值等待；数据年龄不包含传感器曝光与屏幕扫描');$('metrics').textContent=fields.join('\n');egoStatus();const cal=m.stereo_calibration;$('calibrationStatus').textContent=`${cal.message}\n本次采样 ${cal.samples} 组${cal.saved_quality?` · 已保存 ${cal.saved_quality.samples} 组标定，留出误差 ${cal.saved_quality.held_out_max_rms_px.toFixed(2)} px`:""} · 桌面 ${m.table_anchor?'已锁定':m.anchor_requested?'等待稳定板画面':'未锁定'}`;}
function draw(){const r=canvas.getBoundingClientRect(),dpr=Math.min(devicePixelRatio,2);if(canvas.width!==Math.round(r.width*dpr)||canvas.height!==Math.round(r.height*dpr)){canvas.width=Math.round(r.width*dpr);canvas.height=Math.round(r.height*dpr);}ctx.setTransform(dpr,0,0,dpr,0,0);const W=r.width,H=r.height;ctx.clearRect(0,0,W,H);const s=(config?.table_square_mm||34)/1000,aim=viewAim||[4*s,-2.5*s,.04];const eye=[distance*Math.cos(yaw)*Math.cos(pitch),distance*Math.sin(yaw)*Math.cos(pitch),distance*Math.sin(pitch)].map((x,i)=>x+aim[i]);const forward=unit(sub(aim,eye)),right=unit(cross(forward,[0,0,1])),up=cross(right,forward);function p(v){const q=sub(v,eye),z=dot(q,forward);if(z<.02)return null;return [W/2+dot(q,right)*H*.85/z,H*.53-dot(q,up)*H*.85/z];}function line(a,b,c,width=1){a=p(a);b=p(b);if(!a||!b)return;ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.strokeStyle=c;ctx.lineWidth=width;ctx.stroke();}function label(v,text,c){v=p(v);if(!v)return;ctx.fillStyle=c;ctx.font='12px system-ui';ctx.fillText(text,v[0]+5,v[1]-5);}for(let i=-10;i<=10;i++){line([i*.05,-.5,0],[i*.05,.5,0],'#284251');line([-.5,i*.05,0],[.5,i*.05,0],'#284251');}const board=[[0,0,0],[8*s,0,0],[8*s,-5*s,0],[0,-5*s,0]];board.forEach((v,i)=>line(v,board[(i+1)%4],'#d0d9c9',2));label(board[0],'桌面原点','#d0d9c9');[[.1,0,0],[0,.1,0],[0,0,.1]].forEach((v,i)=>{const c=['#f28d80','#8bd6a9','#82baf8'][i];line([0,0,0],v,c,3);label(v,['X','Y','Z'][i],c);});const shown=display.sample(performance.now());ctx.globalAlpha=shown?.opacity??1;if(shown?.block_vertices){const v=shown.block_vertices;v.forEach((a,i)=>v.forEach((b,j)=>{if(j>i&&[1,2,4].includes(i^j))line(a,b,'#e6bb70',2);}));label(v[7],'手背块','#e6bb70');}if(shown){if(shown.mount_quality==='rough_preview'){ctx.fillStyle='#e6bb70';ctx.font='14px system-ui';ctx.fillText(shown.holding?'短时保持 · 等待标签重识别':'实时手骨架 · 粗量安装预览',20,28);}const sk=shown,map=new Map(sk.names.map((n,i)=>[n,sk.positions_world_m[i]]));chains.forEach((nodes,f)=>{for(let i=1;i<nodes.length;i++)if(map.has(nodes[i-1])&&map.has(nodes[i]))line(map.get(nodes[i-1]),map.get(nodes[i]),color[f],4);});for(const v of sk.positions_world_m){const a=p(v);if(a){ctx.beginPath();ctx.arc(...a,3,0,Math.PI*2);ctx.fillStyle='#f4f7fa';ctx.fill();}}}else{ctx.fillStyle='#a4bac7';ctx.font='14px system-ui';ctx.fillText(state?.table_anchor?'将手背标签放入 EXO 两目共同视野':'等待桌面坐标锁定',20,28);}ctx.globalAlpha=1;const head=egoDisplay.sample(performance.now());if(head){ctx.globalAlpha=head.opacity;head.frusta_world_m.forEach((v,i)=>{const c=head.orientation_only?(i?'#f6d598':'#e8b46f'):(i?'#b9a0ff':'#66def1');for(let j=1;j<=4;j++){line(v[0],v[j],c,2);line(v[j],v[1+j%4],c,2);}label(v[0],'EGO cam'+i+(head.orientation_only?'（IMU · 位置保持）':head.holding?'（保持）':''),c);});line(head.frusta_world_m[0][0],head.frusta_world_m[1][0],'#c2eff5',3);ctx.globalAlpha=1;}requestAnimationFrame(draw);}
function egoStatus(){
  const h=state?.ego_head,shown=egoDisplay.sample(performance.now());
  $('egoViews').hidden=!h?.enabled;
  $('egoStatus').textContent=shown?.holding?'EGO 短时保持 · 等待桌面板重新入镜':h?.reason||'等待 EGO 状态';
  const fields=[];
  if(h?.board_corners_by_eye)fields.push(`EGO cam0 / cam1 角点 ${h.board_corners_by_eye.join(' / ')}`);
  if(h?.quality)fields.push(`最近视觉重投影 ${h.quality.reprojection_rms_px.toFixed(2)} px · 设备自报相机参数`);
  if(h?.camera_centers_world_m)fields.push('cam0 位置'+(h.position_valid===false?'（保持）':'')+' / mm：'+h.camera_centers_world_m[0].map((v,i)=>`${['X','Y','Z'][i]} ${(v*1000).toFixed(0)}`).join(' · '));
  if(Number.isFinite(h?.pair_delta_ms))fields.push(`两目设备时间差 ${h.pair_delta_ms.toFixed(2)} ms（未独立验收曝光同步）`);
  if(h?.imu_enabled){
    const imu=h.imu_status||{};
    fields.push(imu.connected?`IMU ${Number(imu.rate_hz||0).toFixed(0)} Hz · ${h.imu_assisted?'已辅助朝向':imu.direction_check?.reason||imu.reason||'等待视觉对齐'}`:'IMU 等待新鲜数据');
    if(Number.isFinite(h.visual_age_ms))fields.push(`最近视觉定位 ${(h.visual_age_ms/1000).toFixed(2)} 秒前${h.position_valid===false?' · 当前位置保持':''}`);
  }
  $('egoMetrics').textContent=fields.join('\n');
}
function fitScene(){
  const s=(config?.table_square_mm||34)/1000;
  const points=[[0,0,0],[8*s,-5*s,0],...(state?.skeleton?.positions_world_m||[]),...(state?.ego_head?.frusta_world_m||[]).flat()];
  const lo=[0,1,2].map(i=>Math.min(...points.map(p=>p[i]))),hi=[0,1,2].map(i=>Math.max(...points.map(p=>p[i])));
  viewAim=lo.map((v,i)=>(v+hi[i])/2);distance=Math.max(.65,2.9*Math.hypot(...sub(hi,lo))/2);
}
$('fitScene').onclick=fitScene;
canvas.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);});canvas.addEventListener('pointermove',e=>{if(!drag)return;yaw-=(e.clientX-drag[0])*.008;pitch=Math.max(.1,Math.min(1.5,pitch+(e.clientY-drag[1])*.006));drag=[e.clientX,e.clientY];});canvas.addEventListener('pointerup',()=>drag=null);canvas.addEventListener('wheel',e=>{e.preventDefault();distance=Math.max(.2,Math.min(3,distance*Math.exp(e.deltaY*.001)));},{passive:false});
$('applyJson').onclick=()=>{try{fill(JSON.parse($('config').value));$('saveStatus').textContent='已填入，点击保存并应用后生效';}catch(e){$('saveStatus').textContent=e.message;}};
$('settings').onsubmit=async e=>{e.preventDefault();try{const c=structuredClone(config);c.camera=$('source').value;c.exo_profile=$('profile').value;c.table_square_mm=Number($('square').value);c.table_confirmed=$('tableConfirmed').checked;c.ego_enabled=$('egoEnabled').checked;c.ego_imu_enabled=$('egoImuEnabled').checked;c.mount_confirmed=$('mountMode').value==='confirmed';c.mount_preview=$('mountMode').value==='rough_preview';c.mount_note=$('mountNote').value.trim();c.glove_time_offset_ms=Number($('offset').value);if((c.mount_confirmed||c.mount_preview)&&c.marker_frame==='block_local'){const ids=['px','py','pz','rx','ry','rz'];if(ids.some(id=>$(id).value.trim()===''))throw Error('请填写安装位置和倾角；估计参数请选择粗量预览并注明假设');const v=ids.map(id=>Number($(id).value)),R=rotation(...v.slice(3));c.T_wrist_from_block=R.map((row,i)=>[...row,v[i]/1000]);c.T_wrist_from_block.push([0,0,0,1]);}const response=await fetch('./api/world/config',{method:'POST',headers:{'Content-Type':'application/json','X-Capture-Token':token},body:JSON.stringify(c)});const result=await response.json();if(!response.ok)throw Error(result.error||result.message||'保存失败');state=result;receivedAt=performance.now();display.update(state,receivedAt);egoDisplay.update(state,receivedAt);fill(result.config);$('saveStatus').textContent='已保存；等待下一帧';}catch(error){$('saveStatus').textContent=error.message;}};
let streamAt=0, lastUi=0, eventSource=null;
function acceptState(next) {
  if (state?.server_mono_ns && next.server_mono_ns < state.server_mono_ns) return;
  state=next; receivedAt=performance.now();
  display.update(state,receivedAt); egoDisplay.update(state,receivedAt);
  if (receivedAt-lastUi<200 && ready) return;
  lastUi=receivedAt;
  for(const name of state.profiles)if(!Array.from($('profile').options).some(o=>o.value===name))$('profile').add(new Option(name,name));
  if(!ready||JSON.stringify(state.config)!==lastSaved){fill(state.config);ready=true;$('saveButton').disabled=false;}
  if(receivedAt-lastPreview>500){
    $('eyeA').src='./api/world/preview/a.jpg?t='+Date.now();$('eyeB').src='./api/world/preview/b.jpg?t='+Date.now();
    if(state.config.ego_enabled){$('egoEye0').src='./api/world/preview/ego0.jpg?t='+Date.now();$('egoEye1').src='./api/world/preview/ego1.jpg?t='+Date.now();}
    lastPreview=receivedAt;
  }
  if(state.ego_head?.available&&!fittedEgo){fitScene();fittedEgo=true;}
  status();
}
function connectStream(){
  if(document.hidden||eventSource||typeof EventSource==='undefined')return;
  eventSource=new EventSource('./api/world/stream');
  eventSource.onopen=async()=>{try{token=(await(await fetch('./api/state')).json()).token;}catch(error){$('status').textContent=error.message;}};
  eventSource.onmessage=event=>{try{acceptState(JSON.parse(event.data));streamAt=performance.now();}catch(error){$('status').textContent=error.message;}};
  eventSource.onerror=()=>{streamAt=0;};
}
document.addEventListener('visibilitychange',()=>{
  if(document.hidden){eventSource?.close();eventSource=null;streamAt=0;}else connectStream();
});
async function poll(){
  try{if(!document.hidden){
    if(!token){const info=await(await fetch('./api/state')).json();token=info.token;}
    connectStream();
    if(!streamAt||performance.now()-streamAt>250){
      const response=await fetch('./api/world/state',{signal:AbortSignal.timeout(2000)});
      const next=await response.json();if(!response.ok)throw Error(next.error||'读取失败');acceptState(next);
    }
  }}catch(error){if(!streamAt||performance.now()-streamAt>250){state=null;display.update(null,performance.now());egoDisplay.update(null,performance.now());$('status').textContent=error.message;$('mode').textContent='连接断开';}}
  finally{setTimeout(poll,streamAt?250:16);}
}
document.querySelectorAll('[data-action]').forEach(button=>button.onclick=async()=>{try{if(!token)throw Error('等待服务连接');const response=await fetch('./api/world/action',{method:'POST',headers:{'Content-Type':'application/json','X-Capture-Token':token},body:JSON.stringify({action:button.dataset.action})});const result=await response.json();if(!response.ok)throw Error(result.message||result.error||'操作失败');$('calibrationActionStatus').textContent='操作已生效';}catch(error){$('calibrationActionStatus').textContent=error.message;}});
draw();poll();
})();
