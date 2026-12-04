'use strict';

// Adapt the device branch's glove renderers to the station's existing serial owners.
const deviceGloves = (() => {
  const root = document.getElementById('deviceGloves');
  const mode = document.getElementById('devicePoseMode');
  const surface = document.getElementById('deviceSurface');
  const limit = document.getElementById('deviceLimit');
  const presets = {palm:[0,0], back:[Math.PI,0], side:[1.12,.14]};
  const buttons = [...root.querySelectorAll('[data-preset]')];
  const hands = {};

  function viewport(canvas) {
    const {width,height} = canvas.getBoundingClientRect();
    const ratio = Math.min(window.devicePixelRatio || 1,2);
    const w = Math.round(width*ratio), h = Math.round(height*ratio);
    if (canvas.width !== w || canvas.height !== h) { canvas.width=w; canvas.height=h; }
    const ctx=canvas.getContext('2d');
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.clearRect(0,0,width,height);
    return {ctx,width,height};
  }
  function value(el, text) {
    const next=String(text);
    if (el.textContent !== next) el.textContent=next;
  }
  function draw(hand) {
    const {ui,side}=hand;
    const {ctx,width,height}=viewport(ui.pose);
    if (!width || !height) return;
    if (hand.skin === undefined) {
      hand.skin=null;
      try {
        hand.skin=GloveSkin.create(ui.mesh,()=>draw(hand));
      } catch (error) { console.warn('手套蒙皮初始化失败',error); }
    }
    const cap=Number(limit.value);
    value(ui.limit,cap+' ADC');
    PalmPressure.draw(viewport(ui.heat),side,hand.pressure,cap);
    const raw=hand.raw;
    const pose=raw && GloveSkin.displayPose(raw,side,1,null,hand.tips,hand.partner);
    hand.partner=pose?.pinch?.index;
    const centre=pose ? GloveSkin.framingCenter(pose,side) : [0,0,0];
    const wrist=(pose && ui.drive.checked && hand.wrist.referenceGravity)
      ? GloveSkin.wristRotation(pose,side,hand.wrist) : point=>point;
    const [yaw,pitch]=hand.view;
    const cs=Math.cos(yaw), sn=Math.sin(yaw), cp=Math.cos(pitch), sp=Math.sin(pitch);
    const scale=Math.min(width/188,height/208);
    function project(point) {
      const [x,y,z]=wrist(point.map((v,i)=>v-centre[i]));
      const across=y*cs-z*sn, depth=y*sn+z*cs;
      return [width/2+across*scale,height/2-(x*cp+depth*sp)*scale,depth*cp-x*sp];
    }
    const heat=surface.checked && hand.pressure ? {data:hand.pressure,threshold:4,limit:cap} : null;
    const wantsMesh=mode.value !== 'bones' && !!pose;
    const meshReady=wantsMesh && !!hand.skin?.draw(pose,side,1,project,width,height,heat,mode.value);
    ui.mesh.hidden=!meshReady;
    value(ui.solver, pose ? hand.source+(wantsMesh && !meshReady ? ' · 蒙皮暂不可用' : '') : '等待骨架');
    if (!pose || (mode.value==='skin' && meshReady)) return;
    ctx.lineCap='round'; ctx.lineJoin='round';
    pose.fingers.forEach((finger,i)=>{
      const base=raw.chains && !pose.rig ? raw.chains[i].slice(0,-4) : [pose.root];
      const points=[...base,...finger.joints].map(project);
      ctx.strokeStyle=ctx.fillStyle=MatrixFrame.colors[i];
      ctx.globalAlpha=finger.tracked ? 1 : .3;
      ctx.setLineDash(finger.tracked ? [] : [4,4]);
      ctx.lineWidth=meshReady ? 2.2 : 2.8;
      ctx.beginPath(); points.forEach(([x,y],n)=>n ? ctx.lineTo(x,y) : ctx.moveTo(x,y)); ctx.stroke();
      points.forEach(([x,y],n)=>{
        ctx.beginPath(); ctx.arc(x,y,n===points.length-1 ? 3.8 : 2.2,0,Math.PI*2); ctx.fill();
      });
    });
    ctx.globalAlpha=1; ctx.setLineDash([]);
  }
  function presetState() {
    for (const b of buttons) {
      const p=presets[b.dataset.preset];
      b.setAttribute('aria-pressed',String(Object.values(hands).every(h=>h.view[0]===p[0] && h.view[1]===p[1])));
    }
  }
  function update(side,glove,joints) {
    const hand=hands[side], ui=hand.ui;
    const fresh=glove && !glove.stale;
    const session=fresh ? side+'|'+glove.port+'|'+glove.session : null;
    if (session!==hand.session) {
      hand.session=session; hand.wrist=new WristImu.Filter(); hand.previousFit=null;
      hand.partner=null; hand.lastTick=null;
    }
    const wire=fresh && MatrixFrame.decode(glove.device_frame);
    const frame=wire && wire.side===side ? wire : null;
    const grid=fresh && glove.pressure;
    hand.pressure=frame?.pressure || (Array.isArray(grid) && grid.length===23 &&
      grid.every(row=>Array.isArray(row) && row.length===20) ? Uint8Array.from(grid.flat()) : null);
    const tips=frame?.fingertips || [];
    const native=fresh && joints?.points && HandModel.fromQnSkeleton({side,nodes:joints.points,names:joints.names});
    const tick=frame?.imu.timestamp;
    hand.raw=native || null;
    // Joint and serial snapshots have independent clocks. Only use pinch cues from
    // the same frame as the solver that produced the pose.
    hand.tips=[];
    if (native) {
      hand.source='SDK · 25 点'; hand.previousFit=null;
    } else if (frame && !glove.calibrated && tips.some(Boolean)) {
      const dt=hand.lastTick==null ? .04 : ((tick-hand.lastTick)>>>0)/1000;
      hand.raw=HandModel.build(tips,side,1,null,hand.previousFit,dt,null,GloveSkin.referenceShape(side,1,null));
      hand.previousFit=hand.raw; hand.tips=tips; hand.source='指尖局部拟合';
    } else { hand.previousFit=null; }
    if (frame) hand.lastTick=tick;
    const imuReady=frame && hand.wrist.update(frame.imu);
    const axes=hand.wrist.referenceGravity && frame ? WristImu.angles(hand.wrist.modelOrientation()) : null;
    hand.imuText=axes ? (imuReady ? '相对姿态' : '姿态保持')+' · '+axes.map((v,i)=>'XYZ'[i]+' '+Math.round(v)+'°').join('  ') : '等待 IMU 数据';
    value(ui.imu,ui.drive.checked ? hand.imuText : 'IMU 驱动已关闭');
    const online=!!(hand.pressure || hand.raw);
    value(ui.link,online ? [glove.port,'接收中'].filter(Boolean).join(' · ') : '等待手套');
    ui.link.dataset.ready=String(online);
    value(ui.rate,online && Number.isFinite(glove.rate_hz) ? glove.rate_hz.toFixed(1) : '—');
    value(ui.tips,frame ? tips.filter(Boolean).length : '—');
    const measured=hand.pressure && hand.points.map(p=>hand.pressure[p.channel]);
    value(ui.active,measured ? measured.filter(v=>v>4).length : '—');
    value(ui.peak,measured ? Math.max(...measured) : '—');
    draw(hand);
  }
  for (const card of root.querySelectorAll('[data-side]')) {
    const side=card.dataset.side;
    const ui=Object.fromEntries([...card.querySelectorAll('[data-ui]')].map(el=>[el.dataset.ui,el]));
    const hand=hands[side]={ui,side,points:MatrixFrame.layout(side),view:presets.back,
      wrist:new WristImu.Filter(),pressure:null,raw:null,tips:[],imuText:'等待 IMU 数据'};
    ui.drive.onchange=()=>{value(ui.imu,ui.drive.checked ? hand.imuText : 'IMU 驱动已关闭');draw(hand);};
    let drag=null;
    ui.pose.onpointerdown=e=>{
      drag={x:e.clientX,y:e.clientY,view:hand.view}; ui.pose.setPointerCapture(e.pointerId);
    };
    ui.pose.onpointermove=e=>{
      if (!drag) return;
      hand.view=[drag.view[0]+(e.clientX-drag.x)*.012,drag.view[1]+(e.clientY-drag.y)*.012];
      presetState(); draw(hand);
    };
    ui.pose.onlostpointercapture=()=>{drag=null;};
    ui.pose.ondblclick=()=>{hand.view=presets.back;presetState();draw(hand);};
  }
  function redraw() { Object.values(hands).forEach(draw); }
  for (const b of buttons) b.onclick=()=>{
    Object.values(hands).forEach(h=>{h.view=presets[b.dataset.preset];});presetState();redraw();
  };
  mode.onchange=()=>{surface.disabled=mode.value==='bones';redraw();};
  surface.onchange=redraw;
  limit.oninput=()=>{value(document.getElementById('deviceLimitValue'),limit.value+' ADC');redraw();};
  return {update};
})();
