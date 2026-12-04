'use strict';

const HandModel = (() => {
  const wrist = [-26, 0, -14];
  const bases = [[7, -29, -25], [56, -27, -28], [63, -9, -29], [59, 11, -30], [49, 29, -28]];
  // Rest lengths in mm, adapted from WebXR generic-hand joint proportions to the measured glove workspace.
  // The thumb chain begins at its metacarpal; the other chains begin at the MCP.
  const boneLengths = [[32, 26, 18], [33, 18, 11], [35, 20, 11], [32, 19, 11], [26, 16, 10]];
  const legacyLengths = [75, 58, 62, 60, 51];
  // Estimated from a stable near-extension capture of the connected left glove.
  // The calibration control can replace the assumed sensor mount for each digit.
  const estimatedAxes = [[0.56,-0.18,0.81], [0.82,-0.43,0.38], [0.85,-0.26,0.46],
    [0.87,-0.10,0.49], [0.75,0.09,0.65]];

  const add = (a,b) => a.map((x,i) => x + b[i]);
  const sub = (a,b) => a.map((x,i) => x - b[i]);
  const mul = (a,k) => a.map(x => x * k);
  const dot = (a,b) => a.reduce((n,x,i) => n + x * b[i],0);
  const cross = ([x,y,z],[a,b,c]) => [y*c-z*b, z*a-x*c, x*b-y*a];
  const norm = a => Math.hypot(...a);
  const unit = (a, fallback = null) => norm(a) > 1e-6 ? mul(a,1/norm(a)) : fallback;
  const clamp = (x,lo,hi) => Math.min(hi,Math.max(lo,x));
  const wrap = x => Math.atan2(Math.sin(x), Math.cos(x));
  const total = a => a.reduce((n,x) => n + x,0);

  function rotate([w,...q], vector) {
    const t = mul(cross(q,vector),2);
    return add(add(vector,mul(t,w)),cross(q,t));
  }

  const radians = degrees => degrees * Math.PI / 180;
  const defaults = [
    // Rest yaw, inward/outward spread, base flexion, two hinge ranges.
    {yaw:-62, pitch:-7, spread:[-42,98], mcp:[-19,88], pip:[-5,72], dip:[-5,84], coupling:0.55},
    {yaw:-35, pitch:-7, spread:[-19,36], mcp:[-19,94], pip:[0,108], dip:[-7,81], coupling:0.66},
    {yaw:-8,  pitch:-4, spread:[-21,22], mcp:[-17,94], pip:[0,111], dip:[-7,83], coupling:0.66},
    {yaw:7,   pitch:-9, spread:[-20,24], mcp:[-16,96], pip:[0,111], dip:[-7,83], coupling:0.66},
    {yaw:13,  pitch:-20, spread:[-20,35], mcp:[-15,98], pip:[0,108], dip:[-7,81], coupling:0.66}
  ];

  function configFor(index, fit) {
    const def = defaults[index];
    const yaw = radians(def.yaw);
    const thumb = index === 0;
    const restYaw = Number.isFinite(fit?.restYaw)
      ? yaw + clamp(wrap(fit.restYaw-yaw), -radians(thumb ? 28 : 17), radians(thumb ? 28 : 17))
      : yaw;
    const restPitch = Number.isFinite(fit?.restPitch) ? clamp(fit.restPitch,radians(-29),radians(23)) : radians(def.pitch);
    return {
      thumb, restYaw, restPitch, coupling:def.coupling,
      bounds:[def.spread,def.mcp,def.pip,def.dip].map(pair => pair.map(radians))
    };
  }

  function constrain(angles, config, previous, dt) {
    const limitRate = [580,900,1050,1040].map(value => radians(value)*dt);
    const out = angles.map((angle,i) => {
      const [low,high] = config.bounds[i];
      if (!previous) return clamp(angle,low,high);
      return clamp(clamp(angle,previous[i]-limitRate[i],previous[i]+limitRate[i]),low,high);
    });
    // The collateral ligaments tighten as the four MCP joints curl.
    const pinch = config.thumb ? 1 : 1-0.58*clamp(out[1]/radians(90),0,1);
    out[0] = clamp(out[0],config.bounds[0][0]*pinch,config.bounds[0][1]*pinch);
    return out;
  }

  function poseAt(angles, lengths, config) {
    const [spread,baseFlex,middleFlex,tipFlex] = angles;
    const yaw = config.restYaw+spread;
    const pitch = config.restPitch+baseFlex;
    const forward = [Math.cos(yaw),Math.sin(yaw),0];
    // The thumb uses its own opposition plane; the other digits use the
    // flexion plane defined by their MCP spread and the palmar direction.
    const roll = config.thumb ? radians(25)+0.29*spread : 0;
    const palmar = [-forward[1]*Math.sin(roll),forward[0]*Math.sin(roll),-Math.cos(roll)];
    const along = angle => [
      forward[0]*Math.cos(angle)+palmar[0]*Math.sin(angle),
      forward[1]*Math.cos(angle)+palmar[1]*Math.sin(angle),
      palmar[2]*Math.sin(angle)
    ];
    const first = mul(along(pitch),lengths[0]);
    const second = add(first,mul(along(pitch+middleFlex),lengths[1]));
    const distal = along(pitch+middleFlex+tipFlex);
    const end = add(second,mul(distal,lengths[2]));
    return {first,second,end,distal};
  }

  function proximities(base, pose, neighbors, size) {
    const clearance = 13.2*size;
    return neighbors.flatMap(other => [0.55,0.87].map(t => {
      const a = add(base,mul(pose.first,t));
      const b = add(other.base,mul(sub(other.first,other.base),t));
      return Math.max(0,clearance-norm(sub(a,b)));
    }));
  }

  function linearSolve(matrix, vector) {
    // Solve the 4 by 4 damped normal system using partial pivoting.
    const rows = matrix.map((row,i) => [...row,vector[i]]);
    for (let i=0;i<4;i++) {
      let pivot = i;
      for (let j=i+1;j<4;j++) if (Math.abs(rows[j][i]) > Math.abs(rows[pivot][i])) pivot=j;
      [rows[i],rows[pivot]] = [rows[pivot],rows[i]];
      if (Math.abs(rows[i][i]) < 1e-9) return null;
      for (let j=i+1;j<4;j++) {
        const factor = rows[j][i]/rows[i][i];
        for (let k=i;k<5;k++) rows[j][k] -= factor*rows[i][k];
      }
    }
    const answer = [0,0,0,0];
    for (let i=3;i>=0;i--) {
      let value = rows[i][4];
      for (let j=i+1;j<4;j++) value-=rows[i][j]*answer[j];
      answer[i]=value/rows[i][i];
    }
    return answer;
  }

  function solveFinger(base,target,lengths,config,measured,previous,dt,neighbors,size,initial=null,visual=[]) {
    const reach = norm(target);
    const yaw = wrap(Math.atan2(target[1],target[0])-config.restYaw);
    const pitch = Math.atan2(-target[2],Math.hypot(target[0],target[1]))-config.restPitch;
    const curl = 1.7*Math.acos(clamp(reach/total(lengths),0,1));
    const dip = curl*config.coupling;
    const bendGuess = [yaw,pitch-0.60*curl,curl,dip];
    const previousAngles = previous?.angles || null;
    const bound = angles => constrain(angles,config,previousAngles,dt);

    function residual(pose, angles) {
      const error = sub(pose.end,target);
      const distance = norm(error);
      const scale = distance <= 22 ? 1 : Math.sqrt((44*distance-484)/(distance*distance));
      const sensorWeight = config.thumb ? 5 : 8;
      const [,flex,pip,dipAngle] = angles;
      const result = [...mul(error,scale),
        ...(measured ? mul(sub(pose.distal,measured),sensorWeight) : []),
        5.2*(dipAngle-pip*config.coupling),
        1.25*(pip-0.3*Math.max(0,flex)), 1.4*angles[0]
      ];
      if (previousAngles) result.push(...angles.map((angle,i) => (angle-previousAngles[i])*(i === 0 ? 5 : 3.1)));
      for (const observation of visual) {
        const delta=sub(pose[observation.link],observation.point);
        const distance=norm(delta);
        const robust=distance<=10 ? 1 : Math.sqrt((20*distance-100)/(distance*distance));
        result.push(...mul(delta,robust*observation.weight));
      }
      if (neighbors.length) result.push(...proximities(base,pose,neighbors,size).map(value => value*2.8));
      return result;
    }

    let best = null;
    function evaluate(angles) {
      const pose = poseAt(angles,lengths,config);
      const values = residual(pose,angles);
      return {angles,pose,values,cost:dot(values,values)};
    }
    function consider(seed) {
      const trial = evaluate(bound(seed));
      if (!best || trial.cost < best.cost) best=trial;
    }
    if (previousAngles) consider(previousAngles);
    if (initial) consider(initial);
    consider(bendGuess);
    if (!initial) {
      consider([yaw,pitch,0,0]);
      consider([yaw,pitch-0.95*curl,curl,dip]);
    }

    let lambda = 1.7;
    const epsilon = 0.002;
    for (let step=0;step<10;step++) {
      const columns = best.angles.map((angle,i) => {
        const shifted = [...best.angles];
        shifted[i]=angle+epsilon;
        return mul(sub(evaluate(shifted).values,best.values),1/epsilon);
      });
      const normal = columns.map((a,i) => columns.map((b,j)=>dot(a,b)+(i===j ? lambda : 0)));
      const projected = columns.map(column => -dot(column,best.values));
      const correction = linearSolve(normal,projected);
      if (!correction || norm(correction)<0.0005) break;
      const proposal = evaluate(bound(add(best.angles,correction.map(value=>clamp(value,-0.45,0.45)))));
      if (proposal.cost+1e-6<best.cost) {
        best=proposal;
        lambda=Math.max(0.25,lambda*0.6);
      } else {
        lambda*=4;
      }
    }
    return {
      angles:best.angles, pip:best.angles[2], dip:best.angles[3], pose:best.pose,
      residual:norm(sub(best.pose.end,target))
    };
  }

  function coordinates(side, size) {
    const handedness = side === 'right' ? -1 : 1;
    const transform = ([x,y,z]) => [x*size,y*handedness*size,z*size];
    return {handedness,transform,root:transform(wrist),knuckles:bases.map(transform)};
  }

  function calibratedLength(index, fit) {
    return fit ? (fit.referenceLength ?? legacyLengths[index])*fit.scale : total(boneLengths[index]);
  }

  function rotatePitch([x,y,z],angle) {
    const c=Math.cos(angle), s=Math.sin(angle);
    return [x*c+z*s,y,z*c-x*s];
  }

  function inferPalmPitch(input, root, local, previous, dt) {
    const votes = [];
    input.slice(1).forEach(({base,tip,measured,lengths,config}) => {
      if (!tip || !measured) return;
      const ray=local(sub(tip.position,root));
      const rest=add(local(sub(base,root)),poseAt([0,0,0,0],lengths,config).end);
      const reachRatio=norm(ray)/norm(rest);
      const directionAgreement=dot(unit(ray,[1,0,0]),measured);
      // Only extended, forward-pointing fingers vote. Flexed or occluded
      // digits cannot pull the palm toward their individual bends.
      if (reachRatio < 0.86 || reachRatio > 1.18 || directionAgreement < 0.86) return;
      const angle = wrap(Math.atan2(-ray[2],ray[0])-Math.atan2(-rest[2],rest[0]));
      if (angle >= radians(-31) && angle <= radians(58)) votes.push(angle);
    });
    const old=previous?.palmPitch ?? 0;
    if (votes.length < 3) return old;
    votes.sort((a,b)=>a-b);
    const middle=votes[Math.floor(votes.length/2)];
    const close=votes.filter(value=>Math.abs(value-middle)<radians(11));
    if (close.length<3) return old;
    const target=total(close)/close.length;
    if (!previous) return target;
    const blend=1-Math.exp(-dt/0.15);
    return old+clamp((target-old)*blend,-radians(300)*dt,radians(300)*dt);
  }

  function build(fingertips,side,size=1,calibration=null,previous=null,sampleInterval=0.04,camera=null,shape=null) {
    const template=coordinates(side,size);
    const {handedness}=template;
    const root=shape?.root || template.root;
    const neutralBases=shape?.knuckles || template.knuckles;
    const dt=clamp(sampleInterval,0.015,0.18);
    const local = ([x,y,z]) => [x,y*handedness,z];
    const input = neutralBases.map((base,index) => {
      const fit=calibration?.[index];
      const tip=fingertips[index];
      const config=configFor(index,fit);
      const axis=fit?.axis || (side==='left' ? unit(estimatedAxes[index]) : null);
      const measured=axis && tip?.quaternion ? unit(local(rotate(tip.quaternion,axis))) : null;
      const restLength=total(boneLengths[index]);
      const lengths=shape?.lengths[index] || mul(boneLengths[index],size*calibratedLength(index,fit)/restLength);
      // The coil centre can lie short of the avatar pad even when the finger
      // is straight. Its open-hand reference is measured once; the axial
      // offset follows the sensor rotation when the finger bends.
      let pad=tip;
      if (measured && fit?.openPosition) {
        const openReach=norm(sub(mul(fit.openPosition,size),base));
        const offset=total(lengths)-openReach;
        pad={...tip,position:add(tip.position,mul(local(measured),offset))};
      }
      return {base,tip:pad,config,measured,lengths};
    });
    const palmPitch=inferPalmPitch(input,root,local,previous,dt);
    const mapPalm=point => add(root,rotatePitch(sub(point,root),palmPitch));
    const unmapPalm=point => add(root,rotatePitch(sub(point,root),-palmPitch));
    const knuckles=neutralBases.map(mapPalm);
    const fingers = [];
    const contexts = input.map(({base,tip,config,measured,lengths},index) => {
      const target=tip ? local(sub(unmapPalm(tip.position),base)) : null;
      const rejected = !!target && norm(target) > total(lengths)+31*size;
      const visual=[];
      if (tip && !rejected && camera) {
        for (const [offset,link] of [[2,'first'],[3,'second']]) {
          const j=camera.joints[index*4+offset];
          if (!j || j.confidence<0.17 || j.views<2) continue;
          const point=local(sub(unmapPalm(j.position),base));
          const expected=link==='first' ? lengths[0] : lengths[0]+lengths[1];
          if (norm(point)>expected+22*size || (link==='first' && norm(point)<expected-21*size)) continue;
          visual.push({link,point,weight:Math.min(0.83,0.9*j.confidence*camera.weight),observation:j});
        }
      }
      return {
        base:local(base), originalBase:base, tracked:!!tip && !rejected,rejected,
        measured:!rejected && measured ? rotatePitch(measured,-palmPitch) : null,config,lengths,visual,
        target:target && !rejected ? target : poseAt([0,0,0.08,0.05],lengths,config).end,
        prior:previous?.fingers[index]
      };
    });

    function solve(context, neighbors, initial) {
      const {base,target,lengths,config,measured,prior,tracked,rejected,originalBase,visual} = context;
      const result = !tracked && prior
        ? {...prior,pose:poseAt(prior.angles,lengths,config)}
        : solveFinger(base,target,lengths,config,measured,prior,dt,neighbors,size,initial,visual);
      const {first,second,end} = result.pose;
      return {...result,tracked,rejected,vision:visual.map(item=>item.observation),residual:tracked ? result.residual : null,
        joints:[originalBase,add(originalBase,local(first)),add(originalBase,local(second)),add(originalBase,local(end))].map(mapPalm)};
    }

    contexts.forEach(context => fingers.push(solve(context,[],null)));
    for (let i=1;i<5;i++) {
      const active=fingers[i];
      if (!active.tracked) continue;
      const context=contexts[i];
      const neighbors=[i-1,i+1].filter(j => j>=1 && j<=4 && fingers[j].tracked).map(j => ({
        base:contexts[j].base, first:add(contexts[j].base,fingers[j].pose.first)
      }));
      if (proximities(context.base,active.pose,neighbors,size).some(value => value>0.35*size)) {
        fingers[i]=solve(context,neighbors,active.angles);
      }
    }
    return {root,knuckles,fingers,palmPitch,mapPalm,shape};
  }

  // Distances here are sensor-centre distances, in millimetres. A slight
  // preference for the previous partner avoids alternation in multi-finger grips.
  function nearestPartner(tips,tracked,previous,contacts={}) {
    if (!tips[0] || !tracked(0)) return null;
    const candidates=[];
    for (let i=1;i<tips.length;i++) {
      if (!tips[i] || !tracked(i)) continue;
      const distance=norm(sub(tips[i].position,tips[0].position));
      const contact=Number.isFinite(contacts[i]) ? clamp(contacts[i],5,40) : 19;
      candidates.push({index:i,distance,clearance:distance-contact});
    }
    candidates.sort((a,b)=>a.clearance-b.clearance);
    const closest=candidates[0];
    if (!closest) return null;
    const held=candidates.find(item=>item.index===previous);
    return held && held.clearance<13 && held.clearance<closest.clearance+3 ? held : closest;
  }

  // Reach a display target with a fixed knuckle and the original phalanx lengths.
  function fitEndpoint(original,target) {
    const joints=original.slice();
    const lengths=original.slice(1).map((p,i)=>norm(sub(p,original[i])));
    const ray=sub(target,original[0]);
    if (norm(ray)>=total(lengths)) {
      const direction=unit(ray,[1,0,0]);
      for (let j=0;j<3;j++) joints[j+1]=add(joints[j],mul(direction,lengths[j]));
      return joints;
    }
    for (let step=0;step<10;step++) {
      joints[3]=target;
      for (let j=2;j>=0;j--) {
        const ray=unit(sub(joints[j],joints[j+1]),unit(sub(original[j],original[j+1]),[-1,0,0]));
        joints[j]=add(joints[j+1],mul(ray,lengths[j]));
      }
      joints[0]=original[0];
      for (let j=0;j<3;j++) {
        const ray=unit(sub(joints[j+1],joints[j]),unit(sub(original[j+1],original[j]),[1,0,0]));
        joints[j+1]=add(joints[j],mul(ray,lengths[j]));
      }
      if (norm(sub(joints[3],target))<.08) break;
    }
    return joints;
  }

  function pinchSurface(hand,tips,previousPartner=null,size=1,contactDistance=null) {
    const pair=nearestPartner(tips,i=>hand.fingers[i].tracked,previousPartner,hand.contacts);
    if (!pair || pair.clearance>=13) return hand;
    const indices=[0,pair.index], fingers=hand.fingers.slice();
    const original=indices.map(i=>hand.fingers[i].joints);
    const t=clamp((13-pair.clearance)/13,0,1);
    const blend=t*t*(3-2*t);
    // At close range the two distal centres sit inside the model's rounded pads.
    // Skeleton-only fallback when the GLB pad geometry is unavailable.
    const padDiameter=contactDistance ? contactDistance(pair.index) : (pair.index===4 ? 7.7 : 9.0)*size;
    const startGap=norm(sub(original[0][3],original[1][3]));
    const goal=startGap+(padDiameter-startGap)*blend;
    let fitted=original;
    for (let pass=0;pass<4;pass++) {
      const span=sub(fitted[1][3],fitted[0][3]), gap=norm(span);
      if (Math.abs(gap-goal)<.2*size || gap<.001) break;
      const delta=mul(span,.5*(gap-goal)/gap);
      fitted=fitted.map((chain,i)=>{
        const offset=sub(add(chain[3],mul(delta,i===0 ? 1 : -1)),original[i][3]);
        const target=add(original[i][3],mul(offset,Math.min(1,20*size/Math.max(.001,norm(offset)))));
        return fitEndpoint(original[i],target);
      });
    }
    indices.forEach((i,k)=>{fingers[i]={...fingers[i],joints:fitted[k]};});
    return {...hand,fingers,pinch:pair};
  }

  function validFit(fit) {
    const vector=v=>Array.isArray(v) && v.length===3 && v.every(Number.isFinite);
    return Array.isArray(fit) && fit.length===5 && fit.some(Boolean) && fit.every(item=>
      item===null || Number.isFinite(item?.scale) && item.scale>=.66 && item.scale<=1.4 &&
      (item.referenceLength===undefined || Number.isFinite(item.referenceLength) && item.referenceLength>0) &&
      vector(item.axis) && norm(item.axis)>1e-6 && (item.openPosition===undefined || vector(item.openPosition)));
  }

  const storageKey=port=>port ? 'matrix-hand-fit-v1:'+port : 'matrix-hand-fit-v1';
  function loadCalibration(port) {
    const result={};
    try {
      const saved=JSON.parse(localStorage.getItem(storageKey(port)) || '{}');
      for (const side of ['left','right']) if (validFit(saved?.[side])) result[side]=saved[side];
    } catch {
      // Local storage is optional on the device browser.
    }
    return result;
  }

  function calibrationStore() {
    const browserFits=new Map();
    let deviceFits=new Map();
    function browser(port) {
      if (!browserFits.has(port)) browserFits.set(port,loadCalibration(port));
      return browserFits.get(port);
    }
    function fit(port,side) {
      return (port && (browser(port)[side] || deviceFits.get(port)?.[side])) || browser(null)[side] || null;
    }
    return {fit,reload:()=>browserFits.clear(),
      loadHost:async()=>{deviceFits=await loadDeviceFits();}};
  }

  async function loadDeviceFits() {
    try {
      const res=await fetch('/api/open-hand-fits',{cache:'no-store'});
      if (res.ok) {
        const profiles=await res.json();
        return new Map(Object.entries(profiles).map(([port,sides])=>[port,
          Object.fromEntries(['left','right'].filter(side=>validFit(sides?.[side])).map(side=>[side,sides[side]]))]));
      }
    } catch {
      // Existing hosts can still use browser calibration.
    }
    return new Map();
  }

  function fromQnSkeleton(sample) {
    const {side,names,nodes} = sample;
    if (!['left','right'].includes(side) || names?.length !== 25 || nodes?.length !== 25) return null;
    const {transform,knuckles,handedness} = coordinates(side,1);
    const root = transform(wrist);
    const byName = new Map(names.map((name,index)=>{
      const [x,y,z] = nodes[index];
      return [name,[z*1000,-handedness*y*1000,handedness*x*1000]];
    }));
    const wristPoint = byName.get('wrist');
    if (!wristPoint) return null;
    const normalizePoint = point => add(root,sub(point,wristPoint));
    const fingers = [];
    const chains = [];
    for (const name of ['thumb','index','middle','ring','little']) {
      const thumb = name === 'thumb';
      const parts = thumb ? ['metacarpal','proximal','distal','tip'] : ['proximal','intermediate','distal','tip'];
      const points = parts.map(part=>byName.get(name+'_'+part));
      const metacarpal = byName.get(name+'_metacarpal');
      if (points.some(point=>!point) || !metacarpal) return null;
      const joints = points.map(normalizePoint);
      fingers.push({joints,tracked:true});
      chains.push(thumb ? [root,...joints] : [root,normalizePoint(metacarpal),...joints]);
    }

    function palmBasis(bases) {
      const center = mul(bases.reduce(add,[0,0,0]),1/bases.length);
      const reach = sub(center,root);
      const forward = unit(reach,[1,0,0]);
      const span = mul(sub(bases[3],bases[0]),handedness);
      const across = sub(span,mul(forward,dot(span,forward)));
      const lateral = unit(across,[0,1,0]);
      return {forward,lateral,normal:cross(forward,lateral),length:norm(reach),width:norm(across)};
    }
    const template = palmBasis(knuckles.slice(1));
    const fitted = palmBasis(fingers.slice(1).map(finger=>finger.joints[0]));
    // Keep the cuff at the wrist and gradually match the span of the native knuckles.
    const lengthScale = clamp(fitted.length/template.length,0.8,1.25);
    const widthScale = clamp(fitted.width/template.width,0.8,1.55);
    function mapPalm(point) {
      const offset = sub(point,root);
      const along = dot(offset,template.forward);
      const spread = 1+(widthScale-1)*(0.35+0.65*clamp(along/template.length,0,1));
      const fittedOffset = add(mul(fitted.forward,along*lengthScale),
        mul(fitted.lateral,dot(offset,template.lateral)*spread));
      return add(root,add(fittedOffset,mul(fitted.normal,dot(offset,template.normal))));
    }
    return {root,knuckles:fingers.map(finger=>finger.joints[0]),fingers,chains,mapPalm,contacts:sample.pinch_mm};
  }

  function calibrate(samples, side, size, shape=null) {
    if (samples.length < 6) return null;
    const template=coordinates(side,size);
    const knuckles=shape?.knuckles || template.knuckles;
    const {handedness}=template;
    const fitted = knuckles.map((base,index) => {
      const tips = samples.map(row => row[index]).filter(tip=>tip?.quaternion);
      if (tips.length < 6) return null;
      const center = mul(tips.map(tip => tip.position).reduce(add,[0,0,0]),1/tips.length);
      if (tips.some(tip => norm(sub(tip.position,center)) > 9)) return null;
      const scale = norm(sub(center,base))/(total(boneLengths[index])*size);
      if (scale < 0.66 || scale > 1.4) return null;
      const axes = tips.map(tip => {
        const [w,...q] = tip.quaternion;
        return rotate([w,...mul(q,-1)],unit(sub(tip.position,base)));
      });
      const mean = mul(axes.reduce(add,[0,0,0]),1/axes.length);
      if (norm(mean) < 0.95) return null;
      const direction = sub(center,base);
      const restYaw = Math.atan2(direction[1]*handedness,direction[0]);
      const restPitch = Math.atan2(-direction[2],Math.hypot(direction[0],direction[1]));
      return {axis:unit(mean),scale,referenceLength:total(boneLengths[index]),restYaw,restPitch,openPosition:mul(center,1/size)};
    });
    return fitted.some(Boolean) ? fitted : null;
  }

  return {build,calibrate,coordinates,fromQnSkeleton,calibratedLength,pinchSurface,nearestPartner,calibrationStore};
})();
