'use strict';

// CC0 MakeHuman hand, prepared by Innerscene. The GLB stays in bind space;
// each frame sends the wrist and 15 phalanx transforms to the GPU.
const GloveSkin = (() => {
  const add = (a,b) => a.map((v,i)=>v+b[i]);
  const sub = (a,b) => a.map((v,i)=>v-b[i]);
  const mul = (a,s) => a.map(v=>v*s);
  const dot = (a,b) => a.reduce((n,v,i)=>n+v*b[i],0);
  const cross = ([a,b,c],[x,y,z]) => [b*z-c*y,c*x-a*z,a*y-b*x];
  const length = a => Math.hypot(...a);
  const unit = (a,fallback) => length(a)>1e-6 ? mul(a,1/length(a)) : fallback;
  const clamp = (v,min,max) => Math.max(min,Math.min(max,v));
  const projectOff = (v,axis) => sub(v,mul(axis,dot(v,axis)));
  const digits = ['thumb','index','middle','ring','pinky'];

  // Distance from a point to a 3D segment, used once at load time for crease AO.
  function segDist(p,a,b) {
    const ab = sub(b,a), len2 = dot(ab,ab);
    const t = len2>1e-6 ? clamp(dot(sub(p,a),ab)/len2,0,1) : 0;
    return length(sub(p,add(a,mul(ab,t))));
  }

  // For the right-hand GLB, -Z points toward the fingers, +X toward
  // the thumb and +Y toward the back of the hand. Solver units are mm.
  const canonical = ([x,y,z]) => [-z,x,y];
  function palmFrame(root,bases,mirror) {
    const ray = sub(bases[2],root);
    const f = unit(ray,[1,0,0]);
    const span = projectOff(sub(bases[1],bases[4]),f);
    const s = unit(span,[0,mirror,0]);
    return {p:root,f,s,n:mul(cross(f,s),mirror),reach:length(ray),width:length(span)};
  }

  // Frame the hand volume from the wrist and the four MCPs. The focus stays
  // off the joints and does not chase a moving fingertip during a pinch.
  function framingCenter(hand,side) {
    const palm=palmFrame(hand.root,hand.knuckles,side==='right' ? 1 : -1);
    const middle=mul(hand.knuckles.slice(1).reduce(add),.25);
    return sub(middle,mul(palm.n,.16*palm.reach));
  }

  // Calibrated IMU axes are anatomical. Native and fitted skeleton points
  // can arrive in a different basis, even when the fingers are extended.
  function wristRotation(hand,side,filter) {
    const orientation=filter.modelOrientation();
    const sign=side==='right' ? 1 : -1;
    const palm=filter.mount && palmFrame(hand.root,hand.knuckles,sign);
    if (!palm || palm.reach<1e-6 || palm.width<1e-6) {
      return offset=>WristImu.rotate(orientation,offset);
    }
    return offset=>WristImu.rotate(orientation,[
      dot(offset,palm.f),sign*dot(offset,palm.s),dot(offset,palm.n)
    ]);
  }

  function fingerFrames(joints,palm,mirror) {
    const frames = [];
    for (let i=0;i<3;i++) {
      const ray = sub(joints[i+1],joints[i]);
      const f = unit(ray,frames[i-1]?.f || palm.f);
      // Carry the lateral axis through the bend, even when a phalanx is vertical.
      const prev = frames[i-1] || palm;
      let across = prev.s;
      if (dot(prev.f,f)>-.9999) {
        const turn = cross(prev.f,f);
        const swing = cross(turn,prev.s);
        across = add(add(prev.s,swing),mul(cross(turn,swing),1/(1+dot(prev.f,f))));
      }
      const s = unit(projectOff(across,f),unit(mul(cross(palm.n,f),mirror),palm.s));
      frames.push({p:joints[i],f,s,n:mul(cross(f,s),mirror),reach:length(ray)});
    }
    return frames;
  }

  // Recover the joint origin and bone Y axis in mesh space from inverse bind.
  function bindJoint(inv) {
    const a = [inv[0],inv[4],inv[8]], b = [inv[1],inv[5],inv[9]], c = [inv[2],inv[6],inv[10]];
    const axes = [cross(b,c),cross(c,a),cross(a,b)].map(v=>mul(v,1/dot(a,cross(b,c))));
    const origin = axes.reduce((v,axis,i)=>add(v,mul(axis,-inv[12+i])),[0,0,0]);
    return {p:mul(canonical(origin),1000),axis:unit(canonical(axes[1]),[1,0,0])};
  }

  function readMesh(buffer) {
    const header = new DataView(buffer);
    const jsonBytes = header.getUint32(12,true);
    const gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,20,jsonBytes)));
    const binary = 28+jsonBytes;
    // These tightly packed accessors belong to the pinned GLB shipped with the UI.
    function accessor(index,Type,components) {
      const a = gltf.accessors[index], view = gltf.bufferViews[a.bufferView];
      return new Type(buffer,binary+(view.byteOffset||0)+(a.byteOffset||0),a.count*components);
    }
    const primitive = gltf.meshes[0].primitives[0], attr = primitive.attributes;
    const xyz = accessor(attr.POSITION,Float32Array,3), normals = accessor(attr.NORMAL,Float32Array,3);
    const joints = accessor(attr.JOINTS_0,Uint8Array,4), weights = accessor(attr.WEIGHTS_0,Float32Array,4);
    const skin = gltf.skins[0], inv = accessor(skin.inverseBindMatrices,Float32Array,16);
    const names = skin.joints.map(i=>gltf.nodes[i].name);
    const wrist = names.indexOf('hand_r');
    const ids = digits.map(name=>[1,2,3].map(n=>names.indexOf(name+'_0'+n+'_r')));
    const bind = names.map((_,i)=>bindJoint(inv.subarray(i*16,i*16+16)));
    const positions = new Float32Array(xyz.length), directions = new Float32Array(xyz.length);
    const count = xyz.length/3, dominant = new Uint8Array(count), extent = new Float32Array(names.length);
    for (let i=0;i<count;i++) {
      const p = mul(canonical(xyz.subarray(i*3,i*3+3)),1000);
      positions.set(p,i*3);
      directions.set(canonical(normals.subarray(i*3,i*3+3)),i*3);
      let best=i*4;
      for (let j=1;j<4;j++) if (weights[i*4+j]>weights[best]) best=i*4+j;
      const id = joints[best];
      dominant[i]=id;
      extent[id]=Math.max(extent[id],dot(sub(p,bind[id].p),bind[id].axis));
    }
    const chains = ids.map(bones=>{
      const tip = bones[2];
      // The tracked endpoint corresponds to the pad interior; retain a soft cap.
      return [...bones.map(id=>bind[id].p),add(bind[tip].p,mul(bind[tip].axis,extent[tip]*.78))];
    });
    const bases=chains.map(chain=>chain[0]);
    const palm = palmFrame(bind[wrist].p,bases,1);
    const rest = ids.map((_,i)=>fingerFrames(chains[i],palm,1));
    const boneMap = new Map(ids.flatMap((bones,d)=>bones.map((id,j)=>[id,[d,j]])));
    const pressure = new Float32Array(count*3);
    // Per-vertex sculptural cues: [ambientOcclusion, palmSideMask, cuffMask].
    const detail = new Float32Array(count*3);
    // The source rig's wrist pivot sits beyond the GLB's flat wrist cap.
    // Find the cap in bind space; anchor its interior to the displayed joint.
    let capSum=[0,0,0], capCount=0;
    for (let i=0;i<count;i++) {
      const p=Array.from(positions.subarray(i*3,i*3+3)), n=directions.subarray(i*3,i*3+3);
      const digit = boneMap.get(dominant[i]);
      let wristW = 0;
      for (let k=0;k<4;k++) if (joints[i*4+k]===wrist) wristW+=weights[i*4+k];
      const palmOffset=sub(p,palm.p);
      const palmT=dot(palmOffset,palm.f)/palm.reach;
      const palmPalmar = clamp(-dot(n,palm.n),0,1);
      const palmCol=7.5+7.5*clamp(2*dot(palmOffset,palm.s)/palm.width,-1,1);
      const palmRow=14*clamp(palmT,0,1);
      const palmBlend=clamp((wristW-.20)/.46,0,1);
      const palmCov=clamp((palmT-.16)*7,0,1)*clamp(-2*dot(n,palm.n),0,1)*palmBlend;
      let col,row,coverage,ao=1,palmMask=0,cuff=0;
      if (digit) {
        const [d,j]=digit, frame=rest[d][j], offset=sub(p,frame.p);
        const t=clamp(dot(offset,frame.f)/frame.reach,0,1);
        const palmar = clamp(-dot(n,frame.n),0,1);
        palmMask = clamp((palmar-.12)*1.35,0,1);
        if (j===0) {
          // Share continuous palm UV & weight-faded coverage across the thenar/MCP seam.
          col=palmCol;
          row=palmRow;
          coverage=palmCov;
        } else {
          col=4*(4-d)+1.5+1.5*clamp(dot(offset,frame.s)/8,-1,1);
          row=j===2 ? 19+3*t : 17+2*t;
          coverage=(j===1 ? clamp(t*5,0,1) : 1)*clamp(-2*dot(n,frame.n),0,1);
        }
        // Crease darkening in inter-digital webs and phalanx flex folds.
        let minNeighbor = 999;
        for (const nd of [d-1,d+1]) {
          if (nd<0 || nd>4) continue;
          const nc = chains[nd];
          minNeighbor = Math.min(minNeighbor, segDist(p,nc[0],nc[1]), segDist(p,nc[1],nc[2]));
        }
        const webAO = clamp((minNeighbor-7)/15,0,1);
        const fold = (j>0 && t<.20) || (j<2 && t>.82) ? (1-Math.min(t,1-t)/.20)*palmar*.14 : 0;
        ao = clamp(.64 + .36*webAO - fold, .56, 1);
      } else {
        if (palmT<.30 && dot(n,palm.f)<-.90) {
          capSum=add(capSum,p);
          capCount++;
        }
        col=palmCol;
        row=palmRow;
        palmMask = clamp((palmPalmar-.12)*1.35,0,1);
        coverage=palmCov;
        // Tailored ergonomic wrist collar with subtle recessed trim seam.
        cuff = clamp((.23-palmT)*13,0,1);
        const cuffSeam = Math.exp(-Math.pow((palmT-.235)/.018,2))*.12;
        const knuckleCrease = palmT>.76 ? (palmT-.76)*palmPalmar*.48 : 0;
        const palmCup = (1-Math.abs(2*dot(palmOffset,palm.s)/palm.width))*clamp(palmT*1.6,0,1)*palmPalmar*.11;
        ao = clamp(.96 - knuckleCrease - palmCup - cuffSeam - cuff*.08, .66, 1);
      }
      pressure.set([(col+.5)/20,(row+.5)/23,coverage],i*3);
      detail.set([ao,palmMask,cuff],i*3);
    }
    const wristBind=capCount ? palmFrame(add(mul(capSum,1/capCount),mul(palm.f,3)),bases,1) : palm;
    const bindFrames=chains.map(chain=>fingerFrames(chain,wristBind,1));
    // Cache only the distal soft cap in bone-local mm relative to the tracked
    // endpoint. Its facing extent differs across digits and contact directions.
    const pads=digits.map(()=>[]);
    for (let i=0;i<count;i++) {
      const digit=boneMap.get(dominant[i]);
      if (!digit || digit[1]!==2) continue;
      const d=digit[0], bone=bindFrames[d][2];
      const offset=sub(Array.from(positions.subarray(i*3,i*3+3)),chains[d][3]);
      const along=dot(offset,bone.f);
      if (along>=-.25*bone.reach) pads[d].push([along,dot(offset,bone.s),dot(offset,bone.n)]);
    }
    return {positions,directions,joints,weights,pressure,detail,wristBind,indices:accessor(primitive.indices,Uint16Array,1),
      wrist,ids,pads,rest:bindFrames};
  }

  let meshPromise, reference;
  function loadMesh() {
    if (!meshPromise) meshPromise=fetch('./device-glove/hand-posable.glb').then(response=>{
      if (!response.ok) throw Error('Hand model HTTP '+response.status);
      return response.arrayBuffer();
    }).then(buffer=>{reference=readMesh(buffer);return reference;}).catch(error=>{meshPromise=null;throw error;});
    return meshPromise;
  }

  function inFrame(vector,src,dst) {
    return add(add(mul(dst.f,dot(vector,src.f)),mul(dst.s,dot(vector,src.s))),mul(dst.n,dot(vector,src.n)));
  }

  function bindShape(mesh,palm,scale,observedBases) {
    const knuckles=mesh.rest.map(bones=>{
      const offset=inFrame(sub(bones[0].p,mesh.wristBind.p),mesh.wristBind,palm);
      return add(palm.p,mul(offset,scale));
    });
    // Register the rigid palm to the knuckles. The glove coordinate origin
    // and the GLB wrist cap are different landmarks.
    const offsets=observedBases.map((base,i)=>sub(base,knuckles[i]));
    const shift=mul(offsets.reduce(add),1/offsets.length);
    return {root:add(palm.p,shift),knuckles:knuckles.map(base=>add(base,shift)),
      lengths:mesh.rest.map(bones=>bones.map(b=>b.reach*scale)),scale};
  }

  // The cuff and palm determine the mesh scale. Coil mounting offsets measured
  // during extension must never resize the palm or move all five knuckles.
  function rigScale(side,size) {
    const {root,knuckles}=HandModel.coordinates(side,size);
    return palmFrame(root,knuckles,side==='right' ? 1 : -1).width/reference.wristBind.width;
  }

  // The local constrained solver works at the model's own knuckles and link lengths.
  function referenceShape(side,size,calibration) {
    if (!reference) return null;
    const {root,knuckles}=HandModel.coordinates(side,size);
    const palm=palmFrame(root,knuckles,side==='right' ? 1 : -1);
    return bindShape(reference,palm,rigScale(side,size),knuckles);
  }

  function displayPose(hand,side,size,calibration,tips,previousPartner) {
    let pose=hand;
    if (reference) {
      const palm=palmFrame(hand.root,hand.fingers.map(f=>f.joints[0]),side==='right' ? 1 : -1);
      const scale=hand.shape?.scale ?? rigScale(side,size);
      if (hand.shape) {
        pose={...hand,rig:{palm,scale}};
      } else {
        // The native solver already supplied the bend. Transfer its joint
        // directions without solving again for the source hand's reach.
        const shape=bindShape(reference,palm,scale,hand.fingers.map(f=>f.joints[0]));
        const fingers=hand.fingers.map((finger,i)=>{
          const joints=[shape.knuckles[i]];
          for (let j=0;j<3;j++) {
            const fallback=inFrame(reference.rest[i][j].f,reference.wristBind,palm);
            const direction=unit(sub(finger.joints[j+1],finger.joints[j]),fallback);
            joints.push(add(joints[j],mul(direction,shape.lengths[i][j])));
          }
          return {...finger,joints};
        });
        pose={...hand,root:shape.root,fingers,knuckles:shape.knuckles,rig:{palm:{...palm,p:shape.root},scale}};
      }
    }
    function contactDistance(partner) {
      const pair=[0,partner];
      const span=sub(pose.fingers[partner].joints[3],pose.fingers[0].joints[3]);
      const normal=unit(span,pose.rig.palm.s);
      return pair.reduce((gap,d,i)=>{
        const bone=fingerFrames(pose.fingers[d].joints,pose.rig.palm,side==='right' ? 1 : -1)[2];
        const direction=[bone.f,bone.s,bone.n].map(axis=>dot(normal,axis)*(i===0 ? 1 : -1));
        let extent=0;
        for (const offset of reference.pads[d]) extent=Math.max(extent,dot(offset,direction));
        return gap+extent*pose.rig.scale;
      },0);
    }
    return HandModel.pinchSurface(pose,tips,previousPartner,size,pose.rig ? contactDistance : null);
  }

  function writeTransform(real,dual,id,src,dst,scale,mirror) {
    const from=[src.f,src.s,src.n], to=[dst.f,dst.s,dst.n];
    const columns=[0,1,2].map(j=>[0,1,2].map(i=>to.reduce((v,axis,k)=>v+axis[i]*from[k][j],0)));
    const t=dst.p.map((v,i)=>v-scale*columns.reduce((sum,col,j)=>sum+col[i]*src.p[j],0));
    // Factor the common left-hand reflection out of every bone before blending.
    columns[1]=mul(columns[1],mirror);
    const diag=columns.map((c,i)=>c[i]), trace=diag[0]+diag[1]+diag[2];
    const q=[0,0,0,0];
    if (trace>0) {
      q[3]=Math.sqrt(1+trace)/2;
      for (let i=0;i<3;i++) {
        const j=(i+1)%3,k=(i+2)%3;
        q[i]=(columns[j][k]-columns[k][j])/(4*q[3]);
      }
    } else {
      const i=diag.indexOf(Math.max(...diag)), j=(i+1)%3, k=(i+2)%3;
      q[i]=Math.sqrt(1+diag[i]-diag[j]-diag[k])/2;
      q[j]=(columns[i][j]+columns[j][i])/(4*q[i]);
      q[k]=(columns[i][k]+columns[k][i])/(4*q[i]);
      q[3]=(columns[j][k]-columns[k][j])/(4*q[i]);
    }
    const v=q.slice(0,3);
    real.set(q,4*id);
    dual.set([...mul(add(mul(t,q[3]),cross(t,v)),.5),-.5*dot(t,v)],4*id);
  }

  const vertexShader = `
    attribute vec3 aPos,aNorm,aPressure,aDetail;
    attribute vec4 aJoints,aWeights;
    uniform vec4 uReal[16],uDual[16];
    uniform mat4 uClip;
    uniform mat3 uView;
    uniform float uMirror,uScale,uTracked[16];
    varying vec3 vNormal,vPressure,vDetail;
    varying float vTracked;
    vec3 rotateQ(vec4 q,vec3 p) {return p+2.*cross(q.xyz,cross(q.xyz,p)+q.w*p);}
    void main() {
      // Blend rigid rotations and translations on the same hemisphere. Linear
      // matrix blending collapses the cross section of sharply bent fingers.
      vec4 ref=uReal[int(aJoints.x)], r=vec4(0.), d=vec4(0.);
      for (int i=0;i<4;i++) {
        int id=int(aJoints[i]);
        float weight=aWeights[i]*(dot(uReal[id],ref)<0. ? -1. : 1.);
        r+=weight*uReal[id]; d+=weight*uDual[id];
      }
      float invNorm=inversesqrt(max(dot(r,r),1e-10));
      r*=invNorm; d*=invNorm;
      vec3 translate=2.*(r.w*d.xyz-d.w*r.xyz+cross(r.xyz,d.xyz));
      vec3 flip=vec3(1.,uMirror,1.);
      vTracked=dot(aWeights,vec4(uTracked[int(aJoints.x)],uTracked[int(aJoints.y)],
                                 uTracked[int(aJoints.z)],uTracked[int(aJoints.w)]));
      gl_Position=uClip*vec4(rotateQ(r,aPos*flip*uScale)+translate,1.);
      vNormal=normalize(uView*rotateQ(r,aNorm*flip));
      vPressure=vec3(uMirror>0. ? aPressure.x : 1.-aPressure.x,aPressure.yz);
      vDetail=aDetail;
    }`;

  const fragmentShader = `
    #ifdef GL_FRAGMENT_PRECISION_HIGH
    precision highp float;
    #else
    precision mediump float;
    #endif
    varying vec3 vNormal,vPressure,vDetail;
    varying float vTracked;
    uniform sampler2D uTexture;
    uniform vec3 uHeat;
    uniform int uMode;

    float samplePressure(vec2 uv) {
      vec2 stepUv = vec2(1./20., 1./23.) * .72;
      float c = texture2D(uTexture, uv).r * .44;
      c += texture2D(uTexture, uv + vec2(stepUv.x, 0.)).r * .14;
      c += texture2D(uTexture, uv - vec2(stepUv.x, 0.)).r * .14;
      c += texture2D(uTexture, uv + vec2(0., stepUv.y)).r * .14;
      c += texture2D(uTexture, uv - vec2(0., stepUv.y)).r * .14;
      return c * 255.;
    }

    // Matches the 2D palm-pressure ramp: cobalt -> cyan -> gold -> coral.
    vec3 heatRamp(float v) {
      vec3 c0 = vec3(0.118, 0.451, 0.937);
      vec3 c1 = vec3(0.090, 0.831, 0.875);
      vec3 c2 = vec3(1.000, 0.843, 0.259);
      vec3 c3 = vec3(0.996, 0.306, 0.180);
      vec3 col = mix(c0, c1, clamp(v, 0., 1.));
      col = mix(col, c2, clamp(v - 1., 0., 1.));
      return mix(col, c3, clamp(v - 2., 0., 1.));
    }

    void main() {
      // Depth pre-pass for clean translucent X-ray shell without self-overlap.
      if (uMode == 2) {
        gl_FragColor = vec4(0.);
        return;
      }
      vec3 n = normalize(vNormal);
      if (!gl_FrontFacing) n = -n;
      float ao = vDetail.x;
      float palmMask = vDetail.y;
      float cuffMask = vDetail.z;

      // Three-point studio lighting: warm key, cool teal stage fill, crisp mint rim.
      vec3 keyDir = normalize(vec3(-0.44, 0.58, 0.78));
      vec3 rimDir = normalize(vec3(0.66, 0.26, -0.45));
      vec3 viewDir = vec3(0., 0., 1.);
      float ndl = dot(n, keyDir);
      float wrapDiff = clamp((ndl + 0.38) / 1.38, 0., 1.);
      float fresnel = pow(clamp(1. - max(0., n.z), 0., 1.), 2.5);
      vec3 halfVec = normalize(keyDir + viewDir);
      float specPower = mix(34., 16., palmMask);
      float spec = pow(max(0., dot(n, halfVec)), specPower) * mix(0.24, 0.11, palmMask);

      // Subtle tactile weave micro-texture on the active palmar sensor pad.
      float weave = 0.;
      if (vPressure.z > 0.08) {
        vec2 grid = sin(vPressure.xy * vec2(20., 23.) * 6.28318);
        weave = (grid.x * grid.y) * 0.022 * vPressure.z;
      }

      // Ergonomic satin ivory-pearl shell + cool slate-teal tactile palm pad + tailored wrist cuff.
      vec3 dorsalBase = vec3(0.89, 0.91, 0.93);
      vec3 palmBase = vec3(0.60, 0.72, 0.77) + vec3(weave);
      vec3 cuffBase = vec3(0.18, 0.30, 0.35);
      vec3 albedo = mix(dorsalBase, palmBase, palmMask);
      albedo = mix(albedo, cuffBase, cuffMask);

      vec3 hemiFill = mix(vec3(0.20, 0.34, 0.39), vec3(0.86, 0.93, 0.96), n.y * 0.5 + 0.5);
      vec3 keyTint = vec3(1.00, 0.98, 0.94);
      // Warm soft terminator scatter gives the hand organic volume instead of chalky gray.
      float terminator = pow(clamp(1. - abs(ndl), 0., 1.), 2.4) * (1. - palmMask * 0.45) * (1. - cuffMask);
      vec3 scatter = vec3(0.94, 0.77, 0.70) * terminator * 0.105;
      vec3 rimLight = vec3(0.42, 0.92, 0.84) * fresnel * (0.28 + 0.36 * max(0., dot(n, rimDir) + 0.45));

      vec3 lit = albedo * (hemiFill * 0.42 + keyTint * wrapDiff * 0.78) * ao + scatter + vec3(spec) * ao + rimLight;

      float contact = 0.;
      if (uHeat.x > 0. && vPressure.z > 0.001) {
        float adc = samplePressure(vPressure.xy);
        float level = 3. * sqrt(clamp(adc / uHeat.y, 0., 1.));
        vec3 heat = heatRamp(level);
        // Keep 3D form and satin specular alive across the tactile heatmap.
        vec3 heatLit = heat * (0.74 + 0.32 * wrapDiff) * mix(0.86, 1., ao) + vec3(spec * 0.24);
        contact = vPressure.z * smoothstep(uHeat.z, uHeat.z + 3.0, adc);
        lit = mix(lit, heatLit, 0.92 * contact);
      }

      // Softly desaturate untracked fingers toward cool frosted slate.
      float luma = dot(lit, vec3(0.299, 0.587, 0.114));
      vec3 untrackedCol = mix(vec3(luma) * vec3(0.68, 0.77, 0.82), lit, 0.32);
      vec3 color = mix(untrackedCol, lit, vTracked);
      // Soft highlight shoulder preserves shadow depth and saturated heatmap hues.
      color = clamp(color * inversesqrt(vec3(1.) + 0.42 * color * color), 0., 1.);

      if (uMode == 1) {
        // Translucent CAD shell for mesh + skeleton mode (premultiplied alpha).
        float alpha = mix(0.20 + 0.34 * fresnel, 0.84, contact);
        gl_FragColor = vec4(color * alpha, alpha);
      } else {
        gl_FragColor = vec4(color, 1.);
      }
    }`;

  function create(canvas,onReady) {
    const gl=canvas.getContext('webgl',{alpha:true,antialias:true,premultipliedAlpha:true});
    if (!gl) {
      // The 2D skeleton still uses the asset's physical dimensions.
      loadMesh().then(()=>onReady?.()).catch(error=>console.warn('Hand rig:',error));
      return null;
    }
    const program=gl.createProgram();
    for (const [type,code] of [[gl.VERTEX_SHADER,vertexShader],[gl.FRAGMENT_SHADER,fragmentShader]]) {
      const shader=gl.createShader(type);
      gl.shaderSource(shader,code);
      gl.compileShader(shader);
      gl.attachShader(program,shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program,gl.LINK_STATUS)) {
      console.warn('Hand skin:',gl.getProgramInfoLog(program));
      return null;
    }
    gl.useProgram(program);
    const uniform=name=>gl.getUniformLocation(program,name);
    const realUniform=uniform('uReal[0]'), dualUniform=uniform('uDual[0]'), scaleUniform=uniform('uScale');
    const clip=uniform('uClip'), view=uniform('uView');
    const modeUniform=uniform('uMode');
    const mirror=uniform('uMirror'), heatParams=uniform('uHeat'), tracked=uniform('uTracked[0]');
    const texture=gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D,texture);
    for (const param of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D,param,gl.CLAMP_TO_EDGE);
    for (const param of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D,param,gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D,0,gl.LUMINANCE,20,23,0,gl.LUMINANCE,gl.UNSIGNED_BYTE,new Uint8Array(460));
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);
    gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
    let mesh, previousHand, previousPressure;
    const real=new Float32Array(16*4), dual=new Float32Array(16*4), confidence=new Float32Array(16).fill(1);
    loadMesh().then(asset=>{
      const attrs=[['aPos',asset.positions,3],['aNorm',asset.directions,3],['aWeights',asset.weights,4],
        ['aJoints',asset.joints,4],['aPressure',asset.pressure,3],['aDetail',asset.detail,3]];
      for (const [name,data,size] of attrs) {
        gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
        gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW);
        const loc=gl.getAttribLocation(program,name);
        if (loc<0) continue;
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc,size,data instanceof Uint8Array ? gl.UNSIGNED_BYTE : gl.FLOAT,false,0,0);
      }
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer());
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,asset.indices,gl.STATIC_DRAW);
      mesh=asset;
      onReady?.();
    }).catch(error=>console.warn('Hand skin:',error));
    return {draw(hand,side,size,project,width,height,heat,mode='skin') {
      if (!mesh || !width || !height || gl.isContextLost()) return false;
      const ratio=Math.min(2,window.devicePixelRatio||1);
      if (canvas.width!==Math.round(width*ratio)) canvas.width=Math.round(width*ratio);
      if (canvas.height!==Math.round(height*ratio)) canvas.height=Math.round(height*ratio);
      gl.viewport(0,0,canvas.width,canvas.height);
      gl.clearColor(0,0,0,0);
      gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
      if (!hand) return true;
      if (!hand.rig) return false;
      const sign=side==='right' ? 1 : -1;
      if (hand!==previousHand) {
        const chains=hand.fingers.map(f=>f.joints);
        const {palm,scale}=hand.rig;
        writeTransform(real,dual,mesh.wrist,mesh.wristBind,palm,scale,sign);
        chains.forEach((chain,d)=>fingerFrames(chain,palm,sign).forEach((frame,j)=>{
          const id=mesh.ids[d][j];
          writeTransform(real,dual,id,mesh.rest[d][j],frame,scale,sign);
          confidence[id]=hand.fingers[d].tracked ? 1 : 0;
        }));
        gl.uniform4fv(realUniform,real);
        gl.uniform4fv(dualUniform,dual);
        gl.uniform1f(scaleUniform,scale);
        gl.uniform1fv(tracked,confidence);
        previousHand=hand;
      }
      const o=project([0,0,0]);
      const axes=[[1,0,0],[0,1,0],[0,0,1]].map(p=>sub(project(p),o));
      const clipAxes=axes.flatMap(([x,y,z])=>[2*x/width,-2*y/height,z/420,0]);
      gl.uniformMatrix4fv(clip,false,[...clipAxes,2*o[0]/width-1,1-2*o[1]/height,o[2]/420,1]);
      // Match front-face winding to clip-space handedness and left/right mirroring.
      const clipDet = clipAxes[0]*(clipAxes[5]*clipAxes[10]-clipAxes[6]*clipAxes[9])
                    - clipAxes[1]*(clipAxes[4]*clipAxes[10]-clipAxes[6]*clipAxes[8])
                    + clipAxes[2]*(clipAxes[4]*clipAxes[9]-clipAxes[5]*clipAxes[8]);
      gl.frontFace(clipDet*sign<0 ? gl.CCW : gl.CW);
      const rows=[0,1,2].map((i)=>unit(axes.map(a=>i===0 ? a[i] : -a[i]),[0,0,0]));
      gl.uniformMatrix3fv(view,false,[0,1,2].flatMap(i=>rows.map(row=>row[i])));
      gl.uniform1f(mirror,sign);
      if (heat?.data && heat.data!==previousPressure) {
        gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,20,23,gl.LUMINANCE,gl.UNSIGNED_BYTE,
          heat.data instanceof Uint8Array ? heat.data : Uint8Array.from(heat.data));
        previousPressure=heat.data;
      }
      gl.uniform3fv(heatParams,[heat?.data ? 1 : 0,heat?.limit||32,heat?.threshold??4]);
      if (mode==='hand') {
        // Pass 1: depth-only pre-pass removes ugly internal finger overlap.
        gl.disable(gl.BLEND);
        gl.colorMask(false,false,false,false);
        gl.depthMask(true);
        gl.depthFunc(gl.LESS);
        gl.uniform1i(modeUniform,2);
        gl.drawElements(gl.TRIANGLES,mesh.indices.length,gl.UNSIGNED_SHORT,0);
        // Pass 2: translucent Fresnel shell over the 2D skeleton.
        gl.colorMask(true,true,true,true);
        gl.enable(gl.BLEND);
        gl.depthMask(false);
        gl.depthFunc(gl.LEQUAL);
        gl.uniform1i(modeUniform,1);
        gl.drawElements(gl.TRIANGLES,mesh.indices.length,gl.UNSIGNED_SHORT,0);
        gl.depthMask(true);
        gl.depthFunc(gl.LESS);
        gl.disable(gl.BLEND);
      } else {
        gl.disable(gl.BLEND);
        gl.colorMask(true,true,true,true);
        gl.depthMask(true);
        gl.depthFunc(gl.LESS);
        gl.uniform1i(modeUniform,0);
        gl.drawElements(gl.TRIANGLES,mesh.indices.length,gl.UNSIGNED_SHORT,0);
      }
      return true;
    }};
  }
  return {create,referenceShape,displayPose,wristRotation,framingCenter};
})();
