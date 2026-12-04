/* Interactive, local-only geometry preview. Coordinates are millimetres. */
(function(global){
  'use strict';
  const segments=32;
  function stlTriangles(encoded){
    const binary=global.atob(encoded),bytes=new Uint8Array(binary.length);
    for(let i=0;i<binary.length;i++)bytes[i]=binary.charCodeAt(i);
    const view=new DataView(bytes.buffer),count=view.getUint32(80,true);
    if(bytes.length!==84+50*count||count>200000)throw new Error('Invalid STL mesh');
    return Array.from({length:count},(_,i)=>Array.from({length:3},(_,j)=>Array.from({length:3},(_,k)=>view.getFloat32(84+i*50+12+j*12+k*4,true)*1000)));
  }
  function cupTriangles(top,bottom,height){
    const outerTop=top/2,outerBottom=bottom/2,innerTop=Math.max(0,outerTop-2),innerBottom=Math.max(0,outerBottom-2),triangles=[];
    const point=(r,z,a)=>[r*Math.cos(a),r*Math.sin(a),z],pushQuad=(a,b,c,d)=>triangles.push([a,b,c],[a,c,d]);
    for(let i=0;i<segments;i++){
      const a=i*2*Math.PI/segments,b=(i+1)*2*Math.PI/segments,z0=-height/2,z1=height/2;
      const ob0=point(outerBottom,z0,a),ob1=point(outerBottom,z0,b),ot0=point(outerTop,z1,a),ot1=point(outerTop,z1,b);
      const it0=point(innerTop,z1,a),it1=point(innerTop,z1,b),ib0=point(innerBottom,z0+3,a),ib1=point(innerBottom,z0+3,b);
      pushQuad(ob0,ob1,ot1,ot0);pushQuad(ot0,ot1,it1,it0);pushQuad(it0,it1,ib1,ib0);
      triangles.push([[0,0,z0],ob1,ob0],[[0,0,z0+3],ib0,ib1]);
    }
    return triangles;
  }
  function bounds(triangles){
    const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
    for(const triangle of triangles)for(const p of triangle)for(let i=0;i<3;i++){
      lo[i]=Math.min(lo[i],p[i]);hi[i]=Math.max(hi[i],p[i]);
    }
    return hi.map((value,i)=>value-lo[i]);
  }
  function mount(container,model){
    const width=480,height=350,doc=container.ownerDocument||global.document;
    if(model.meshUrl&&!model.meshTriangles){
      fetch(model.meshUrl).then(response=>{
        if(!response.ok)throw Error('mesh');
        return response.json();
      }).then(({vertices,faces})=>{
        if(!Array.isArray(vertices)||!Array.isArray(faces)||!faces.length||faces.length>200000)throw Error('mesh');
        mount(container,{...model,meshTriangles:faces.map(face=>face.map(i=>vertices[i]))});
      }).catch(()=>{container.textContent='网格无法读取';});
      return {mesh:true};
    }
    const meshExtent=model.meshTriangles?bounds(model.meshTriangles):null;
    const h=meshExtent?.[2]??Number(model.heightMm),top=meshExtent?.[0]??Number(model.topDiameterMm),bottom=meshExtent?.[1]??Number(model.bottomDiameterMm);
    if(![h,top,bottom].every(v=>Number.isFinite(v)&&v>0)){
      const note=doc.createElement('p');note.className='pipeline-object-preview-note';note.textContent='当前物体缺少尺寸信息，无法生成三维预览。';container.appendChild(note);return {mesh:false};
    }
    const canvas=doc.createElement('canvas');canvas.width=width;canvas.height=height;
    canvas.className='pipeline-object-canvas';canvas.tabIndex=0;
    canvas.setAttribute('aria-label','可旋转的交互物体三维预览，拖动或使用方向键旋转');
    let triangles=model.meshTriangles,mesh=Boolean(triangles);
    if(model.id==='white_cup_2'&&global.EGO_OBJECT_PREVIEW_STL){
      try{triangles=stlTriangles(global.EGO_OBJECT_PREVIEW_STL);mesh=true;}catch{}
    }
    if(!triangles)triangles=cupTriangles(top,bottom,h);
    const note=doc.createElement('p');note.className='pipeline-object-preview-note';
    note.textContent=model.meshTriangles?'录制对应的扫描网格':(mesh?'白杯2登记的尺寸构造近似网格，假设壁厚2 mm':'按标称尺寸生成的几何预览，非实物网格')+' · 口径 '+top+' / 底径 '+bottom+' / 高 '+h+' mm · 拖动旋转';
    const reset=doc.createElement('button');reset.type='button';reset.className='pipeline-object-reset';reset.textContent='重置视角';
    container.appendChild(canvas);container.appendChild(note);container.appendChild(reset);
    const ctx=canvas.getContext('2d');if(!ctx)return {canvas,mesh};
    let yaw=-.65,pitch=.45,pointer=null;
    const scale=250/Math.max(h,top,bottom);
    function project(p){
      const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
      const x=cy*p[0]-sy*p[1],d=sy*p[0]+cy*p[1],vertical=cp*p[2]-sp*d,depth=sp*p[2]+cp*d;
      return [width/2+x*scale,height/2-vertical*scale,depth];
    }
    function draw(){
      ctx.clearRect(0,0,width,height);ctx.fillStyle='#101c29';ctx.fillRect(0,0,width,height);
      const faces=triangles.map(tri=>{
        const p=tri.map(project),a=p[0],b=p[1],c=p[2];
        const cross=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
        const shade=cross<0?'#9fc3cc':'#c1d8dd';
        return {p,depth:(a[2]+b[2]+c[2])/3,shade};
      }).sort((a,b)=>a.depth-b.depth);
      for(const face of faces){
        ctx.beginPath();ctx.moveTo(face.p[0][0],face.p[0][1]);ctx.lineTo(face.p[1][0],face.p[1][1]);ctx.lineTo(face.p[2][0],face.p[2][1]);ctx.closePath();ctx.fillStyle=face.shade;ctx.fill();
      }
    }
    canvas.onpointerdown=e=>{if(e.button!==undefined&&e.button!==0)return;pointer={id:e.pointerId,x:e.clientX,y:e.clientY};canvas.setPointerCapture?.(e.pointerId);e.preventDefault();};
    canvas.onpointermove=e=>{if(!pointer||pointer.id!==e.pointerId)return;yaw+=(e.clientX-pointer.x)*.012;pitch=Math.max(-1.45,Math.min(1.45,pitch+(e.clientY-pointer.y)*.012));pointer.x=e.clientX;pointer.y=e.clientY;draw();};
    canvas.onpointerup=canvas.onpointercancel=e=>{if(pointer&&pointer.id===e.pointerId){canvas.releasePointerCapture?.(e.pointerId);pointer=null;}};
    canvas.onkeydown=e=>{const delta=.15;if(e.key==='ArrowLeft')yaw-=delta;else if(e.key==='ArrowRight')yaw+=delta;else if(e.key==='ArrowUp')pitch=Math.max(-1.45,pitch-delta);else if(e.key==='ArrowDown')pitch=Math.min(1.45,pitch+delta);else return;e.preventDefault();e.stopPropagation();draw();};
    reset.onclick=()=>{yaw=-.65;pitch=.45;draw();};draw();return {canvas,mesh};
  }
  global.EgoObjectPreview={mount,stlTriangles,cupTriangles};
})(window);
