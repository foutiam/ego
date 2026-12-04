/* Target model projection in the same rectified CAM0 image space as the seed. */
(function(global){
  'use strict';
  const width=960,height=540,focal=width/(2*Math.tan(Math.PI/3));
  const clip=(value,lo,hi)=>Math.min(hi,Math.max(lo,value));
  const finite=(v,n)=>Array.isArray(v)&&v.length===n&&v.every(Number.isFinite);
  const matrix=v=>Array.isArray(v)&&v.length===3&&v.every(row=>finite(row,3));
  const dot=(a,b)=>a.reduce((sum,value,i)=>sum+value*b[i],0);
  const matVec=(m,v)=>m.map(row=>dot(row,v));
  const cross=([x,y,z],[a,b,c])=>[y*c-z*b,z*a-x*c,x*b-y*a];
  const unit=v=>{const length=Math.hypot(...v);return length>1e-9?v.map(x=>x/length):null;};
  const degrees=value=>value*180/Math.PI;
  const rad=value=>value*Math.PI/180;

  function rotation([a,b,c]){
    const [sx,sy,sz]=[a,b,c].map(x=>Math.sin(rad(x)));
    const [cx,cy,cz]=[a,b,c].map(x=>Math.cos(rad(x)));
    return [[cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx],
            [sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx],[-sy,cy*sx,cy*cx]];
  }
  function angles(m){
    const pitch=Math.asin(clip(-m[2][0],-1,1));
    if(Math.abs(Math.cos(pitch))<1e-7)return [degrees(Math.atan2(-m[1][2],m[1][1])),degrees(pitch),0];
    return [degrees(Math.atan2(m[2][1],m[2][2])),degrees(pitch),degrees(Math.atan2(m[1][0],m[0][0]))];
  }
  function project(point,minDepth=.035){
    if(!finite(point,3)||point[2]<minDepth)return null;
    return [width/2+point[0]*focal/point[2],height/2+point[1]*focal/point[2]];
  }
  function poseAt([x,y],depth,orientation){
    return {frame:'cam0_optical',translationM:[(x-width/2)*depth/focal,(y-height/2)*depth/focal,depth],rotationDeg:orientation.slice()};
  }
  function validPose(pose){
    return pose?.frame==='cam0_optical'&&finite(pose.translationM,3)&&finite(pose.rotationDeg,3)&&
      pose.translationM.slice(0,2).every(x=>Math.abs(x)<=3)&&pose.translationM[2]>=.1&&pose.translationM[2]<=3&&
      pose.rotationDeg.every(x=>Math.abs(x)<=180);
  }
  function initial(preview){
    if(validPose(preview?.targetPose))return preview.targetPose;
    if(!finite(preview?.point,2))return null;
    const hint=preview.poseCandidate;
    let depth=.55,orientation=[110,0,0];
    if(matrix(hint?.cameraRotation)&&finite(hint.cameraTranslation,3)){
      if(finite(hint.centerReference,3)){
        const z=dot(hint.cameraRotation[2],hint.centerReference)+hint.cameraTranslation[2];
        if(z>=.1&&z<=3)depth=z;
      }
      if(matrix(hint.rotationReference)){
        const cols=hint.rotationReference[0].map((_,i)=>hint.rotationReference.map(row=>row[i]));
        orientation=angles(hint.cameraRotation.map(r=>cols.map(c=>dot(r,c))));
      }else if(finite(hint.axisReference,3)){
        const z=unit(matVec(hint.cameraRotation,hint.axisReference));
        const x=z&&unit(cross(Math.abs(z[0])<.9?[1,0,0]:[0,1,0],z));
        if(x){
          const y=cross(z,x);
          orientation=angles(x.map((value,i)=>[value,y[i],z[i]]));
        }
      }
    }
    return poseAt(preview.point,depth,orientation);
  }

  const meshCache=new Map();
  function geometry(id){
    const preview=global.EgoObjectPreview;
    const model=global.EGO_PIPELINE_DATA?.objects?.find(row=>row.id===id);
    if(!preview||!model)return null;
    if(!meshCache.has(id)){
      let faces,isSTL=false;
      if(id==='white_cup_2'&&global.EGO_OBJECT_PREVIEW_STL){
        try{faces=preview.stlTriangles(global.EGO_OBJECT_PREVIEW_STL);isSTL=true;}catch{}
      }
      if(!faces)faces=preview.cupTriangles(model.topDiameterMm,model.bottomDiameterMm,model.heightMm);
      meshCache.set(id,{isSTL,faces:faces.map(face=>face.map(point=>point.map(x=>x/1000)))});
    }
    return meshCache.get(id);
  }
  function paintModel(ctx,model,pose,scale){
    const axes=rotation(pose.rotationDeg),origin=pose.translationM;
    const polygons=[];
    for(const face of model.faces){
      const xyz=face.map(point=>matVec(axes,point).map((v,i)=>v+origin[i]));
      const uv=xyz.map(point=>project(point));
      if(uv.some(point=>!point))continue;
      const [a,b,c]=xyz,normal=unit(cross(b.map((v,i)=>v-a[i]),c.map((v,i)=>v-a[i])));
      const light=normal?Math.abs(dot(normal,[.25,-.45,-.75])):0;
      polygons.push({uv,depth:(a[2]+b[2]+c[2])/3,light});
    }
    polygons.sort((a,b)=>b.depth-a.depth);
    ctx.lineWidth=.48/scale;
    ctx.strokeStyle='rgba(124,239,213,.38)';
    for(const {uv,light} of polygons){
      ctx.beginPath();ctx.moveTo(...uv[0]);ctx.lineTo(...uv[1]);ctx.lineTo(...uv[2]);ctx.closePath();
      ctx.fillStyle='rgba(80,'+Math.round(169+light*65)+','+Math.round(157+light*58)+',.32)';
      ctx.fill();ctx.stroke();
    }
  }

  function imagePoint(event,canvas,view){
    const rect=canvas.getBoundingClientRect();
    return [(event.clientX-rect.left)*width/rect.width,(event.clientY-rect.top)*height/rect.height];
  }
  const inside=([x,y])=>Number.isFinite(x)&&Number.isFinite(y)&&x>=0&&x<width&&y>=0&&y<height;
  const unzoom=([x,y],{scale,x:tx,y:ty})=>[(x-tx)/scale,(y-ty)/scale];
  function viewAt(scale,x,y){
    return {scale,x:clip(x,width*(1-scale),0),y:clip(y,height*(1-scale),0)};
  }
  function zoomAt(view,point,factor){
    const scale=clip(view.scale*factor,1,8),pixel=unzoom(point,view);
    return viewAt(scale,point[0]-pixel[0]*scale,point[1]-pixel[1]*scale);
  }

  global.EgoTargetPose={geometry,initial,poseAt,project,validPose,paintModel,imagePoint,inside,unzoom,viewAt,zoomAt};
})(window);

