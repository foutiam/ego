'use strict';

// Palm-facing left hand in drawing coordinates. The right hand mirrors both the
// outline and the within-pad wire order. Positions are schematic, not measured mm.
const PalmPressure = (() => {
  const width=164, height=224;
  const silhouette=new Path2D(
    'M65 217 C64 206 59 198 51 190 C39 178 32 165 23 151 L7 129 '+
    'C1 119 7 111 15 115 C23 118 34 132 43 140 Q49 144 47 131 L37 49 '+
    'C35 35 50 30 54 44 L66 99 Q68 105 69 96 L70 25 C70 12 86 11 88 25 '+
    'L90 93 Q91 99 93 91 L101 32 C103 19 118 21 118 34 L112 101 '+
    'Q111 109 116 101 L133 60 C138 48 151 53 148 65 L137 113 '+
    'C134 130 137 146 133 164 Q130 182 120 202 L118 217 Q92 222 65 217 Z');
  const creases=new Path2D('M47 141 Q66 149 70 181 M57 120 Q88 133 123 114 M66 209 Q92 214 118 209');
  // Centres of the distal and middle contact pads, then the sensor pitch across.
  const digits=[
    [[12,121],[36,149],2.7], [[46,43],[54,82],3.0], [[79,23],[80,69],3.1],
    [[110,32],[105,75],3.1], [[141,61],[130,94],2.5]
  ];
  const cache={};
  function geometry(side) {
    if (cache[side]) return cache[side];
    const right=side==='right';
    const points=MatrixFrame.layout(side).map(point=>{
      const {region,row,col}=point;
      let x,y,radius;
      if (region===5) {
        // Row zero is the heel; the pad becomes wider toward the knuckles.
        const v=row/14;
        const u=(right ? 15-col : col-4)/15;
        const left=68-15*v-5*Math.sin(Math.PI*v), rightEdge=115+16*v;
        x=left+(rightEdge-left)*u;
        y=201-89*v-5*Math.sin(Math.PI*u)*v+3*Math.abs(2*u-1);
        radius=1.75;
      } else {
        const [tip,mid,pitch]=digits[region];
        const dx=mid[0]-tip[0], dy=mid[1]-tip[1], len=Math.hypot(dx,dy);
        const u=((right ? 3-col%4 : col%4)-1.5)*pitch;
        // Rows 19..22 sit on the distal pad; 17..18 sit on the middle pad.
        const v=[1,.86,.47,.33,.19,.05][row-17];
        x=tip[0]+dx*v+dy/len*u;
        y=tip[1]+dy*v-dx/len*u;
        radius=pitch*.45;
      }
      return {...point,x:right ? width-x : x,y,radius};
    });
    cache[side]=points;
    return points;
  }

  // Spread each measured contact over its immediate neighbourhood. Taking
  // the strongest contribution keeps adjacent peaks independent of draw order.
  const stops=[[30,115,239],[23,212,223],[255,215,66],[254,78,46]];
  const ramp=Array.from({length:256},(_,k)=>{
    const v=Math.sqrt(k/255)*3, i=Math.min(2,Math.floor(v));
    return stops[i].map((a,j)=>Math.round(a+(stops[i+1][j]-a)*(v-i)));
  });
  const fields={};
  function makeField(side) {
    const canvas=document.createElement('canvas');
    canvas.width=width; canvas.height=height;
    const ctx=canvas.getContext('2d');
    const brushes=geometry(side).map(({channel,x,y,region})=>{
      const rx=region===5 ? 6.8 : 4.0, ry=region===5 ? 9.2 : 6.5;
      const pixels=[], weights=[];
      for (let j=Math.max(0,Math.floor(y-ry));j<Math.min(height,y+ry);j++) {
        for (let i=Math.max(0,Math.floor(x-rx));i<Math.min(width,x+rx);i++) {
          const r=((i+.5-x)/rx)**2+((j+.5-y)/ry)**2;
          if (r>=1) continue;
          pixels.push(j*width+i);
          weights.push((1-r)*(1-r));
        }
      }
      return {channel,pixels:Uint16Array.from(pixels),weights:Float32Array.from(weights)};
    });
    return {canvas,ctx,brushes,levels:new Uint8Array(width*height),image:ctx.createImageData(width,height)};
  }

  function heatLayer(side,pressure,limit,threshold) {
    const field=fields[side] || (fields[side]=makeField(side));
    const {levels,brushes,image}=field;
    levels.fill(0);
    for (const {channel,pixels,weights} of brushes) {
      if (pressure[channel]<=threshold) continue;
      const peak=255*Math.min(1,pressure[channel]/limit);
      for (let j=0;j<pixels.length;j++) {
        const p=pixels[j], strength=Math.round(peak*weights[j]);
        if (strength>levels[p]) levels[p]=strength;
      }
    }
    for (let i=0;i<levels.length;i++) {
      const k=levels[i], offset=i*4;
      image.data[offset+3]=Math.min(255,k*24);
      if (!k) continue;
      const rgb=ramp[k];
      image.data[offset]=rgb[0]; image.data[offset+1]=rgb[1]; image.data[offset+2]=rgb[2];
    }
    field.ctx.putImageData(image,0,0);
    return field.canvas;
  }

  function draw({ctx,width:w,height:h},side,pressure,limit,selected=null,threshold=4) {
    if (!w || !h) return;
    const scale=Math.min(w/(width+8),h/(height+8));
    const left=(w-width*scale)/2, top=(h-height*scale)/2;
    ctx.save();
    ctx.translate(left,top);
    ctx.scale(scale,scale);
    ctx.save();
    if (side==='right') { ctx.translate(width,0); ctx.scale(-1,1); }
    ctx.fillStyle=pressure ? '#526e80' : '#425762';
    ctx.strokeStyle='#d9e9ec'; ctx.lineWidth=1.5;
    ctx.fill(silhouette); ctx.stroke(silhouette);
    ctx.strokeStyle='#76929e'; ctx.lineWidth=1;
    ctx.stroke(creases);
    // Clip the pressure layer to the same physical outline.
    ctx.clip(silhouette);
    if (side==='right') { ctx.scale(-1,1); ctx.translate(-width,0); }
    if (pressure) ctx.drawImage(heatLayer(side,pressure,limit,threshold),0,0);
    ctx.fillStyle=pressure ? 'rgba(225,244,248,.30)' : 'rgba(207,228,236,.19)';
    ctx.beginPath();
    for (const {x,y,radius} of geometry(side)) {
      ctx.moveTo(x+radius*.56,y);
      ctx.arc(x,y,radius*.56,0,Math.PI*2);
    }
    ctx.fill();
    const selection=selected!=null && geometry(side).find(point=>point.channel===selected);
    if (selection) {
      ctx.beginPath(); ctx.arc(selection.x,selection.y,selection.radius+1.1,0,Math.PI*2);
      ctx.strokeStyle='#132638'; ctx.lineWidth=2; ctx.stroke();
      ctx.strokeStyle='#f7ffff'; ctx.lineWidth=.9; ctx.stroke();
    }
    ctx.restore(); ctx.restore();
    return {side,left,top,scale};
  }

  function pointAt(view,x,y) {
    if (!view) return null;
    const u=(x-view.left)/view.scale, v=(y-view.top)/view.scale;
    let nearest=null, best=Infinity;
    for (const point of geometry(view.side)) {
      const d=Math.hypot(u-point.x,v-point.y);
      if (d<=point.radius+1 && d<best) { nearest=point; best=d; }
    }
    return nearest;
  }
  return {geometry,draw,pointAt};
})();
