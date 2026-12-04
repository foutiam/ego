/* Small, obstacle-aware orthogonal routes for the workflow canvas. */
(function(global){
  'use strict';
  const EPS=1e-7;
  const finite=Number.isFinite;
  const same=(a,b)=>Math.abs(a[0]-b[0])<EPS&&Math.abs(a[1]-b[1])<EPS;

  function rectangles(values){
    const rows=Array.isArray(values)?values:Object.entries(values||{}).map(([id,row])=>({...row,id}));
    return rows.map(row=>{
      const x=Number(row.x??row.left),y=Number(row.y??row.top);
      const width=Number(row.width??Number(row.right)-x),height=Number(row.height??Number(row.bottom)-y);
      if(![x,y,width,height].every(finite)||width<=0||height<=0)throw new TypeError('Invalid workflow node rectangle');
      return {id:row.id,x,y,width,height};
    });
  }
  function coordinates(value){
    const point=Array.isArray(value)?[Number(value[0]),Number(value[1])]:[Number(value?.x),Number(value?.y)];
    if(!point.every(finite))throw new TypeError('Invalid workflow port coordinate');
    return point;
  }
  function side(value,rect,point,toward){
    if(['left','right','top','bottom'].includes(value?.side))return value.side;
    if(rect){
      const distances=[['left',Math.abs(point[0]-rect.x)],['right',Math.abs(point[0]-rect.x-rect.width)],['top',Math.abs(point[1]-rect.y)],['bottom',Math.abs(point[1]-rect.y-rect.height)]];
      distances.sort((a,b)=>a[1]-b[1]);return distances[0][0];
    }
    return Math.abs(toward[0]-point[0])>=Math.abs(toward[1]-point[1])?(toward[0]>=point[0]?'right':'left'):(toward[1]>=point[1]?'bottom':'top');
  }
  const vector={left:[-1,0],right:[1,0],top:[0,-1],bottom:[0,1]};
  const inside=(p,r)=>p[0]>r.left+EPS&&p[0]<r.right-EPS&&p[1]>r.top+EPS&&p[1]<r.bottom-EPS;
  function segmentClear(a,b,obstacles){
    if(Math.abs(a[0]-b[0])<EPS){
      const lo=Math.min(a[1],b[1]),hi=Math.max(a[1],b[1]);
      return !obstacles.some(r=>a[0]>r.left+EPS&&a[0]<r.right-EPS&&Math.max(lo,r.top)<Math.min(hi,r.bottom)-EPS);
    }
    if(Math.abs(a[1]-b[1])<EPS){
      const lo=Math.min(a[0],b[0]),hi=Math.max(a[0],b[0]);
      return !obstacles.some(r=>a[1]>r.top+EPS&&a[1]<r.bottom-EPS&&Math.max(lo,r.left)<Math.min(hi,r.right)-EPS);
    }
    return false;
  }
  function outward(point,direction,id,obstacles,length){
    let distance=length;
    for(const r of obstacles){
      if(r.id===id)continue;
      if(direction[0]&&point[1]>r.top+EPS&&point[1]<r.bottom-EPS){
        if(direction[0]>0&&r.right>point[0]+EPS)distance=Math.min(distance,Math.max(0,(r.left-point[0])/2));
        if(direction[0]<0&&r.left<point[0]-EPS)distance=Math.min(distance,Math.max(0,(point[0]-r.right)/2));
      }
      if(direction[1]&&point[0]>r.left+EPS&&point[0]<r.right-EPS){
        if(direction[1]>0&&r.bottom>point[1]+EPS)distance=Math.min(distance,Math.max(0,(r.top-point[1])/2));
        if(direction[1]<0&&r.top<point[1]-EPS)distance=Math.min(distance,Math.max(0,(point[1]-r.bottom)/2));
      }
    }
    return [point[0]+direction[0]*distance,point[1]+direction[1]*distance];
  }
  function simplify(points){
    const result=[];
    for(const point of points){
      if(result.length&&same(result.at(-1),point))continue;
      while(result.length>1){
        const a=result.at(-2),b=result.at(-1);
        if(Math.abs(a[0]-b[0])<EPS&&Math.abs(b[0]-point[0])<EPS||Math.abs(a[1]-b[1])<EPS&&Math.abs(b[1]-point[1])<EPS)result.pop();
        else break;
      }
      result.push(point);
    }
    return result;
  }
  function push(heap,value){
    heap.push(value);let i=heap.length-1;
    while(i){const parent=(i-1)>>1;if(heap[parent][0]<=value[0])break;heap[i]=heap[parent];i=parent;}heap[i]=value;
  }
  function pop(heap){
    const first=heap[0],last=heap.pop();if(!heap.length)return first;
    let i=0;while(2*i+1<heap.length){let child=2*i+1;if(child+1<heap.length&&heap[child+1][0]<heap[child][0])child++;if(heap[child][0]>=last[0])break;heap[i]=heap[child];i=child;}heap[i]=last;return first;
  }
  function search(start,end,obstacles,startAxis,endAxis,existing){
    const xs=[start[0],end[0]],ys=[start[1],end[1]];
    for(const r of obstacles){xs.push(r.left,r.right);ys.push(r.top,r.bottom);}
    for(const points of existing)for(let i=1;i<points.length;i++){
      const a=points[i-1],b=points[i];
      if(Math.abs(a[0]-b[0])<EPS)xs.push(a[0]-12,a[0]+12);
      if(Math.abs(a[1]-b[1])<EPS)ys.push(a[1]-12,a[1]+12);
    }
    xs.push(Math.min(...xs)-24,Math.max(...xs)+24);ys.push(Math.min(...ys)-24,Math.max(...ys)+24);
    const x=[...new Set(xs)].sort((a,b)=>a-b),y=[...new Set(ys)].sort((a,b)=>a-b),w=x.length,h=y.length;
    const index=(xi,yi)=>yi*w+xi,startNode=index(x.indexOf(start[0]),y.indexOf(start[1])),endNode=index(x.indexOf(end[0]),y.indexOf(end[1]));
    const allowed=Array.from({length:w*h},(_,i)=>!obstacles.some(r=>inside([x[i%w],y[Math.floor(i/w)]],r)));
    if(!allowed[startNode]||!allowed[endNode])return null;
    const states=w*h*3,distance=new Float64Array(states);distance.fill(Infinity);
    const previous=new Int32Array(states);previous.fill(-1);const heap=[],initial=startNode*3+startAxis;distance[initial]=0;push(heap,[0,initial]);
    let best=-1,bestCost=Infinity;
    while(heap.length){
      const [cost,state]=pop(heap);if(cost!==distance[state])continue;if(cost>bestCost)break;
      const node=Math.floor(state/3),axis=state%3;
      if(node===endNode){const total=cost+(axis&&axis!==endAxis?16:0);if(total<bestCost){best=state;bestCost=total;}continue;}
      const xi=node%w,yi=Math.floor(node/w),a=[x[xi],y[yi]];
      for(const [nx,ny,nextAxis]of [[xi+1,yi,1],[xi,yi+1,2],[xi-1,yi,1],[xi,yi-1,2]]){
        if(nx<0||nx>=w||ny<0||ny>=h)continue;const nextNode=index(nx,ny);if(!allowed[nextNode])continue;const b=[x[nx],y[ny]];
        if(!segmentClear(a,b,obstacles))continue;
        let overlap=0;
        for(const points of existing)for(let j=1;j<points.length;j++){
          const c=points[j-1],d=points[j];
          if(nextAxis===1&&Math.abs(c[1]-d[1])<EPS&&Math.abs(a[1]-c[1])<EPS)overlap+=Math.max(0,Math.min(Math.max(a[0],b[0]),Math.max(c[0],d[0]))-Math.max(Math.min(a[0],b[0]),Math.min(c[0],d[0])));
          if(nextAxis===2&&Math.abs(c[0]-d[0])<EPS&&Math.abs(a[0]-c[0])<EPS)overlap+=Math.max(0,Math.min(Math.max(a[1],b[1]),Math.max(c[1],d[1]))-Math.max(Math.min(a[1],b[1]),Math.min(c[1],d[1])));
        }
        const nextState=nextNode*3+nextAxis,nextCost=cost+Math.abs(a[0]-b[0])+Math.abs(a[1]-b[1])+(axis&&axis!==nextAxis?16:0)+overlap*3;
        if(nextCost+EPS<distance[nextState]){distance[nextState]=nextCost;previous[nextState]=state;push(heap,[nextCost,nextState]);}
      }
    }
    if(best<0)return null;const result=[];for(let state=best;state>=0;state=previous[state]){const node=Math.floor(state/3);result.push([x[node%w],y[Math.floor(node/w)]]);}return result.reverse();
  }
  function result(points,clearance){
    points=simplify(points);let label={x:points[0][0],y:points[0][1]},longest=-1;
    for(let i=1;i<points.length;i++){const a=points[i-1],b=points[i],length=Math.abs(a[0]-b[0])+Math.abs(a[1]-b[1]);if(length>longest){longest=length;label={x:(a[0]+b[0])/2,y:(a[1]+b[1])/2};}}
    const number=value=>String(Object.is(value,-0)?0:value),coord=p=>number(p[0])+' '+number(p[1]);
    let path='M '+coord(points[0]);
    for(let i=1;i<points.length-1;i++){
      const a=points[i-1],b=points[i],c=points[i+1],before=Math.hypot(b[0]-a[0],b[1]-a[1]),after=Math.hypot(c[0]-b[0],c[1]-b[1]);
      const radius=Math.min(6,clearance,before/2,after/2);
      if(radius<EPS){path+=' L '+coord(b);continue;}
      const entry=[b[0]+(a[0]-b[0])*radius/before,b[1]+(a[1]-b[1])*radius/before],exit=[b[0]+(c[0]-b[0])*radius/after,b[1]+(c[1]-b[1])*radius/after];
      path+=' L '+coord(entry)+' Q '+coord(b)+' '+coord(exit);
    }
    if(points.length>1)path+=' L '+coord(points.at(-1));
    return {path,points,label,blocked:false,clearance};
  }
  function route(options){
    const rows=rectangles(options.rects),start=coordinates(options.start),end=coordinates(options.end);
    const from=rows.find(r=>r.id===options.from),to=rows.find(r=>r.id===options.to);
    const startSide=side(options.start,from,start,end),endSide=side(options.end,to,end,start),sv=vector[startSide],ev=vector[endSide];
    if(same(start,end))return result([start,end],0);
    for(const clearance of [8,0]){
      const obstacles=rows.map(r=>({id:r.id,left:r.x-clearance,right:r.x+r.width+clearance,top:r.y-clearance,bottom:r.y+r.height+clearance}));
      const stub=clearance+12,a=outward(start,sv,options.from,obstacles,stub),b=outward(end,ev,options.to,obstacles,stub);
      if(!segmentClear(start,a,obstacles.filter(r=>r.id!==options.from))||!segmentClear(b,end,obstacles.filter(r=>r.id!==options.to)))continue;
      const existing=(options.existing||[]).filter(points=>Array.isArray(points)&&points.length>1);
      const path=search(a,b,obstacles,sv[0]?1:2,ev[0]?1:2,existing);if(path)return result([start,...path,end],clearance);
    }
    return {path:'',points:[],label:{x:(start[0]+end[0])/2,y:(start[1]+end[1])/2},blocked:true,reason:'No route is available between the selected ports'};
  }
  global.EgoWorkflowRouting={route};
  if(typeof module!=='undefined'&&module.exports)module.exports={route};
})(typeof window!=='undefined'?window:globalThis);
