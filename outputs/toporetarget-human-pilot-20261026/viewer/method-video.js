/* Export every saved method frame with an explicit presentation timestamp. */
(function(){
  'use strict';
  const id=hex=>Uint8Array.from(hex.match(/../g),pair=>parseInt(pair,16));
  const number=value=>{
    const bytes=[];
    do{bytes.unshift(value%256);value=Math.floor(value/256);}while(value);
    return Uint8Array.from(bytes);
  };
  function size(value){
    let length=1;
    while(value>=2**(7*length)-1)length++;
    const bytes=new Uint8Array(length);
    for(let i=length-1;i>=0;i--){bytes[i]=value%256;value=Math.floor(value/256);}
    bytes[0]|=1<<(8-length);
    return bytes;
  }
  const element=(key,...parts)=>{
    const length=parts.reduce((sum,part)=>sum+(part.size??part.byteLength),0);
    return new Blob([id(key),size(length),...parts]);
  };
  const uint=(key,value)=>element(key,number(value));
  const text=(key,value)=>element(key,new TextEncoder().encode(value));
  function webm(frames,fps,width,height){
    const header=element('1a45dfa3',uint('4286',1),uint('42f7',1),uint('42f2',4),uint('42f3',8),
      text('4282','webm'),uint('4287',2),uint('4285',2));
    const duration=new Uint8Array(8);
    new DataView(duration.buffer).setFloat64(0,frames.length*1000/fps);
    const info=element('1549a966',uint('2ad7b1',1000000),element('4489',duration),
      text('4d80','Ego Review'),text('5741','Ego Review'));
    const tracks=element('1654ae6b',element('ae',uint('d7',1),uint('73c5',1),uint('83',1),text('86','V_VP8'),
      uint('23e383',Math.round(1e9/fps)),element('e0',uint('b0',width),uint('ba',height))));
    const clusters=[];
    let cluster=[];
    let start=0;
    for(const frame of frames){
      const time=Math.round(frame.timestamp/1000);
      if(!cluster.length||frame.key){
        if(cluster.length)clusters.push(element('1f43b675',...cluster));
        start=time;cluster=[uint('e7',start)];
      }
      const relative=time-start;
      cluster.push(element('a3',Uint8Array.of(0x81,relative>>8,relative&0xff,frame.key?0x80:0),frame.data));
    }
    if(cluster.length)clusters.push(element('1f43b675',...cluster));
    return new Blob([header,element('18538067',info,tracks,...clusters)],{type:'video/webm'});
  }
  async function download({name,fps,frames,progress}){
    if(typeof VideoEncoder!=='function'||typeof VideoFrame!=='function'){
      throw new Error('当前浏览器不支持逐帧视频导出，请使用 Chrome 或 Edge。');
    }
    if(!frames.length||!Number.isFinite(fps)||fps<=0)throw new Error('当前方法没有可导出的视频结果。');
    const canvas=document.createElement('canvas');
    canvas.width=960;canvas.height=540;
    const ctx=canvas.getContext('2d');
    const config={codec:'vp8',width:canvas.width,height:canvas.height,framerate:fps,
      bitrate:3500000,latencyMode:'quality'};
    if(!(await VideoEncoder.isConfigSupported(config)).supported){
      throw new Error('当前浏览器不支持 WebM 视频编码，请使用 Chrome 或 Edge。');
    }
    const chunks=[];
    let encoderError;
    const encoder=new VideoEncoder({
      output(chunk){
        const data=new Uint8Array(chunk.byteLength);
        chunk.copyTo(data);
        chunks.push({timestamp:chunk.timestamp,key:chunk.type==='key',data});
      },
      error(error){encoderError=error;}
    });
    const batchSize=8,keyFrameInterval=Math.max(1,Math.round(fps*2));
    try{
      encoder.configure(config);
      let pending=Promise.all(frames.slice(0,batchSize).map(frame=>frame.prepare()));
      for(let first=0;first<frames.length;first+=batchSize){
        const ready=await pending;
        const next=first+ready.length;
        pending=Promise.all(frames.slice(next,next+batchSize).map(frame=>frame.prepare()));
        for(let i=first;i<next;i++){
          frames[i].draw(ctx,ready[i-first]);
          const timestamp=Math.round(i*1e6/fps),duration=Math.round((i+1)*1e6/fps)-timestamp;
          const frame=new VideoFrame(canvas,{timestamp,duration});
          try{encoder.encode(frame,{keyFrame:i%keyFrameInterval===0});}
          finally{frame.close();}
        }
        await encoder.flush();
        progress(next,frames.length);
      }
      if(encoderError)throw encoderError;
    }catch(error){
      throw new Error('视频编码失败，请重试。',{cause:encoderError||error});
    }finally{
      if(encoder.state!=='closed')encoder.close();
    }
    if(chunks.length!==frames.length||chunks.some((chunk,i)=>chunk.timestamp!==Math.round(i*1e6/fps))){
      throw new Error('视频帧数或时序不完整，请重试。');
    }
    const url=URL.createObjectURL(webm(chunks,fps,canvas.width,canvas.height));
    const link=document.createElement('a');
    link.href=url;link.download=name+'.webm';
    document.body.append(link);link.click();link.remove();
    setTimeout(()=>URL.revokeObjectURL(url),60000);
    return 'WebM';
  }
  window.ReviewMethodVideo={download};
})();
