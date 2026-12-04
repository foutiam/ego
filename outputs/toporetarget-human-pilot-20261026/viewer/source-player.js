/* Original-timestamp stereo display. No pose or image interpolation. */
(function(global){
  'use strict';
  function floorIndex(rows,value,column){let lo=0,hi=rows.length-1;while(lo<hi){const mid=Math.ceil((lo+hi)/2);if(Number(rows[mid][column])<=value)lo=mid;else hi=mid-1;}return lo;}
  function create({videos,onTime=()=>{},onStatus=()=>{},onEnd=()=>{}}){
    let record=null,enabled=true,playing=false,rate=1,serial=0,raf=null;
    const available=()=>Boolean(enabled&&record?.eyes?.length===2);
    function pause(){playing=false;for(const video of videos)video.pause?.();if(raf!==null)global.cancelAnimationFrame?.(raf);raf=null;}
    function notify(){
      if(!available())return;
      const mediaTime=Number(videos[0].currentTime||0),row=record.eyes[0].map[floorIndex(record.eyes[0].map,mediaTime,0)];
      onTime({time_s:row[1],mediaTime,frameIndex:floorIndex(record.eyes[0].map,mediaTime,0),record});
    }
    function align(force=false){
      if(!available())return;
      const left=record.eyes[0].map[0],right=record.eyes[1].map[0];
      const target=Math.max(0,Number(videos[0].currentTime||0)+(Number(left[2])-Number(right[2]))/1e9);
      if(videos[1].readyState>=1&&(force||Math.abs(videos[1].currentTime-target)>.07))videos[1].currentTime=target;
    }
    function tick(){if(!playing)return;align();notify();raf=global.requestAnimationFrame(tick);}
    function seekMedia(seconds){
      if(!available())return;
      const end=record.eyes[0].map.at(-1)[0];seconds=Math.max(0,Math.min(end,Number(seconds)||0));
      videos[0].pendingSeek=seconds;
      if(videos[0].readyState<1)return;
      videos[0].currentTime=seconds;align(true);notify();
    }
    function seekSource(seconds){if(!available())return;const rows=record.eyes[0].map;seekMedia(rows[floorIndex(rows,seconds,1)][0]);}
    function seekDevicePair(leftNs,rightNs){
      if(!available()||videos.some(v=>v.readyState<1)||![leftNs,rightNs].every(x=>Number.isFinite(Number(x))))return null;
      const target=[Number(leftNs),Number(rightNs)],picked=[];
      for(let eye=0;eye<2;eye++){
        const rows=record.eyes[eye].map;
        if(!Array.isArray(rows)||!rows.length)return null;
        const j=floorIndex(rows,target[eye],2),after=Math.min(rows.length-1,j+1);
        picked.push(Math.abs(Number(rows[j][2])-target[eye])<=Math.abs(Number(rows[after][2])-target[eye])?rows[j]:rows[after]);
      }
      for(let eye=0;eye<2;eye++)videos[eye].currentTime=Number(picked[eye][0])+0.000001;
      notify();
      return {leftDeviceGapMs:(Number(picked[0][2])-target[0])/1e6,rightDeviceGapMs:(Number(picked[1][2])-target[1])/1e6,
              stereoDeviceGapMs:Math.abs(Number(picked[0][2])-Number(picked[1][2]))/1e6};
    }
    function load(value,initialMedia=0){
      pause();const token=++serial;record=value?.status==='verified'?value:null;
      for(let eye=0;eye<2;eye++){
        const video=videos[eye];video.hidden=!available();video.removeAttribute('src');video.pendingSeek=Number.isFinite(initialMedia)?initialMedia:0;
        if(!record)continue;
        video.src=new URL(record.eyes[eye].url,global.document.baseURI).href;video.muted=true;video.playbackRate=rate;
        video.onloadedmetadata=()=>{if(token!==serial)return;if(eye===0)seekMedia(video.pendingSeek||0);else align(true);};
        video.onended=()=>{if(token!==serial||eye!==0)return;pause();notify();onEnd();};
        video.onerror=()=>{if(token!==serial)return;pause();onStatus('原始帧率视频无法读取，请检查缓存文件或浏览器H.264支持。');};
        video.load?.();
      }
      onStatus(record?`原始帧率 ${record.eyes[0].fps.toFixed(2)} FPS · 960×540显示预览 · 未补帧`:'此片段暂无原始帧率视频，保留抽帧画面。');
      if(available()&&videos[0].readyState>=1)seekMedia(videos[0].pendingSeek);
    }
    async function play(){
      if(!available())return false;
      const token=serial;
      if(videos[0].ended)seekMedia(0);
      align(true);playing=true;
      try{await Promise.all(videos.map(video=>video.play()));if(token!==serial)return false;if(playing)tick();return playing;}
      catch{if(token!==serial)return false;pause();onStatus('视频尚未开始播放，请再次点击播放。');onEnd();return false;}
    }
    return {load,play,pause,seekSource,seekMedia,seekDevicePair,available,
      setEnabled(value){pause();enabled=Boolean(value);for(const video of videos)video.hidden=!available();if(available())notify();},
      setRate(value){rate=Number(value)||1;for(const video of videos)video.playbackRate=rate;},
      getRecord:()=>record,getTime:()=>record?record.eyes[0].map[floorIndex(record.eyes[0].map,Number(videos[0].currentTime||0),0)][1]:null};
  }
  global.ReviewSourcePlayer={create,floorIndex};
})(window);
