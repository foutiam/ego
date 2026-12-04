/* Keep each download bound to the exact media URL used by its video element. */
(function(global){
  'use strict';
  const doc=global.document,links=new WeakMap();
  function source(video){
    const value=video.getAttribute('src');
    if(!value)return null;
    try{
      const url=new URL(value,doc.baseURI);
      if(!['file:','http:','https:','blob:'].includes(url.protocol))return null;
      if(url.protocol==='blob:'&&video.dataset?.mediaType!=='video/mp4')return null;
      if(url.protocol!=='blob:'&&!/\.mp4$/i.test(url.pathname))return null;
      return url;
    }catch{return null;}
  }
  function attach(video){
    const url=source(video);let link=links.get(video);
    if(!link){
      link=doc.createElement('a');link.className='video-download';link.hidden=true;
      link.textContent=video.id==='sourceVideo0'||video.id==='sourceVideo1'?'下载双目预览 MP4':'下载 MP4';
      link.target='_blank';link.rel='noopener';
      video.insertAdjacentElement('afterend',link);links.set(video,link);
    }
    if(!url){link.hidden=true;link.removeAttribute('href');link.removeAttribute('download');return link;}
    if(link.href!==url.href)link.href=url.href;
    let base=url.protocol==='blob:'?'video.mp4':url.pathname.split('/').pop()||'video.mp4';
    try{base=decodeURIComponent(base);}catch{}
    const name=base.replace(/[<>:"/\\|?*\x00-\x1f]/g,'_');
    if(link.download!==name)link.download=name;
    link.title='保存此画面当前实际播放的 MP4；文件内容与来源保持一致';link.hidden=false;
    return link;
  }
  function refresh(){for(const video of doc.querySelectorAll('video'))attach(video);}
  const style=doc.createElement('style');style.textContent='.video-download{display:inline-block;margin:7px 12px;font-size:12px;color:#8ccce8}.video-download[hidden]{display:none!important}';
  (doc.head||doc.body).appendChild(style);
  global.ReviewVideoDownloads={attach,refresh};refresh();
  function watch(){
    refresh();
    if(global.MutationObserver&&doc.body){
      try{new global.MutationObserver(refresh).observe(doc.body,{subtree:true,childList:true,attributes:true,attributeFilter:['src']});}
      catch{/* Media events still refresh links on DOM bridges without observer support. */}
    }
  }
  if(doc.body)watch();else doc.addEventListener?.('DOMContentLoaded',watch,{once:true});
  doc.addEventListener?.('loadstart',refresh,true);
  doc.addEventListener?.('loadedmetadata',refresh,true);
})(window);
