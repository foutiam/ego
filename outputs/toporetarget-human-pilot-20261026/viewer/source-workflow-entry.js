/* Keep the original workbench; source tools can be embedded inside a node. */
(function(global){
  'use strict';
  function route(value){
    const url=new URL(value),sourcePage=url.pathname.endsWith('/source-workflow-v2.html');
    if(!sourcePage&&url.searchParams.get('workflow')!=='source')return null;
    if(sourcePage&&(url.searchParams.get('embed')==='node'||url.searchParams.get('view')==='standalone'))return null;
    const next=sourcePage?new URL('index.html',url):new URL(url.href);
    next.search=url.search;next.searchParams.delete('workflow');next.searchParams.delete('embed');
    const stages={'01':'input','02':'tracking','03':'skeleton','04':'source_physics','05':'retarget','06':'improve','07':'objects','08':'scene','09':'output',physics:'source_physics'};
    if(!sourcePage)Object.assign(stages,{'06':'objects','07':'scene','08':'improve'});
    const requested=url.searchParams.get('stage');next.searchParams.set('stage',stages[requested]||requested||'source_physics');return next.href;
  }
  if(typeof module!=='undefined'&&module.exports)module.exports={route};
  if(global.location){const destination=route(global.location.href);if(destination)global.location.replace(destination);}
  if(global.document){
    const bind=()=>{const entry=global.document.getElementById('sourceWorkflowEntry');if(entry){entry.textContent='04 · 原动作物理还原';entry.addEventListener('click',()=>{const current=new URL(global.location.href);current.searchParams.delete('workflow');current.searchParams.set('stage','source_physics');entry.href=current.href;});}};
    if(global.document.readyState==='loading')global.document.addEventListener('DOMContentLoaded',bind);else bind();
  }
})(typeof window!=='undefined'?window:globalThis);
