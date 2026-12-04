/* Shared node/method declarations. Registration never submits a job. */
(function(global){
  'use strict';
  let catalog=null;
  const channels=[['published','已发布'],['testing','测试中']];
  function methods(node){return Object.entries(catalog?.nodes[node]?.methods||{});}
  // A retired method id listed in a target row's aliases resolves to that target (never listed separately).
  function canonical(node,id){const rows=catalog?.nodes[node]?.methods||{};if(typeof id!=='string'||Object.hasOwn(rows,id))return id;
    const hit=Object.entries(rows).find(([,row])=>(row.aliases||[]).some(a=>a&&a.id===id));return hit?hit[0]:id;}
  function entry(node,id){return catalog?.nodes[node]?.methods?.[canonical(node,id)];}
  // null for an id the registry does not list (2026-11-30: unregistered methods are not offered on registered segments).
  function channel(node,id){return entry(node,id)?.channel||null;}
  // hidden: kept registered (old results stay readable) but not offered in method lists.
  function hidden(id){return Object.values(catalog?.nodes||{}).some(spec=>spec.methods?.[id]?.hidden===true);}
  function portLabels(keys){return (keys||[]).map(k=>catalog?.ports[k]||k).join('、');}
  function metadata(node,id){
    const row=entry(node,id);
    if(!row)return '';
    return [row.note,row.inputs?.length?'输入 · '+portLabels(row.inputs):'',row.outputs?.length?'输出 · '+portLabels(row.outputs):''].filter(Boolean).join(' ｜ ');
  }
  function appendResult(host,row,snapshot){
    // A test may register before it has a result, renderer or compute adapter.
    const result=row.results?.find(r=>snapshot?.clip&&snapshot.sourceBundle&&
      r.clip===snapshot.clip&&r.sourceBundle===snapshot.sourceBundle&&r.targetRevision===(snapshot.targetRevision||'default'));
    if(!result)return;
    const body=document.createElement('div');body.className='method-test-result';
    if(typeof result.summary==='string')body.textContent=result.summary;
    for(const ref of result.artifacts||[]){
      if(typeof ref.url!=='string'||!ref.label)continue;
      const url=new URL(ref.url,document.baseURI);
      if(url.origin!==location.origin||!['http:','https:'].includes(url.protocol))continue;
      const link=document.createElement('a');link.href=url.href;link.textContent=ref.label;
      body.appendChild(link);
    }
    if(body.textContent)host.appendChild(body);
  }
  // Method panel role (2026-11-30, any node; same rule as workflow_method_registry.kind()): "selectable" (default:
  // one of several algorithms for the same output, a comparison toggle), "prerequisite" (computed for every segment and
  // read downstream: a dependency chain with result status only, ordered by layerOrder, smaller first) or "legacy" (one
  // folded group, still toggleable). evidence / prior / baseline (02) are selectable; an untagged 02 row with layer
  // perception / support is a prerequisite.
  const ROLES=['selectable','prerequisite','legacy','evidence','prior','baseline'];
  function kind(node,row){
    if(!row)return 'selectable';
    if(row.role==='prerequisite'||row.role==='legacy')return row.role;
    if(row.role==null&&node==='tracking'&&['perception','support'].includes(row.layer))return 'prerequisite';
    return 'selectable';
  }
  // The prerequisite rows of a node in panel order: layerOrder (smaller first; none -> last), then registration order.
  function layers(node){
    return methods(node).map((m,i)=>[m,i]).filter(([[,row]])=>kind(node,row)==='prerequisite')
      .sort(([[,a],i],[[,b],j])=>(a.layerOrder??1e9)-(b.layerOrder??1e9)||i-j).map(([m])=>m);
  }
  // Is this id a prerequisite on any node (prerequisites are never comparison toggles)?
  function isPrerequisite(id){return Object.entries(catalog?.nodes||{}).some(([node,spec])=>Object.hasOwn(spec?.methods||{},id)&&kind(node,spec.methods[id])==='prerequisite');}
  // The node's segment defaults (segmentDefaults[node] values, e.g. 03 human_emf_tip_ik).
  function defaults(node){return Object.entries(catalog?.segmentDefaults?.[node]||{}).filter(([k,v])=>k!=='note'&&typeof v==='string').map(([,v])=>v);}
  // Same rules as scripts/workflow_method_registry.py validate(); every problem is listed.
  const MODES=['compute','derived','auxiliary','recorded','configure','export','display'];
  function validate(data){
    if(data?.version!==1||!data.nodes||!data.ports)throw Error('方法登记格式不匹配');
    const problems=[],owner={},pointers={};
    // segmentDefaults: {node: {selection key: method}} - the page default on registered seg- segments.
    for(const [node,choice] of Object.entries(data.segmentDefaults||{})){
      if(!data.nodes[node]||!choice||typeof choice!=='object'){problems.push('segmentDefaults: 未知节点 '+node+' 或格式不对');continue;}
      for(const [key,method] of Object.entries(choice))if(key!=='note'&&!Object.hasOwn(data.nodes[node].methods||{},method))problems.push('segmentDefaults: '+node+'.'+key+' 引用了节点里没有的方法 '+method);
    }
    // 01 -> 03 -> 02 -> 04 (same rule as workflow_method_registry.upstream_order_problems): 03 is upstream of 02 / 04.
    {
      const chain=['input','skeleton','tracking','source_physics'],number={input:'01',tracking:'02',skeleton:'03',source_physics:'04'};
      const order=Object.keys(data.nodes).filter(n=>chain.includes(n)),want=chain.filter(n=>Object.hasOwn(data.nodes,n));
      if(order.join()!==want.join())problems.push('节点顺序必须是 01 → 03 → 02 → 04（input、skeleton、tracking、source_physics），现在是 '+order.map(n=>number[n]).join(' → '));
      const later=new Set(['tracking','source_physics']),laterMethods=new Set([...later].flatMap(n=>Object.keys(data.nodes[n]?.methods||{})));
      for(const [method,row] of Object.entries(data.nodes.skeleton?.methods||{})){
        if(!row||typeof row!=='object')continue;
        const bad=(row.consumes||[]).filter(c=>typeof c==='string'&&(['02','04'].includes(c.split(':')[0])||laterMethods.has(c.split(':').slice(-1)[0].split('/')[0])))
          .concat((row.segRequires||[]).filter(r=>r&&later.has(r.node)).map(r=>'segRequires '+r.node+'/'+r.method));
        if(bad.length)problems.push('skeleton / '+method+': 03 是上游，不能读 02 / 04 的结果：'+bad.join('、'));
      }
    }
    for(const [node,spec] of Object.entries(data.nodes)){
      for(const key of ['inputs','outputs'])if(!Array.isArray(spec[key])||spec[key].some(p=>!Object.hasOwn(data.ports,String(p).split('.')[0])))problems.push(node+': '+key+' 含未登记端口');
      for(const [id,row] of Object.entries(spec.methods||{})){
        const where=node+' / '+id;
        if(owner[id])problems.push(where+': 方法 id 与 '+owner[id]+' 重复');owner[id]=node;
        if(!row.label||!channels.some(([key])=>key===row.channel)||!MODES.includes(row.mode))problems.push(where+': label / channel / mode 无效');
        if(!['inputs','optionalInputs','outputs'].every(k=>Array.isArray(row[k]||[])&&(row[k]||[]).every(port=>((spec[k==='optionalInputs'?'inputs':k]||[]).includes(port)||(spec[k==='optionalInputs'?'inputs':k]||[]).includes(String(port).split('.')[0]))&&Object.hasOwn(data.ports,String(port).split('.')[0]))))
          problems.push(where+': 端口不属于本节点');
        for(const flag of ['legacy','hidden','static'])if(flag in row&&typeof row[flag]!=='boolean')problems.push(where+': '+flag+' 必须是 true/false');
        if('outputHz' in row&&row.outputHz!==30&&!(row.outputHz===null&&row.static))problems.push(where+': outputHz 只能是 30（静态产物写 null 并标 static）');
        for(const key of ['pointer','segPointer']){
          const name=row[key];if(name==null)continue;
          if(typeof name!=='string'||!/^manifest-[A-Za-z0-9_.-]+\.json$/.test(name))problems.push(where+': '+key+' 不是 manifest-*.json');
          else if((pointers[name]??=id)!==id)problems.push(where+': '+key+' '+name+' 与 '+pointers[name]+' 重复');
        }
        if(row.outputHz===30&&!row.legacy&&!(row.segPointer||row.pointer))problems.push(where+': 30 Hz 方法缺少结果指针');
        if(row.hidden&&row.channel==='published'&&!row.legacy)problems.push(where+': 已发布的现行方法不能隐藏');
        if('segRunner' in row&&({run_segment:'tracking',hand03_segment:'skeleton'})[row.segRunner]!==node)problems.push(where+': segRunner '+row.segRunner+' 不执行 '+node+' 节点');
        if('ramGb' in row&&!(typeof row.ramGb==='number'&&Number.isFinite(row.ramGb)&&row.ramGb>0))problems.push(where+': ramGb 必须是正数（一行任务的峰值内存 GB）');
        if('commitGb' in row&&!(typeof row.commitGb==='number'&&Number.isFinite(row.commitGb)&&row.commitGb>0))problems.push(where+': commitGb 必须是正数（一行任务的峰值提交内存 GB）');
        if('maxConcurrent' in row&&!(Number.isInteger(row.maxConcurrent)&&row.maxConcurrent>=1))problems.push(where+': maxConcurrent 必须是 ≥1 的整数（同时运行的批次组上限）');
        if('rampS' in row&&!(typeof row.rampS==='number'&&Number.isFinite(row.rampS)&&row.rampS>0&&row.rampS<=3600))problems.push(where+': rampS 必须是 0–3600 的正数（内存租约的加载预扣秒数）');
        if('role' in row&&!ROLES.includes(row.role))problems.push(where+': role 只能是 '+ROLES.join(' / '));
        // Optional deprecation of a field during a compatibility period: {field, replacedBy, until, note?}; the method stays selectable.
        if('deprecation' in row){const d=row.deprecation;const ok=d&&typeof d==='object'&&!Array.isArray(d)&&['field','replacedBy','until'].every(k=>typeof d[k]==='string'&&d[k].trim())&&Object.keys(d).every(k=>['field','replacedBy','until','note'].includes(k))&&(!('note' in d)||typeof d.note==='string');if(!ok)problems.push(where+': deprecation 需要 field / replacedBy / until（可选 note）');}
        // 02 layer fields (display only; dispatch follows segRunner / segDependsOn): tracking node only. 03 may declare
        // consumes / produces; layerOrder (panel order of a prerequisite row) is allowed on any node (2026-11-30).
        const layered=['layer','consumes','produces'].filter(k=>k in row&&!(node==='skeleton'&&['consumes','produces'].includes(k)));
        if(layered.length&&node!=='tracking')problems.push(where+': '+layered.join('、')+' 只用于 02（tracking）节点');
        if('layer' in row&&!['perception','support','tracking'].includes(row.layer))problems.push(where+': layer 只能是 perception / support / tracking');
        if('layerOrder' in row&&!(Number.isInteger(row.layerOrder)&&row.layerOrder>=1))problems.push(where+': layerOrder 必须是正整数（从 1 开始，越小越靠上）');
        for(const key of ['consumes','produces'])if(key in row&&!(Array.isArray(row[key])&&row[key].every(x=>typeof x==='string'&&x)))problems.push(where+': '+key+' 必须是非空字符串列表');
        const missing=(row.segDependsOn||[]).filter(m=>!Object.hasOwn(spec.methods,m));
        if(missing.length)problems.push(where+': segDependsOn 引用了本节点没有的方法 '+missing.join('、'));
        // segRequires [{node, method, port}]: another node's segment result this method needs first (planner: needs_input).
        if('segRequires' in row){
          const reqs=row.segRequires;
          if(!Array.isArray(reqs)||!reqs.length)problems.push(where+': segRequires 必须是非空列表 [{node, method, port}]');
          else for(const req of reqs){
            const keys=req&&typeof req==='object'&&!Array.isArray(req)?Object.keys(req).sort().join():'';
            if(keys!=='method,node,port'||!['node','method','port'].every(k=>typeof req[k]==='string'&&req[k])){problems.push(where+': segRequires 每项只能是 {node, method, port}');continue;}
            if(req.node===node||!Object.hasOwn(data.nodes||{},req.node)){problems.push(where+': segRequires 的节点 '+req.node+' 必须是另一个已登记节点');continue;}
            const other=data.nodes[req.node]?.methods?.[req.method];
            if(!other||typeof other!=='object'){problems.push(where+': segRequires 引用了 '+req.node+' 节点没有的方法 '+req.method);continue;}
            if(!(other.outputs||[]).includes(req.port))problems.push(where+': '+req.node+' / '+req.method+' 不输出端口 '+req.port);
            if(!other.segRunner||!(other.segPointer||other.pointer))problems.push(where+': '+req.node+' / '+req.method+' 不在登记片段上运行或没有结果指针');
          }
        }
      }
    }
    // aliases [{id, pointer, until, note?}] on a target row (same rules as workflow_method_registry.alias_problems)
    const aliasSeen={};
    for(const [node,spec] of Object.entries(data.nodes||{}))for(const [id,row] of Object.entries(spec?.methods||{})){
      if(!row||!('aliases' in row))continue;const where=node+' / '+id;
      if(!Array.isArray(row.aliases)||!row.aliases.length){problems.push(where+': aliases 必须是非空列表');continue;}
      for(const a of row.aliases){
        const ok=a&&typeof a==='object'&&['id','pointer','until'].every(k=>typeof a[k]==='string'&&a[k].trim())&&Object.keys(a).every(k=>['id','pointer','until','note'].includes(k))&&(!('note' in a)||typeof a.note==='string');
        if(!ok){problems.push(where+': alias 需要 id / pointer / until（可选 note）');continue;}
        if(owner[a.id])problems.push(where+': alias '+a.id+' 与 '+owner[a.id]+' 的现有方法 id 冲突');
        if(aliasSeen[a.id])problems.push(where+': alias '+a.id+' 已是 '+aliasSeen[a.id]+' 的别名');aliasSeen[a.id]=where;
        if(!/^manifest-[A-Za-z0-9_.-]+\.json$/.test(a.pointer))problems.push(where+': alias '+a.id+' 的 pointer 不是 manifest-*.json');
        else if(pointers[a.pointer])problems.push(where+': alias '+a.id+' 的 pointer 仍是 '+pointers[a.pointer]+' 的现行指针');
      }
    }
    if(problems.length)throw Error('方法登记校验未通过：'+problems.join('；'));
    return data;
  }
  const script=document.currentScript;
  // workflow-methods.json is the index (version, ports, node -> file); each node's methods live in its own file.
  async function readJson(url){const r=await fetch(url,{cache:'no-cache'});if(!r.ok)throw Error('方法清单读取失败');return r.json();}
  // The page server merges the registry with the testing methods discovered under workflow-methods/testing
  // (each format-checked; a failing file is left out and reported). Without that server: the registered files only.
  let testing={discovered:[],rejected:[]},rejectedNodes=[];
  async function load(){
    try{
      const merged=await readJson(new URL('/api/workflow/method-registry',location.href));
      testing=merged.testing||testing;rejectedNodes=merged.rejectedNodes||[];
      for(const row of testing.rejected||[])console.warn('测试方法未通过格式校验：'+row.file+' · '+row.problem);
      for(const row of merged.rejectedNodes||[])console.warn('节点文件未通过校验，已退回上一版：'+row.file+' · '+row.problem);
      return merged;
    }catch{/* static hosting: read the registered files directly */}
    const indexUrl=new URL('workflow-methods.json',script.src),index=await readJson(indexUrl),nodes={};
    await Promise.all(Object.entries(index.nodes||{}).map(async([node,spec])=>{
      if(typeof spec!=='string'){nodes[node]=spec;return;}
      const {node:named,...body}=await readJson(new URL(spec,indexUrl));
      if(named!==undefined&&named!==node)throw Error(node+' 的方法清单文件不匹配');
      nodes[node]=body;
    }));
    return {...index,nodes:Object.fromEntries(Object.keys(index.nodes||{}).map(node=>[node,nodes[node]]))};
  }
  const ready=load()
    .then(value=>{catalog=validate(value);global.dispatchEvent(new Event('ego-methods-ready'));return true;})
    .catch(error=>{console.warn(error.message);return false;});
  global.EgoWorkflowMethods={channels,methods,entry,canonical,channel,hidden,metadata,appendResult,ready,kind,prerequisites:layers,isPrerequisite,defaults,get catalog(){return catalog;},get testing(){return testing;},get rejectedNodes(){return rejectedNodes;}};
})(window);
