/* Local Isaac scene selection, preview and strict cache identity. */
(function(global){
  'use strict';
  const schema='ego-isaac-native-scene-preview-v1';
  const cases=[['baseline','基准场景'],['near-left','近邻 · 左移'],['near-tilt','近邻 · 小倾角']];
  const validSeed=value=>Number.isInteger(value)&&value>=0&&value<=2147483647;
  const validCase=value=>cases.some(([id])=>id===value);
  function validate(selection){
    if(!['native_local','deployment'].includes(selection.sceneSet))return '当前只接通Isaac默认部署基准和局部场景；录制来源场景与随机100场景仍仅作配置预览。';
    if(selection.robot!=='fr3_sharpa_right'||selection.engine!=='isaac'||selection.retarget!=='robot_topo')return 'Isaac局部场景需要04选择FR3＋Sharpa功能重求解与Isaac后端。';
    if(selection.object!=='recorded')return '07 更改目标环境与初态；替换交互物体属于 06，当前局部场景只接受录制原物体。';
    if(selection.environment!=='normal')return '遮挡、黑暗和动态物体环境尚未接通本地场景执行。';
    if(selection.sceneSet==='native_local'&&!validCase(selection.scene))return '请选择已接通的基准、近邻左移或近邻小倾角场景。';
    if(!validSeed(selection.seed))return '场景种子必须是0至2147483647之间的整数。';
    if(selection.physics!=='R0')return '当前局部场景只接受R0位置PD物理回放。';
    return '';
  }
  function identity(record){
    const config=record.sceneConfig||{},selection=record.sceneSelection||{};
    return {sceneSet:record.sceneSet||selection.sceneSet||config.sceneSet,
      id:record.sceneId||record.sceneCase||selection.scene||config.caseId||config.sceneId,
      seed:record.sceneSeed??selection.seed??config.seed,
      hash:record.sceneConfigHash||config.sceneConfigHash||config.configHash};
  }
  function matches(record,selection){
    const actual=identity(record);
    if(selection.sceneSet==='native_local')return actual.id===selection.scene&&actual.seed===selection.seed&&typeof actual.hash==='string'&&actual.hash.length>0&&(!actual.sceneSet||actual.sceneSet==='native_local');
    if(!actual.sceneSet)return !actual.id&&actual.seed===undefined&&!actual.hash;
    return actual.sceneSet===selection.sceneSet&&actual.sceneSet!=='native_local'&&(!actual.id||actual.id==='baseline')&&(actual.seed===undefined||actual.seed===selection.seed);
  }
  function describe(selection,config){
    return {schema,numericContractSchema:'isaac-local-scene-contract-v1',sceneSet:selection.sceneSet,caseId:selection.sceneSet==='deployment'?'baseline':selection.scene,seed:selection.seed,robot:selection.robot,engine:selection.engine,
      solver:'R0',objectSelection:selection.object,environment:selection.environment,
      configuration:config||{initialState:'将由所选源初态解析',support:'将由所选场景解析真实支撑几何',goal:'将由所选来源轨迹和场景解析',camera:'将由所选场景相机配置解析'},actionAdaptationStatus:'not_run',trainingQualified:false,previewOnly:true,executed:false};
  }
  function render({host,selection,methods,catalog}){
    const make=(tag,text,cls)=>{const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(cls)node.className=cls;return node;};
    const matching=(methods||[]).filter(record=>matches(record,selection));
    const entries=Array.isArray(catalog)?catalog:catalog?.cases||[];
    const activeCase=selection.sceneSet==='deployment'?'baseline':selection.scene,parameter=entries.find(row=>row.id===activeCase);
    const card=make('article',undefined,'pipeline-output-card');card.appendChild(make('h3',selection.sceneSet==='deployment'?'默认部署 · R0':'Isaac本地场景 · '+(cases.find(([id])=>id===activeCase)?.[1]||activeCase)));
    if(selection.sceneSet==='deployment')card.appendChild(make('p','来源候选初态与标准桌面。实际配置见执行报告。','pipeline-deployment-baseline-note'));
    const config=make('details',undefined,'pipeline-result-details');
    config.appendChild(make('summary','场景参数'));
    config.appendChild(make('p','07 回放用于验证场景接口。动作适配由 08 完成。'));
    config.appendChild(make('p','种子用于复现与匹配缓存，场景几何固定。'));
    config.appendChild(make('p','动作适配未运行','pipeline-native-scene-adaptation'));
    config.appendChild(make('pre',JSON.stringify(describe(selection,parameter?.configuration||parameter?.sceneConfig),null,2),'pipeline-native-scene-config'));
    card.appendChild(config);
    const issue=validate(selection);if(issue)card.appendChild(make('p',issue,'pipeline-result-warning'));
    if(!matching.length)card.appendChild(make('p','当前配置暂无匹配回放。','pipeline-native-scene-status'));
    host.appendChild(card);
    for(const record of matching){
      const result=make('article',undefined,'pipeline-output-card');result.appendChild(make('h3','当前场景 · 已登记的真实物理执行'));
      result.appendChild(make('p',`场景 ${identity(record).id} · 种子 ${identity(record).seed} · 配置 ${identity(record).hash} · 执行 ${record.executionId||'未登记'}`,'pipeline-native-scene-status'));
      result.appendChild(make('p',(record.fullHorizon?'动力学回放完成':'完整性见报告')+'；'+(record.physicalPass===true?'物理任务通过':record.physicalPass===false?'物理任务未通过':'任务状态见报告')+'；仅为接口验证，动作适配未运行，尚未获动作训练资格。'));
      if(record.clean){const video=make('video');video.src=record.clean;video.controls=true;video.preload='metadata';video.playsInline=true;video.style.width='100%';video.style.maxHeight='70vh';result.appendChild(video);}
      else result.appendChild(make('p','实际执行已登记，但尚无预览视频。'));
      if(record.sceneConfig)result.appendChild(make('pre',JSON.stringify({executedSceneConfig:record.sceneConfig},null,2)));
      for(const file of record.artifacts||[]){const link=make('a',file.label);link.href=file.url;link.target='_blank';link.rel='noopener';result.appendChild(link);}
      host.appendChild(result);
    }
  }
  global.EgoNativeScene={schema,cases,validSeed,validCase,validate,identity,matches,describe,render};
  if(typeof module!=='undefined'&&module.exports)module.exports=global.EgoNativeScene;
})(typeof window!=='undefined'?window:globalThis);
