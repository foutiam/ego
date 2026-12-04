/* Native capture-folder intake, inside recordingOptions. */
(() => {
  const path = $('pairedFolderPath');
  const result = $('pairedFolderStatus');
  const choose = $('pairedFolderChoose');
  const inspect = $('pairedFolderInspect');
  const start = $('pairedFolderStart');
  let plan = null, pending = false;

  function invalidate() {
    plan = null;
    start.disabled = true;
    result.textContent = '';
  }
  function busy(value) {
    pending = value;
    path.disabled = choose.disabled = inspect.disabled = value;
    start.disabled = value || !plan;
  }
  const time = epoch => new Date(epoch * 1000).toLocaleString('zh-CN', {hour12:false});
  path.addEventListener('input', invalidate);
  choose.onclick = async () => {
    busy(true);
    try {
      const {paths} = await post('/api/settings/choose-path', {field:'import_root', current:path.value});
      if (paths.length) {
        invalidate();
        path.value = paths[0];
      }
    } catch (error) { result.textContent = error.message; }
    finally { busy(false); }
  };
  inspect.onclick = async () => {
    invalidate();
    busy(true);
    try {
      plan = await post('/api/imports/paired/inspect', {path:path.value.trim()});
      result.textContent = [
        '浏览器 ' + plan.name + ' · ' + time(plan.browser_epoch_s) + ' · ' + plan.duration_s.toFixed(1) + ' 秒',
        '手套 ' + plan.hands.join(' / ') + (plan.exo ? ' · 含 EXO' : ''),
        'Seeker ' + plan.seeker + ' · ' + time(plan.seeker_epoch_s) + ' · ' + (plan.device_status === 'recovered' ? '异常恢复' : '正常关闭'),
        '两份素材将归入一条录制，跨设备对时在整理时核验。'
      ].join('\n');
    } catch (error) { result.textContent = error.message; }
    finally { busy(false); }
  };
  start.onclick = async () => {
    if (!plan || pending) return;
    busy(true);
    try {
      await post('/api/imports/paired', {path:path.value.trim(), expected:plan});
      result.textContent = '正在导入 ' + plan.name;
      await pollState();
    } catch (error) {
      result.textContent = error.message;
      busy(false);
    }
  };
  window.renderPairedImportJob = job => {
    if (job.label !== '导入浏览器手套和 Seeker') return;
    const id = job.session_id;
    if (plan && plan.session_id !== id) return;
    if (job.status === 'running') {
      busy(true);
      result.textContent = job.message;
      return;
    }
    if (pending || !result.textContent) {
      result.textContent = job.status === 'complete'
        ? (job.result?.reused ? '已核对现有录制' : '已导入一条录制') + ' · ' + id + (job.result?.qcMessage ? '\n' + job.result.qcMessage : '\n可进入 03 整理与验收')
        : job.message;
      busy(false);
      if (job.status === 'complete') {
        plan = null;
        start.disabled = true;
        loadSessions({afterChange:true}).catch(() => {});
        notifyEgoCaptureUpdated();
      }
    }
  };
})();
