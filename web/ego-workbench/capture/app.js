/* Ego workbench capture frontend. Polls /api/state, renders device, touch,
   link stats, calibration status, review/export/loader-check actions. */
'use strict';
const $ = (id) => document.getElementById(id);
const captureQuery = new URLSearchParams(location.search);
if (captureQuery.get('layout') === 'workspace' && window.parent !== window) {
  document.documentElement.classList.add('capture-embedded');
}
const capturePath = (path) => path.startsWith('/') ? '/ego-capture' + path : path;
let requestedReviewSession = captureQuery.get('session');

function notifyEgoCaptureUpdated() {
  if (window.parent !== window) {
    window.parent.postMessage({ type: 'ego-capture-session-updated' }, location.origin);
  }
}
let TOKEN = '';
let state = null;
let sessions = [];
let reviewFrames = [], reviewStereoCache = null;
let reviewExoViews = [], reviewExoKey = '';
let reviewTaskRange = null, reviewActiveRanges = [], reviewOperatorMarks = [];
let reviewHasAutomatic = false;
let reviewQuality = null;   // the selected session's QC block (contact candidates live here)
let reviewSessionId = '';
let reviewPlaying = false;
let reviewTimer = null, reviewSeekTimer = null;
let reviewFrameIndex = -1;
let reviewPairGeneration = 0, reviewPlayRun = 0;
let reviewSegments = [], pendingReviewSegment = null, selectedReviewRange = null;
let reviewSetup = null, savedSetups = [], policyRequest = 0;
let qcSyncRows = [];
let qualitySessionId = '', qualityLoadGeneration = 0, intakeGeneration = 0, intakeStatus = null;
let reviewDuration = 0, reviewTimeS = null, reviewFrameTimeS = null;
let selectedSessionId = '';
let pressureGeneration = 0, pressureTimer, pressureController, latestPressure;
function paintRecordedPressure(sample, text = '当前时刻附近没有手套原始帧。') {
  window.renderRecordedHand?.(sample);
  const canvas = $('recordedPressure'), ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!sample?.grid) {
    $('recordedPressureTime').textContent = sample?.gloveStatus || text;
    return;
  }
  const cell = canvas.width / 20;
  for (const [row, values] of sample.grid.entries()) {
    for (const [column, count] of values.entries()) {
      const fraction = count / 255;
      ctx.fillStyle = 'hsl(' + (184 - 151 * fraction) + ' 72% ' + (15 + 44 * fraction) + '%)';
      ctx.fillRect(column * cell, row * cell, cell - 1, cell - 1);
    }
  }
  $('recordedPressureTime').textContent = sample.timeS.toFixed(3) + ' s · '
    + (sample.timingApplied ? '校准后时间差 ' : '接收时间差 ')
    + sample.deltaMs.toFixed(1) + ' ms · 原始 count 0–255';
}
function queueRecordedPressure(time, text) {
  const id = reviewSessionId;
  if (time == null || !id) {
    pressureGeneration++;
    latestPressure = null;
    clearTimeout(pressureTimer);
    pressureTimer = null;
    pressureController?.abort();
    paintRecordedPressure(null, text);
    return;
  }
  latestPressure = {id, time, hand:$('recordedPressureHand').value};
  if (pressureTimer) return;
  pressureTimer = setTimeout(async () => {
    pressureTimer = null;
    const generation = ++pressureGeneration;
    const {id, time, hand} = latestPressure;
    pressureController?.abort();
    pressureController = new AbortController();
    try {
      const result = await api('/api/recorded-tactile?' + new URLSearchParams({id, time, hand}),
                               {signal:pressureController.signal});
      if (generation === pressureGeneration && result.sessionId === id && id === reviewSessionId &&
          $('recordedPressureHand').value === hand && reviewGloveOpen()) paintRecordedPressure(result.sample);
    } catch (error) {
      if (generation === pressureGeneration) paintRecordedPressure(null, error.message);
    }
  }, 85);
}
$('recordedPressureHand').onchange = () => {
  paintRecordedPressure(null, '正在读取手套数据…');
  queueRecordedPressure(reviewTimeS);
};

let importPolling = false, lastImportPoll = 0;
async function loadImports() {
  if (importPolling || $('importPanel').hidden || !$('directory').classList.contains('active')) return;
  importPolling = true;
  lastImportPoll = Date.now();
  try {
    const {directory, sessions: rows} = await api('/api/imports');
    setCopyableText('captureInboxPath', directory);
    const pending = rows.filter(row => !row.error);
    const incomplete = rows.filter(row => row.error && !row.error.includes('已有此录制编号'));
    const status = pending.length ? pending.length + ' 条待自动导入'
      : incomplete.length ? incomplete[0].id + ' · ' + incomplete[0].error
      : '正在监测导入目录。';
    $('captureImportStatus').textContent = status;
  } catch (error) {
    $('captureImportStatus').textContent = '导入目录读取失败 · ' + error.message;
  } finally {
    importPolling = false;
  }
}
function setupDescription(setup) {
  const hs = setup?.head_stereo;
  return setup ? [
    hs && !hs.error ? '双目使用工位标定 v' + hs.version
      : setup.camera_reported ? '有设备上报的相机参数' : '无设备上报的相机参数',
    setup.touch_baseline ? '有录制时的触觉基线' : '无录制时的触觉基线',
    hs && !hs.error ? '双目标定已留出验证'
      : setup.stereo_independently_verified ? '双目标定已有独立验证' : '双目标定未独立验证'
  ].join(' · ') : '该录制缺少随录标定。';
}
// 2026-11-30: the head-stereo binding (head_stereo_profiles, what 01 reads through effective_calibration) wins over
// the device values in calibration.json; unbound recordings keep the device-reported rows.
// 2026-11-30: the glove clock 01 delivers (glove-clock-station.json via glove_clock): touch on the glove receipt clock
// with the station glove-vs-image offset, SDK hand shape on bridge_timestamp_sec minus the station filter lag.
function renderGloveClock(clock) {
  const index = qcSyncRows.findIndex(([label]) => label === '手套时间');
  if (index < 0) return;
  if (clock.scope === 'recording' && clock.description) {
    qcSyncRows[index] = ['手套时间', clock.description];
    renderFacts('qcSyncFacts', qcSyncRows);
    return;
  }
  if (/没有可用|待整理/.test(qcSyncRows[index][1])) return;
  const ms = value => Number.isFinite(value) ? (value > 0 ? '+' : '') + value + ' ms' : '—';
  const pending = value => value ? '已确认' : '待确认';
  qcSyncRows[index] = ['手套时间', clock.error ? '工位手套时钟读取失败 · ' + clock.error : [
    '触觉按电脑接收时间，' + (clock.touchStatus === 'measured_negligible' ? '工位实测相对画面无稳定偏差' : '工位偏差 ' + ms(clock.touchOffsetMs))
      + (Number.isFinite(clock.touchSigmaMs) ? '（±' + clock.touchSigmaMs + ' ms）' : '') + '，' + pending(clock.touchValidated),
    'SDK 手形按 bridge 时间戳减工位滤波延迟 ' + ms(clock.sdkOffsetMs)
      + (Number.isFinite(clock.recordingLagMs) ? '（本录制实测 ' + clock.recordingLagMs + ' ms）' : '') + '，' + pending(clock.sdkValidated)
  ].join(' · ')];
  renderFacts('qcSyncFacts', qcSyncRows);
}
// 2026-12-01: 「可修改参数」 -- per-recording square / board height / post-hoc time offset (accept or reject), kept as a
// draft and applied together with 重新整理 (POST /api/session/parameters). In-page confirmation only.
let qcParams = null, qcParamDraft = {}, qcParamSession = null;
const PARAM_LABEL = {squareMm:'ChArUco 格长', boardAboveTableMm:'板面高出桌面', acceptPostHoc:'事后视触时间差',
  overrideMs:'手动视触时间差', tapProfileVersion:'视触对时标定版本', timingProfileVersion:'手套时间档案版本', useRecordingTaps:'采用本录制的点按'};
const MODEL_SOURCE = {recording_calibration:'录制时视触校准', post_hoc:'事后视触校准', station_default:'工位默认（待确认）',
  tap_clock_profile:'工位对时标定', manual_override:'手动指定', recording_taps:'本录制的点按'};
function paramShow(key, value) {
  if (key === 'acceptPostHoc') return value ? '接受' : '不接受';
  if (key === 'useRecordingTaps') return value ? '是' : '否';
  if (key === 'tapProfileVersion' || key === 'timingProfileVersion') return value ? 'v' + value : '—';
  if (key === 'overrideMs') return value === null || value === undefined ? '不指定' : value + ' ms';
  return Number.isFinite(value) ? value + ' mm' : '—';
}
function paramCurrent(key) {
  const tm = qcParams?.timeModel || {};
  if (key === 'acceptPostHoc') return tm.acceptPostHoc !== false;
  if (key === 'overrideMs') return tm.overrideMs ?? null;
  if (key === 'useRecordingTaps') return Boolean(tm.useRecordingTaps);
  if (key === 'tapProfileVersion') return tm.tapClockProfile?.version ?? null;
  if (key === 'timingProfileVersion') return qcParams?.timingProfile ?? null;
  return qcParams?.[key];
}
function renderParameters(params, id) {
  qcParams = params || null; qcParamSession = id; qcParamDraft = {};
  $('qcParamConfirm').hidden = true;
  const root = $('qcParamFields');
  if (!params) { root.replaceChildren(); $('qcParamStatus').textContent = ''; renderParamDiff(); return; }
  const field = (label, control, note) => {
    const row = document.createElement('label'); row.className = 'qc-param-row';
    const name = document.createElement('span'); name.textContent = label;
    row.append(name, control);
    if (note) { const n = document.createElement('small'); n.className = 'muted'; n.textContent = note; row.append(n); }
    return row;
  };
  const number = (key, value, step, disabled) => {
    const input = document.createElement('input'); input.type = 'number'; input.step = step; input.min = 0;
    input.max = key === 'squareMm' ? 100 : 50;
    input.value = Number.isFinite(value) ? value : ''; input.disabled = Boolean(disabled);
    input.addEventListener('input', () => {
      const v = input.valueAsNumber;
      if (!input.validity.valid || !Number.isFinite(v) || v === value) delete qcParamDraft[key]; else qcParamDraft[key] = v;
      renderParamDiff();
    });
    return input;
  };
  const rows = [
    field('ChArUco 格长（mm）', number('squareMm', params.squareMm, 0.01, !params.squareEditable),
          params.squareEditable ? '来源：' + (params.squareSource || '录制') : '这条录制还没有固定的桌面世界系，整理一次后可改'),
    field('板面高出桌面（mm）', number('boardAboveTableMm', params.boardAboveTableMm, 0.1),
          '平铺的打印板填 0，iPad 当板子填它的厚度（约 5.9）'),
  ];
  const tm = params.timeModel || {};
  const now = '当前：' + (MODEL_SOURCE[tm.source] || tm.source || '—') + (tm.source === 'tap_clock_profile' && tm.profileVersion ? ' v' + tm.profileVersion : '')
    + (Number.isFinite(tm.offsetMs) ? ' · ' + tm.offsetMs + ' ms' : '') + (tm.pendingReviews?.length ? ' · 有未确认的复核' : '');
  // 视触时间差 actually used, with a manual override (ms; empty = none) and a rebind to another 对时标定 version
  const override = document.createElement('input'); override.type = 'number'; override.step = 0.1; override.min = -1000; override.max = 1000;
  override.placeholder = '不指定'; override.value = Number.isFinite(tm.overrideMs) ? tm.overrideMs : '';
  override.addEventListener('input', () => {
    const v = override.value === '' ? null : override.valueAsNumber;
    if (v !== null && !Number.isFinite(v)) return;
    if (v === (tm.overrideMs ?? null)) delete qcParamDraft.overrideMs; else qcParamDraft.overrideMs = v;
    renderParamDiff();
  });
  rows.push(field('视触时间差（手动，ms）', override, now + '。填写后以手动值为准（最高优先），清空则恢复自动'));
  const unified = (params.timingProfiles || []).length > 0;
  const versions = unified ? params.timingProfiles : (params.tapProfileVersions || []);
  const profileKey = unified ? 'timingProfileVersion' : 'tapProfileVersion';
  if (versions.length) {
    const sel = document.createElement('select');
    for (const v of versions) { const o = document.createElement('option'); o.value = String(v); o.textContent = 'v' + v; sel.append(o); }
    const bound = unified ? params.timingProfile : tm.tapClockProfile?.version;
    const hasLocal = versions.includes(bound) && (!unified || params.timingProfileLocal);
    if (!hasLocal) {
      const o = document.createElement('option'); o.value = '';
      o.textContent = bound ? '录制携带 v' + bound : '保留录制原设置';
      sel.prepend(o);
    }
    sel.value = hasLocal ? String(bound) : '';
    sel.addEventListener('change', () => {
      const v = sel.value ? Number(sel.value) : null;
      if (!v || (hasLocal && v === bound)) delete qcParamDraft[profileKey]; else qcParamDraft[profileKey] = v;
      renderParamDiff();
    });
    rows.push(field(unified ? '手套时间档案' : '视触对时标定', sel));
  }
  const check = tm.recordingTapCheck;
  if (check && check.state === 'confirmed') {
    const sel = document.createElement('select');
    for (const [v, t] of [['false', '否（用上面的值）'], ['true', '是']]) { const o = document.createElement('option'); o.value = v; o.textContent = t; sel.append(o); }
    sel.value = String(Boolean(tm.useRecordingTaps));
    sel.addEventListener('change', () => {
      const v = sel.value === 'true';
      if (v === Boolean(tm.useRecordingTaps)) delete qcParamDraft.useRecordingTaps; else qcParamDraft.useRecordingTaps = v;
      renderParamDiff();
    });
    rows.push(field('采用本录制的点按 ' + check.offsetMs + ' ms', sel,
      (check.warning ? '⚠ 与当前使用的值相差 ' + check.differsMs + ' ms（超过 20 ms），请确认用哪一个。' : '本录制开始/结束的点按算出的值，')
      + '误差 ' + check.rmsMs + ' ms，采纳 ' + check.accepted + ' 次'));
  }
  if (Number.isFinite(tm.postHocCandidateMs)) {
    const select = document.createElement('select');
    for (const [v, t] of [['true', '接受（默认）'], ['false', '不接受']]) {
      const o = document.createElement('option'); o.value = v; o.textContent = t; select.append(o);
    }
    select.value = String(tm.acceptPostHoc !== false);
    select.addEventListener('change', () => {
      const v = select.value === 'true';
      if (v === (tm.acceptPostHoc !== false)) delete qcParamDraft.acceptPostHoc; else qcParamDraft.acceptPostHoc = v;
      renderParamDiff();
    });
    rows.push(field('事后视触时间差 ' + tm.postHocCandidateMs + ' ms', select,
                    now + '。录制本身给出非 0 值时以录制为准；否则默认采用已确认的事后校准'));
  } else {
    const span = document.createElement('span'); span.textContent = '没有已确认的事后校准';
    rows.push(field('视触时间差', span, now));
  }
  const hs = params.headStereo;
  const hsText = document.createElement('span');
  hsText.textContent = hs && !hs.error ? '工位标定 v' + hs.version + (Number.isFinite(hs.baselineMm) ? ' · 基线 ' + hs.baselineMm.toFixed(2) + ' mm' : '')
    : hs?.error ? '读取失败' : '设备上报（未绑定工位标定）';
  rows.push(field('头戴双目标定', hsText, '改绑请在 00 设备与标定'));
  root.replaceChildren(...rows);
  $('qcParamStatus').textContent = '';
  renderParamDiff();
}
function renderParamDiff() {
  const keys = Object.keys(qcParamDraft);
  $('qcParamDiff').textContent = keys.length ? '待应用：' + keys.map(k => PARAM_LABEL[k] + ' ' +
    paramShow(k, paramCurrent(k)) + ' → ' + paramShow(k, qcParamDraft[k])).join('；') : '';
  $('qcParamApply').disabled = !keys.length;
  $('qcParamDiscard').disabled = !keys.length;
}
$('qcParamDiscard').addEventListener('click', () => { renderParameters(qcParams, qcParamSession); });
$('qcParamApply').addEventListener('click', () => {
  const id = qcParamSession, changes = {...qcParamDraft};
  if (!id || !Object.keys(changes).length) return;
  const box = $('qcParamConfirm');
  const text = document.createElement('p');
  text.textContent = '应用这些修改并重新整理这条录制？' + $('qcParamDiff').textContent.replace('待应用：', '') +
    '。修改前会备份；整理只重写受影响的片段交付，已算的 02/03/04 结果会显示为过期（不会自动重算）。';
  const yes = document.createElement('button'), no = document.createElement('button');
  yes.type = no.type = 'button'; yes.className = no.className = 'small';
  yes.textContent = '确认更改并重新整理'; no.textContent = '取消';
  no.onclick = () => { box.hidden = true; };
  yes.onclick = async () => {
    box.hidden = true; $('qcParamApply').disabled = true;
    try {
      const out = await post('/api/session/parameters', {session_id:id, changes});
      $('qcParamStatus').textContent = '已应用（备份：' + out.backup + '），正在重新整理；完成后「空间配准」一行会显示重写了几段交付。';
      qcParamDraft = {}; renderParamDiff();
      void loadSessions({afterChange:true}).catch(() => {});
      await pollState();
    } catch (error) {
      $('qcParamStatus').textContent = '应用失败 · ' + error.message;
      renderParamDiff();
    }
  };
  box.replaceChildren(text, yes, no);
  box.hidden = false;
});
function headStereoFacts(setup) {
  const hs = setup.head_stereo;
  if (hs?.error) return [['双目标定', '工位标定绑定读取失败 · ' + hs.error]];
  if (!hs) return [
    ['相机参数', setup.camera_reported ? '设备已上报（未绑定工位标定）' : '无上报记录'],
    ['双目标定验证', setup.stereo_independently_verified ? '已独立验证' : '未独立验证']
  ];
  const px = value => Number.isFinite(value) ? value.toFixed(2) + ' px' : '—';
  const holdout = Object.entries(hs.holdout || {}).map(([name, value]) => name + ' ' + px(value)).join(' · ');
  return [
    ['相机参数', '工位头戴双目标定 v' + hs.version + (Number.isFinite(hs.baselineMm) ? ' · 基线 ' + hs.baselineMm.toFixed(2) + ' mm' : '')
      + (hs.source === 'operator' ? ' · 整理后改绑' : hs.source === 'capture_start' ? ' · 录制开始时绑定' : '')],
    ['双目标定验证', '标定极线 ' + px(hs.epipolarPx) + (holdout ? ' · 留出录制极线 ' + holdout : '')]
  ];
}
async function loadSavedSetups() {
  savedSetups = await api('/api/recorded-setups');
}
function renderReviewSetup() {
  const select = $('reviewSetup');
  const selected = reviewSetup?.comparison?.session_id;
  select.replaceChildren(new Option('不选对照录制', qualitySessionId));
  for (const row of savedSetups.filter(row => row.session_id !== qualitySessionId)) {
    select.add(new Option(row.session_id, row.session_id));
  }
  if (selected && !savedSetups.some(row => row.session_id === selected)) {
    select.add(new Option(selected + '（未找到）', selected));
  }
  if (selected) select.value = selected;
  select.disabled = !reviewSetup;
  $('reviewSetupStatus').textContent = selected
    ? (reviewSetup.comparison_available ? setupDescription(reviewSetup.comparison) : '原对照标定已变更或缺失。')
    : '可以选择一条录制查看相机参数、触觉基线和验证状态。';
}

function renderFacts(id, rows) {
  $(id).replaceChildren(...rows.flatMap(([label, value]) => {
    const term = document.createElement('dt');
    const detail = document.createElement('dd');
    term.textContent = label;
    detail.textContent = value;
    return [term, detail];
  }));
}

function qrSummary(report) {
  if (!report) return '';
  if (report.status === 'offset_only') return '二维码仅能估计偏移';
  if (report.status === 'host_receipt') return '保留电脑接收时间';
  return '二维码对齐 ' + report.drift_aligned_cameras + '/' + report.expected_cameras + ' 路';
}
function qrOutcome(camera) {
  if (camera.status === 'host_receipt') return camera.reason || '保留原时间轴';
  const label = camera.status === 'offset_and_drift' ? '偏移与漂移' : '仅偏移';
  const residual = Number.isFinite(camera.residual_ms) ? ' · 残差中位数 ' + camera.residual_ms.toFixed(1) + ' ms' : '';
  return label + ' · ' + camera.observations + ' 个时间码' + residual;
}

const qcStages = [['preview','回放与触觉'], ['spatial','空间配准'], ['exo','EXO 腕部'], ['timing','二维码与时间对齐']];
const playableRecording = record => Boolean(record?.quality || record?.preview_quality);

// 2026-11-30: the spatial stage breakdown (worldPreparation.timing from workflow_alignment.prepare_recording_world).
function spatialTimingText() {
  const record = sessions.find(session => session.session_id === selectedSessionId);
  const t = (record?.quality || record?.preview_quality)?.worldPreparation?.timing;
  if (!t) return '';
  const s = value => Number.isFinite(value) ? value.toFixed(1) + ' 秒' : '—';
  const m = t.measurement || {};
  const parts = ['世界系 ' + s(t.worldBuildS)];
  if (Number.isFinite(m.wallS)) parts.push('其中读帧 ' + s(m.decodeS) + ' · 找板 ' + s(m.measureCpuS) + '（' + m.workers + ' 线程累计）· '
    + (m.exposures || 0) + ' 帧');
  parts.push('交付 ' + s(t.deliveriesS) + (t.rewrittenSegments?.length ? '（重写 ' + t.rewrittenSegments.length + ' 段）' : ''));
  return '（' + parts.join(' · ') + '）';
}
function renderQcStages(stages) {
  const root = $('qcStages');
  root.hidden = !stages;
  if (!stages) return;
  if (!root.children.length) {
    for (const [name, label] of qcStages) {
      const row = document.createElement('div');
      const title = document.createElement('dt');
      const value = document.createElement('dd');
      title.textContent = label;
      row.id = 'qc-stage-' + name;
      row.append(title, value);
      root.append(row);
    }
  }
  for (const [name] of qcStages) {
    const stage = stages[name];
    const row = $('qc-stage-' + name);
    row.hidden = name === 'exo' && !stage;
    row.dataset.state = stage?.status || 'queued';
    const seconds = Number.isFinite(stage?.elapsedSeconds) ? ' · ' + stage.elapsedSeconds.toFixed(1) + ' 秒' : '';
    const text = stage?.status === 'complete' ? '完成' + seconds + (name === 'spatial' ? spatialTimingText() : '')
      : stage?.status === 'failed' ? stage.message
      : stage?.status === 'needs_input' ? '待补充 · ' + stage.message
      : stage?.status === 'cancelled' ? '已取消'
      : stage?.status === 'interrupted' ? '服务中断'
      : stage?.status === 'running' ? stage.message : '等待处理';
    if (row.lastElementChild.textContent !== text) row.lastElementChild.textContent = text;
  }
}

function renderQualityJob(job, pending = false) {
  const record = sessions.find(session => session.session_id === selectedSessionId);
  if (!record) return;
  const ownJob = job?.session_id === selectedSessionId && job.label === '整理录制数据（QC）' ? job : record.qc_job;
  const offline = Boolean(stateStaleSince);
  const busy = pending || ownJob?.status === 'running';
  const cancelled = ownJob?.status === 'cancelled';
  const interrupted = ownJob?.status === 'interrupted';
  const failed = ownJob?.status === 'failed';
  const currentIntake = intakeStatus?.session_id === selectedSessionId ? intakeStatus : null;
  const exoPending = currentIntake?.exo_pending || window.intakeExoDirty?.();
  const reviewPending = !currentIntake || currentIntake.needs_review || currentIntake.import_issue || exoPending;
  const processed = Boolean(record.processed);
  const preview = record.quality || record.preview_quality;
  const hasStereo = preview?.stereo_pairs_paired > 0;
  const hasGlove = preview?.glove_valid_frames > 0 || preview?.glove_right_valid_frames > 0;
  const canPlay = hasStereo || hasGlove;
  const needsReprocess = Boolean(currentIntake?.needs_reprocess);
  const canContinue = processed && canPlay && !busy && !failed && !reviewPending && !needsReprocess;
  renderQcStages(ownJob?.stages);
  $('qcStatus').textContent = offline ? '采集服务暂未连接'
    : ownJob?.cancel_requested && busy ? '正在取消整理'
    : busy ? (canPlay ? '整理中 · 回放可用' : '正在准备回放')
    : interrupted ? '整理已中断' : cancelled ? '整理已取消' : failed ? '整理失败'
    : currentIntake?.import_issue ? '待补标定' : needsReprocess ? '待重新整理' : processed ? '已整理' : '待整理';
  const inputs = [hasStereo ? '双目可回放' : '缺少双目配对', hasGlove ? '有触觉记录' : '缺少触觉记录'];
  if (currentIntake?.exo_results?.length) inputs.push('EXO ' + currentIntake.exo_results.length + ' 路已对齐');
  $('qualityIntakeSummary').textContent = needsReprocess ? '复核结果或 EXO 选择已更新。'
    : canPlay ? inputs.join(' · ') : '';
  $('qcJobMessage').textContent = offline ? '重新连接后会核对本次整理状态。'
    : busy ? (ownJob?.cancel_requested ? '正在结束当前处理。' : ownJob?.stages ? '' : '正在提交整理…')
    : failed || interrupted || cancelled ? ownJob.message
    : currentIntake?.import_issue ? currentIntake.import_issue
    : currentIntake?.needs_review ? '这条旧录制需核对接触帧，可在 02 打开。'
    : exoPending ? 'EXO 正在扫描，可在 02 查看进度。'
    : job?.status === 'running' ? '正在准备录制资料，请稍候。' : '';
  const process = $('process');
  const target = canContinue ? $('qcReprocessAction') : $('qcPrimaryAction');
  if (process.parentElement !== target) target.append(process);
  process.textContent = processed ? '重新整理' : '开始整理';
  process.classList.toggle('primary', !canContinue);
  process.classList.toggle('record-cta', !canContinue);
  process.classList.toggle('small', canContinue);
  process.disabled = offline || busy || reviewPending || job?.status === 'running';
  const cancel = $('cancelQc');
  cancel.hidden = ownJob?.status !== 'running';
  cancel.disabled = offline || Boolean(ownJob?.cancel_requested);
  $('qualityOpenReview').textContent = canContinue ? '去选段' : '回放与曲线';
  $('qualityOpenReview').hidden = !canPlay;
  $('qualityOpenReview').disabled = !canPlay;
}

$('qcAdvancedDetails').addEventListener('toggle', () => {
  if ($('qcAdvancedDetails').open && qualitySessionId)
    loadQualityCalibration(qualitySessionId, qualityLoadGeneration);
});

function formatSyncStats(stats, device = false) {
  if (!stats?.count) return '暂无配对统计';
  const values = ['中位数 ' + Number(stats.median).toFixed(2) + ' ms',
    '最大 ' + Number(stats.max).toFixed(2) + ' ms'];
  if (device && Number.isFinite(stats.bound_ms)) values.push('配对上限 ' + stats.bound_ms + ' ms');
  return values.join(' · ');
}
async function loadQualityDetail(id) {
  const generation = ++qualityLoadGeneration;
  const record = sessions.find(session => session.session_id === id);
  $('qualityContent').hidden = !record;
  $('qualityChoose').hidden = Boolean(record);
  if (!record) {
    qualitySessionId = '';
    $('qualityRecording').textContent = '';
    return;
  }
  if (qualitySessionId !== id) $('qcAdvancedDetails').open = false;
  qualitySessionId = id;
  $('qualityRecording').textContent = record.name || id;
  $('qcIntakeFacts').hidden = true;
  refreshIntakeStatus();
  reviewSetup = null;
  renderReviewSetup();
  const qc = record.quality || record.preview_quality;
  $('qcMetrics').hidden = !qc;
  $('qcStereoCount').textContent = qc?.stereo_pairs_paired ?? '—';
  $('qcGloveCount').textContent = qc?.glove_right_valid_frames
    ? (qc.glove_valid_frames ? '左 ' + qc.glove_valid_frames + ' · ' : '') + '右 ' + qc.glove_right_valid_frames
    : qc?.glove_valid_frames ?? '—';
  $('qcContactCount').textContent = Array.isArray(qc?.contact_candidates) ? qc.contact_candidates.length : '—';
  $('qualitySummary').textContent = qc ? JSON.stringify(qc, null, 1) : '这条录制还没有整理报告。';
  renderFacts('qcOriginalSetup', [['随录标定', '正在读取…']]);
  const alignment = record.qr_alignment;
  $('qcQrStatus').textContent = qrSummary(alignment) ||
    '待扫描';
  qcSyncRows = [
    ...(alignment?.outcomes || []).map(camera => [camera.name, qrOutcome(camera)]),
    ['双目设备时间差', formatSyncStats(qc?.stereo_pair_device_delta_ms, true) + (qc?.stereo_pair_device_delta_ms ? ' · 曝光同步以此为准' : '')],
    ['双目主机接收时间差', formatSyncStats(qc?.stereo_pair_receipt_delta_ms)
      + (qc?.stereo_pair_receipt_delta_ms ? ' · 仅为电脑收到数据的时间差（USB 传输排队），不是曝光时间差；配对上限不适用于此项' : '')],
    ['手套时间', alignment?.glove?.source === 'unavailable' ? '没有可用的接收时间记录'
      : qc ? '按电脑接收时间（展开详情可看本录制的时钟来源）' : '待整理'],
    ['整理使用的触觉基线', qc?.baseline_source === 'captured_rest_calibration' ? '随录静置基线'
      : qc?.baseline_source === 'first_two_seconds_unverified' ? '用录制前两秒估算，未验证' : '暂无记录']
  ];
  renderFacts('qcSyncFacts', qcSyncRows);
  renderQualityJob(state?.job);
  if ($('qcAdvancedDetails').open) await loadQualityCalibration(id, generation);
}

async function loadQualityCalibration(id, generation) {
  try {
    const [detail] = await Promise.all([
      api('/api/session?' + new URLSearchParams({view:'quality', id})), loadSavedSetups()
    ]);
    if (generation !== qualityLoadGeneration || id !== selectedSessionId) return;
    reviewSetup = detail.setup;
    if (detail.glove_clock) renderGloveClock(detail.glove_clock);
    const setup = reviewSetup?.original;
    renderParameters(detail.parameters, id);
    renderFacts('qcOriginalSetup', setup ? [
      ...headStereoFacts(setup),
      ['随录触觉基线', setup.touch_baseline ? '已保存' : '缺少记录']
    ] : [['随录标定', '该录制没有随录标定记录']]);
    renderReviewSetup();
  } catch (error) {
    if (generation === qualityLoadGeneration && id === selectedSessionId) {
      renderFacts('qcOriginalSetup', [['随录标定', '读取失败 · ' + error.message]]);
    }
  }
}

let reviewFirst = 0, reviewLast = -1;
let lastJobStatus = '';     // so a finished QC/dataset job refreshes the review view exactly once
let markerRows = [];        // declared marker table rows currently shown on the calibration page
let markerDefaultRow = null;  // the server's provisional default row (ID1, 4 cm above the back)
let markerOrientationOptions = [];  // declared postures a row may use (back-facing / thumb-facing)

async function api(path, opts = {}) {
  const res = await fetch(capturePath(path), Object.assign({ headers: { 'X-Capture-Token': TOKEN } }, opts));
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    if (body.origin_diagnostic) {
      const d = body.origin_diagnostic;
      showOriginBanner(d.actual_origin);
      throw new Error('Origin rejected：服务端已记录诊断（actual=' + d.actual_origin +
        '，expected=' + d.expected_origin.join(' 或 ') + '，path=' + d.path +
        '）。请刷新 Ego 交互数据工作台后重试。');
    }
    throw new Error(body.error || body.message || res.statusText);
  }
  return body;
}
const post = (path, data) => api(path, { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Capture-Token': TOKEN }, body: JSON.stringify(data || {}) });

function postReviewSegment(sessionId, name, start, end, category, {label, source='manual'} = {}) {
  return post('/api/workflow-segments', {session_id:sessionId, name, start_s:start, end_s:end, category,
    label:label || null, source});
}

/* ---- same-origin guard banner ----
   The 2026-09-17 incident: every button POST failed with a bare 'Origin
   rejected' while GET polling worked. The server now logs {ts, path,
   expected_origin, actual_origin, remote_addr} (never the token) on each
   rejection, and this banner compares the page's own origin with the value
   the server expects, before any POST is attempted. */
let ORIGIN_EXPECTED = null;
function showOriginBanner(actual) {
  const b = $('originBanner'); if (!b) return;
  b.classList.remove('hidden');
  b.textContent = '⚠ Origin 不匹配：按钮请求会被服务端拒绝。本页 origin=' +
    location.origin + '，服务端期望=' + (ORIGIN_EXPECTED || []).join(' 或 ') +
    (actual ? '，被拒请求实际发送=' + actual : '') +
    '。请在 Ego 交互数据工作台中重新打开采集面板。';
}
function checkOrigin(st) {
  ORIGIN_EXPECTED = st.origin_expected || null;
  if (ORIGIN_EXPECTED && !ORIGIN_EXPECTED.includes(location.origin)) showOriginBanner(null);
  else { const b = $('originBanner'); if (b) b.classList.add('hidden'); }
}

function toast(msg, tone = 'info') {
  if (window.parent !== window && captureQuery.get('layout') === 'workspace') {
    window.parent.postMessage({ type: 'ego-capture-feedback', message: String(msg) }, location.origin);
    return;
  }
  const t = $('toast'); t.textContent = msg; t.dataset.tone = tone; t.classList.remove('hidden');
  clearTimeout(t._tm); t._tm = setTimeout(() => t.classList.add('hidden'), 4000);
}

function dot(el, cls) { el.className = cls; }
function deviceCls(s) {
  if (!s || !s.connected) return 'bad';
  if (s.stale) return 'warn';
  return 'ok';
}
function fmtBytes(n) {
  if (n == null) return '—';
  if (n > 1e9) return (n / 1e9).toFixed(2) + ' GiB';
  if (n > 1e6) return (n / 1e6).toFixed(1) + ' MiB';
  return Math.round(n / 1024) + ' KiB';
}

function setCopyableText(id, value) {
  $(id).textContent = value || '';
  for (const button of document.querySelectorAll('[data-copy-text="' + id + '"]')) {
    button.disabled = !value;
  }
}
document.addEventListener('click', async event => {
  const button = event.target.closest('button[data-copy-text]');
  if (!button) return;
  const element = $(button.dataset.copyText);
  const value = element?.textContent;
  if (!value) return;
  try {
    await navigator.clipboard.writeText(value);
    toast('已复制');
  } catch {
    const selected = document.createRange();
    selected.selectNodeContents(element);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(selected);
    toast('已选中文字，按 Ctrl+C 复制');
  }
});

let recordStartPending = false, recordStopPending = false;
let liveSources = null, liveSourcesPending = false, liveSourcesError = '';
let nextCaptureName = '';
let activeCaptureName = '';
const sourceSelects = [...document.querySelectorAll('[data-capture-serial], [data-capture-exo]')];

function renderLiveSources() {
  for (const select of sourceSelects) {
    const serialRole = select.dataset.captureSerial;
    const role = serialRole || select.dataset.captureExo;
    if (role === 'camera' && liveSources?.primary_stereo_uvc) {
      select.replaceChildren(new Option(liveSources.primary_stereo_uvc.label + ' · USB 双目', ''));
      continue;
    }
    const selected = serialRole ? liveSources?.serial_selection[role] : liveSources?.exo[role]?.id;
    const choices = serialRole
      ? (liveSources?.serial.serial_ports || []).map(row => ({
        id:row.port, label:row.port + (row.description && row.description !== row.port ? ' · ' + row.description : '')
      }))
      : (liveSources?.video || []).map(row => ({...row, label:row.label + (row.virtual ? ' · 虚拟相机' : '')}));
    const automatic = serialRole && serialRole !== 'glove_right';
    const activePort = automatic ? state?.[role]?.port : null;
    select.replaceChildren(new Option(automatic ? '自动识别' + (activePort ? ' · ' + activePort : '') : '不使用', ''),
      ...choices.map(row => new Option(row.label, row.id)));
    if (selected && !choices.some(row => row.id === selected)) {
      select.add(new Option(serialRole ? selected + ' · 未连接' : '已选相机 · 未连接', selected));
    }
    select.value = selected || '';
  }
  const protocol = $('recordingGloveProtocol');
  const gloveProfile = {qnbot_legacy: 'QnBot 旧协议', matrixhand_v1: 'MatrixHand · QN 织物手套'};
  protocol.textContent = gloveProfile[liveSources?.glove_protocol] || '';
  protocol.hidden = !protocol.textContent;
  const error = liveSources?.video_error;
  $('liveSourceError').hidden = !error;
  $('liveSourceError').textContent = error || '';
  setRecordingButtons(Boolean(state?.recording));
}

async function refreshLiveSources() {
  if (liveSourcesPending) return;
  liveSourcesPending = true;
  setRecordingButtons(Boolean(state?.recording));
  try {
    liveSources = await api('/api/live/sources');
    nextCaptureName = liveSources.next_name;
    liveSourcesError = '';
  } catch (error) {
    liveSourcesError = error.message === 'Not found'
      ? '当前工作台服务尚未载入新版设备选择。重启工作台服务后可使用。'
      : '设备列表读取失败：' + error.message;
  } finally {
    liveSourcesPending = false;
    renderLiveSources();
  }
}

$('liveRefreshSources').onclick = refreshLiveSources;
$('refreshCalibGloves').onclick = refreshLiveSources;
for (const select of sourceSelects) {
  select.onchange = async () => {
    const role = select.dataset.captureSerial || select.dataset.captureExo;
    const source = select.value;
    liveSourcesPending = true;
    setRecordingButtons(Boolean(state?.recording));
    try {
      liveSources = await post('/api/live/source', {role, source});
      if (role === 'glove' || role === 'glove_right') deviceGloves.update(role === 'glove_right' ? 'right' : 'left', null, null);
      await pollState();
    } catch (error) {
      toast(error.message);
    } finally {
      liveSourcesPending = false;
      renderLiveSources();
    }
  };
}

const themeButton = $('stationTheme');
const themeKey = 'ego.capture.waterlane-theme';
function setStationTheme(light) {
  document.documentElement.dataset.theme = light ? 'light' : 'dark';
  themeButton.textContent = light ? '切换深色' : '切换浅色';
}
try { setStationTheme(localStorage.getItem(themeKey) === 'light'); }
catch { setStationTheme(false); }
themeButton.onclick = () => {
  setStationTheme(document.documentElement.dataset.theme !== 'light');
  try { localStorage.setItem(themeKey, document.documentElement.dataset.theme); } catch {}
};

function recordingBlocker() {
  if (!state || stateStaleSince) return '正在等待采集服务';
  const blocker = Object.hasOwn(state, 'recording_world_blocker')
    ? state.recording_world_blocker : state.recording_blocker;
  if (blocker) return blocker;
  if (!Object.hasOwn(state,'recording_blocker')) {
    if (state.mode !== 'live') return '请先返回实时模式';
    if (!state.camera?.connected || state.camera.stale || !state.previews_present?.every(Boolean)) {
      return '请连接头戴双目并等待两路实时画面';
    }
    if (!state.glove?.connected || state.glove.stale) return '请连接左手手套';
  }
  return '';
}
let recordControlPending = false, recordControlSession = '';

function formatRecordTimer(rec) {
  const active = rec.active_seconds ?? rec.seconds;
  return active.toFixed(1) + ' s' + (rec.paused ? ' · 已暂停' : '');
}

function renderRecordControls(rec) {
  if (recordControlSession !== (rec?.session_id || '')) {
    recordControlSession = rec?.session_id || '';
    $('recordMarkLabel').value = '';
    $('recordMarkOptions').open = false;
    $('recordMarkStatus').textContent = '';
  }
  $('recordControls').hidden = !rec;
  $('recordTimer').toggleAttribute('data-paused', Boolean(rec?.paused));
  if (!rec) return;
  const locked = recordControlPending || recordStopPending;
  $('recordPause').textContent = rec.paused ? '继续' : '暂停';
  $('recordPause').disabled = locked;
  $('recordMark').disabled = locked || rec.paused;
  $('recordMarkEnd').hidden = !rec.latestMark || 'end_s' in rec.latestMark;
  $('recordMarkEnd').disabled = locked || rec.paused;
  if (rec.latestMark && !$('recordMarkStatus').textContent) {
    $('recordMarkStatus').textContent = '已标记 ' + rec.latestMark.t_s.toFixed(2) + ' s';
  }
}

async function changeRecordingControl(action, payload = {}) {
  const rec = state?.recording;
  if (!rec || recordControlPending || recordStopPending) return;
  recordControlPending = true;
  setRecordingButtons(true);
  try {
    const result = await post('/api/record/' + action, {session_id:rec.session_id, ...payload});
    if (state?.recording?.session_id !== result.session_id) return;
    liveQrRecordingRevision++;
    Object.assign(state.recording, result);
    if (action === 'mark') {
      const mark = result.latestMark;
      const end = 'end_s' in mark ? '–' + mark.end_s.toFixed(2) : '';
      $('recordMarkStatus').textContent = '已标记 ' + mark.t_s.toFixed(2) + end + ' s' +
        (mark.label ? ' · ' + mark.label : '');
    }
    $('recordTimer').textContent = formatRecordTimer(state.recording);
  } catch (error) {
    $('recordMarkStatus').textContent = error.message;
  } finally {
    recordControlPending = false;
    setRecordingButtons(Boolean(state?.recording));
  }
}

$('recordPause').onclick = () => changeRecordingControl(state?.recording?.paused ? 'resume' : 'pause');
$('recordMark').onclick = () => changeRecordingControl('mark', {action:'point', label:$('recordMarkLabel').value});
$('recordMarkEnd').onclick = () => changeRecordingControl('mark', {action:'end',
  mark_id:state?.recording?.latestMark?.markId, label:$('recordMarkLabel').value});

function setRecordingButtons(recording) {
  const pick = $('liveTouchProfile');
  if (pick) pick.disabled = Boolean(recording || recordStartPending);   // locked while a recording runs
  const stereoPick = $('liveHeadStereoProfile');
  if (stereoPick) stereoPick.disabled = Boolean(recording || recordStartPending);
  const blocker = recording ? '' : recordingBlocker();
  const disabled = recording || recordStartPending || liveSourcesPending || Boolean(blocker);
  const button = $('recordToggle');
  const label = recordStopPending ? '正在保存…' : recordStartPending ? '正在开始…'
    : recording ? '停止并保存' : '开始录制';
  if (button.textContent !== label) button.textContent = label;
  button.disabled = recording ? recordStopPending || recordControlPending : disabled || recordStopPending || !liveSources || Boolean(liveSourcesError);
  $('recordTimer').hidden = !recording;
  window.guidedCapture?.syncRecorder?.(recording ? state?.recording?.session_id : null);
  $('recordingName').disabled = recording || recordStartPending;
  $('recordingName').placeholder = recording ? activeCaptureName || nextCaptureName : nextCaptureName || '录制 001';
  for (const select of sourceSelects) {
    select.disabled = !liveSources || liveSources.offline || recording || recordStartPending || liveSourcesPending ||
      (select.dataset.captureSerial === 'camera' && Boolean(liveSources.primary_stereo_uvc));
  }
  $('liveRefreshSources').disabled = liveSourcesPending || recording;
  $('refreshCalibGloves').disabled = liveSourcesPending || recording;
  window.recordingWorld?.setRecording(recording, recordStartPending);
  window.recordingWrist?.setRecording(recording || recordStartPending);
  const ready = $('recordReadiness');
  ready.dataset.ready = String(!blocker);
  const text = recordStartPending ? '正在启动录制' : recording ? (state?.recording?.paused ? '录制已暂停' : '录制中')
    : liveSourcesPending ? '正在检查输入设备' : liveSourcesError || blocker || '双目和录制手套均有数据，可以开始录制';
  if (ready.textContent !== text) ready.textContent = text;
  renderRecordControls(recording ? state?.recording : null);
}

const phoneQrSetting = 'ego-capture-phone-qr-url';
function parsePhoneQrAddress(value) {
  if (!value) return '';
  try {
    const url = new URL(value);
    const allowed = url.protocol === 'http:' || url.protocol === 'https:';
    if (allowed && !url.username && !url.password) return url.href;
  } catch { /* Invalid input is reported next to the field. */ }
  return '';
}
let phoneQrShortcut = '';
let phoneQrPage = null;
window.addEventListener('phone-page-ready', event => {
  phoneQrPage = event.detail;
  renderPhoneQrAddress();
});
try {
  phoneQrShortcut = parsePhoneQrAddress(localStorage.getItem(phoneQrSetting));
} catch { /* The station may run with browser storage disabled. */ }
$('phoneQrAddress').value = phoneQrShortcut;

function renderPhoneQrAddress() {
  const following = Boolean(phoneQrPage?.enabled);
  const active = parsePhoneQrAddress(following ? phoneQrPage.url : state?.qr_phone_url);
  const url = active || (following ? '' : phoneQrShortcut);
  $('phoneQrLinkRow').hidden = !url;
  $('phoneQrMissing').hidden = Boolean(url);
  $('phoneQrSettings').hidden = following || Boolean(active);
  if (url) {
    $('phoneQrLink').href = url;
    setCopyableText('phoneQrLink', url);
  }
}

$('phoneQrAddressForm').addEventListener('submit', event => {
  event.preventDefault();
  const value = $('phoneQrAddress').value.trim();
  const address = parsePhoneQrAddress(value);
  const status = $('phoneQrAddressStatus');
  const host = address ? new URL(address).hostname.toLowerCase() : '';
  if (value && (!host || ['localhost', 'localhost.', '[::1]'].includes(host) || host.startsWith('127.'))) {
    status.textContent = '请输入电脑的局域网地址。手机无法打开电脑的 localhost 地址。';
    return;
  }
  phoneQrShortcut = address;
  try {
    if (address) localStorage.setItem(phoneQrSetting, address);
    else localStorage.removeItem(phoneQrSetting);
  } catch {
    status.textContent = '地址已应用到当前页面，浏览器无法保存。';
    renderPhoneQrAddress();
    return;
  }
  status.textContent = address ? '已保存到此浏览器' : '已清除';
  renderPhoneQrAddress();
  if (address) $('phoneQrSettings').open = false;
});
window.addEventListener('storage', event => {
  if (event.key === phoneQrSetting) {
    phoneQrShortcut = parsePhoneQrAddress(event.newValue);
    $('phoneQrAddress').value = phoneQrShortcut;
    renderPhoneQrAddress();
  }
});

function renderGloveCalibration(g, hand) {
  const control = id => $(id + (hand === 'right' ? 'Right' : ''));
  const calibrationState = g.calibration_state;
  const bridgeBuild = (calibrationState && calibrationState.build) || g.bridge_build || '';
  if (calibrationState && control('qnbotCalibrationState')) {
    const phase = calibrationState.phase;
    const detail = calibrationState.message ||
      (phase === 'awaiting_capture'
        ? '等待采集当前姿势：' + (calibrationState.prompt || '')
        : phase === 'capturing'
          ? '采集中：' + (calibrationState.prompt || '') + '（' + (calibrationState.captured ?? 0) +
            '/' + (calibrationState.sample_count ?? '?') + '）'
          : phase === 'starting'
            ? '标定启动中：本次会重新采集，请按提示摆姿势'
            : phase === 'finalizing'
              ? '标定记录已写入，正在启用官方输出…'
              : phase === 'complete'
                ? '标定完成，官方输出已启用'
                : phase === 'reused'
                  ? '使用上次标定成果（未重新采集）：官方输出已启用'
                  : phase === 'absent'
                    ? '尚无标定记录：官方输出未启用'
                    : phase === 'error' ? '标定失败' : phase || '标定中');
    control('qnbotCalibrationState').textContent = detail;
    control('qnbotCalibrationState').title = [calibrationState.record_id, calibrationState.record_written, bridgeBuild]
      .filter(Boolean).join(' · ');
  } else {
    control('qnbotCalibrationState').textContent = g.retargeting_status || '等待手套数据';
  }
  const phase = calibrationState?.phase;
  const active = ['starting','awaiting_capture','capturing','finalizing'].includes(phase);
  const ready = g.connected && !g.stale && g.retargeting_status === 'ready';
  control('startQnBotCalibration').disabled = !ready || active;
  control('reuseQnBotCalibration').disabled = !ready || active;
  control('captureQnBotCalibration').disabled = !ready || phase !== 'awaiting_capture';
  control('cancelQnBotCalibration').disabled = !active;
  control('calibBaselineStatus').textContent = !g.connected ? '手套未连接' :
    g.calibrating ? '采集中，请静置 3 秒' : g.baseline_message ||
    (g.pressure_baseline_ready ? '已采集压感基线' : '待采集静置基线');
  control('calibTouchBaseline').disabled = !g.connected || g.stale || g.calibrating;
}

function renderState() {
  if (!state) return;
  checkOrigin(state);
  const dev = state;
  const c = dev.camera, g = dev.glove;
  dot($('cameraDot'), deviceCls(c));
  $('cameraStatus').textContent = !c.connected ? '未连接' : c.stale ? '等待画面' : '在线';
  $('cameraStatus').title = c.message || '';
  const gloves = [[g, '左手'], [dev.glove_right, '右手']];
  const right = dev.glove_right;
  $('calibRightGloveStatus').textContent = liveSourcesError ||
    (right?.connected && !right.stale && right.frames > 0
      ? [right.port, '已接收 ' + right.frames + ' 帧', (right.rate_hz ?? '—') + ' Hz'].filter(Boolean).join(' · ')
      : right?.connected ? '已连接，等待读取右手数据' : right?.message || '选择右手串口后连接');
  const receiving = gloves.filter(([link]) => link?.connected && !link.stale);
  const connected = gloves.some(([link]) => link?.connected);
  dot($('gloveDot'), receiving.length ? 'ok' : connected ? 'warn' : 'bad');
  $('gloveStatus').textContent = receiving.length === 2 ? '双手在线' :
    receiving.length === 1 ? receiving[0][1] + '在线' : connected ? '等待数据' : '未连接';
  $('gloveStatus').title = gloves.map(([link, side]) => [side, link?.message].filter(Boolean).join(' · ')).join('\n');
  $('notice').textContent = dev.notice || '';
  const replaying = dev.mode === 'replay';
  $('modeTag').textContent = replaying ? '回放模式（无触觉）' : '实时模式';
  $('camFrames').textContent = c.frames ?? 0;
  $('camBad').textContent = c.invalid_or_partial ?? 0;
  $('camRate').textContent = (c.rate_hz ?? '—') + ' Hz';
  $('camBytes').textContent = fmtBytes(c.bytes);
  $('gloveFrames').textContent = g.frames ?? 0;
  $('gloveBad').textContent = g.invalid_or_partial ?? 0;
  $('gloveRate').textContent = (g.rate_hz ?? '—') + ' Hz';
  $('gloveBytes').textContent = fmtBytes(g.bytes);
  if (dev.disk_free_bytes != null) $('diskFree').textContent = fmtBytes(dev.disk_free_bytes);
  const pd = (dev.recording && dev.recording.per_device) || null;
  const fmtSess = (d) => d ? (d.frames + ' 帧 · ' + fmtBytes(d.bytes) +
    (d.mean_rate_hz != null ? ' · ' + d.mean_rate_hz + ' Hz' : '')) : '—';
  $('sessCam').textContent = fmtSess(pd && pd.camera);
  $('sessGlove').textContent = fmtSess(pd && pd.glove);
  $('clockStatus').textContent = '相机校时 · ' + (c.clock_status || '未发送') + ' · 视触对齐未验证';
  const rec = dev.recording;
  renderGloveCalibration(g, 'left');
  renderGloveCalibration(right || {}, 'right');
  if (rec) {
    $('recordTimer').textContent = formatRecordTimer(rec);
    setRecordingButtons(true);
    $('recordingInfo').textContent = rec.name || activeCaptureName || '会话 ' + rec.session_id;
  } else {
    $('recordTimer').textContent = '未录制';
    setRecordingButtons(false);
    $('recordingInfo').textContent = '';
  }
  if (state.job) renderJob(state.job);
  else $('jobPanel').classList.add('hidden');
  if (!$('quality').hidden) renderQualityJob(state.job);
  if (Date.now() - lastImportPoll > 12000) loadImports();
  setCopyableText('outputPath', state.output_root);
  renderPhoneQrAddress();
}

/* Live EMF hemisphere alarm (2026-12-01, recording 015: the thumb's EMF hemisphere was locked the wrong way at
   glove power-on for the whole take). The server check (visuotactile/emf_hemisphere.py) publishes
   glove.emf_hemisphere / glove_right.emf_hemisphere; any suspect finger raises this banner on the live page,
   before and during recording, until the reading is consistent again. */
const emfHemisphereSeen = { left: null, right: null };
const EMF_HEMI_FINGERS = { thumb: '拇指', index: '食指', middle: '中指', ring: '无名指', little: '小指' };
function renderEmfHemisphere(side, verdict) {
  if (verdict !== undefined) emfHemisphereSeen[side] = verdict || null;
  const banner = $('emfHemisphereBanner');
  if (!banner) return;
  const lines = [];
  for (const [key, label] of [['left', '左手套'], ['right', '右手套']]) {
    const v = emfHemisphereSeen[key];
    if (!v || v.ok !== false || !Array.isArray(v.suspectFingers) || !v.suspectFingers.length) continue;
    const names = v.suspectFingers.map(f => EMF_HEMI_FINGERS[f] || f).join('、');
    lines.push(label + '：' + names + '方向可能锁反（EMF 半球），请重新上电或初始化手套后再录');
  }
  const text = lines.join('\n');
  if (banner.dataset.text === text) return;
  banner.dataset.text = text;
  banner.hidden = !text;
  banner.replaceChildren();
  if (!text) return;
  lines.forEach(line => { const b = document.createElement('div'); b.textContent = '⚠ ' + line; banner.append(b); });
  const hint = document.createElement('small');
  hint.textContent = (state?.recording ? '正在录制：本段数据该手指位置不可用，建议停止后重新上电再录。' : '')
    + '重新上电或初始化时手保持静止，放在手套要求的初始姿势。';
  banner.append(hint);
  if (!captureHidden()) toast(lines[0], 'warn');
}

const HAND_CHAINS = [
  ['thumb', ['thumb_metacarpal', 'thumb_proximal', 'thumb_distal', 'thumb_tip']],
  ['index', ['index_metacarpal', 'index_proximal', 'index_intermediate', 'index_distal', 'index_tip']],
  ['middle', ['middle_metacarpal', 'middle_proximal', 'middle_intermediate', 'middle_distal', 'middle_tip']],
  ['ring', ['ring_metacarpal', 'ring_proximal', 'ring_intermediate', 'ring_distal', 'ring_tip']],
  ['little', ['little_metacarpal', 'little_proximal', 'little_intermediate', 'little_distal', 'little_tip']],
];
const HAND_BONES = (() => {
  const bones = [];
  for (const [finger, nodes] of HAND_CHAINS) {
    let parent = 'wrist';
    for (const node of nodes) { bones.push([parent, node, finger]); parent = node; }
  }
  return bones;
})();
const HAND_TIPS = HAND_CHAINS.map(([finger, nodes]) => [finger, nodes[nodes.length - 1]]);
const HAND_NODE_FINGER = (() => {
  const map = { wrist: 'wrist' };
  for (const [finger, nodes] of HAND_CHAINS) for (const node of nodes) map[node] = finger;
  return map;
})();
const HAND_COLORS = { wrist: '#e7edf2', thumb: '#9575cd', index: '#4fc3f7', middle: '#aed581', ring: '#ffb74d', little: '#f48fb1' };
const HAND_FINGER_ZH = { wrist: '腕', thumb: '拇指', index: '食指', middle: '中指', ring: '无名指', little: '小指' };

const HAND_TACTILE_SITE = { thumb: 'thumb', index: 'index', middle: 'middle', ring: 'ring', little: 'pinky' };
/* ---- pressure layer: one pad per taxel, placed on the pose (2026-09-23) ----
   The glove reports one 23x20 uint8 pressure grid per frame. Its region partition is
   documented in docs/references/matrixhand/EMF_PROTOCOL_FACTS.md. The colored palm is rows 0–14
   and columns 0–15 in the right-hand layout. Rows 17–22 are the four-column strips for each
   finger. The left-hand layout mirrors column c to 19 - c. The 100 unassigned cells stay in
   the raw matrix.

   What the vendor does NOT document: per-taxel metric coordinates, taxel pitch, and which end of
   the strip is the fingertip. The load is therefore drawn at taxel resolution but every position
   is derived from the pose's own measured geometry, and the two display conventions are printed on
   the canvas instead of being assumed away:

   1. finger strip. Taxel (row r, column c) becomes one pad on that finger's own knuckle-to-tip
      path, at u = (r - 17 + 0.5) / 6 of the path length (the six documented rows tile the finger
      uniformly, row 17 at the knuckle), offset across the finger by (c - (c0 + 1.5)) x column
      pitch. That pitch is measured, not assumed: the strip's 20 columns span the hand at the
      knuckle line in the documented little->thumb order, so pitch = |little knuckle - thumb
      knuckle| / 19, and the across-finger direction is that same measured axis made perpendicular
      to the bone. Several taxels of one row are therefore several pads across the finger, and the
      six rows are six pads along it: an entire finger is never merged into one cylinder.
   2. palm. The vendor documents a single colored block. The display places its counts in
      4 row bands x 5 column bands, each pad
      placed in the measured palm plane (wrist -> middle knuckle for rows, little -> thumb knuckle
      for columns) at its band centre and carrying its band's maximum.

   Only taxels at or above a threshold are drawn, and the threshold is applied to the *residual*:
   raw count minus the resting baseline the operator saved with 「采集静置基线 · 3 秒」, clamped at
   zero. A worn glove that touches nothing is not a clean zero: measured on the recorded 2026-09-19
   rest capture its raw grid reached 59 with 35 cells at or above 5, and on the rest_pose trial six
   seconds later the residual still reached 4 on single cells (while a hard thumb press reaches 20+
   and a fist 200+). So the floor is 5 residual counts and never below 15% of the residual's own
   maximum, and the residual, the threshold and the number of cells they dropped are all printed:
   the layer never hides what it did not draw. Units stay raw counts: the vendor documents no unit,
   no calibration curve and no zero definition, so this is never labelled a force. */
const HAND_PRESSURE_GRID = [23, 20];
const HAND_PRESSURE_PALM_ROWS = [0, 14];
const HAND_PRESSURE_PALM_COLS = [0, 15];
const HAND_PRESSURE_STRIP_ROWS = [17, 22];
const HAND_PRESSURE_COLS = { thumb: [16, 19], index: [12, 15], middle: [8, 11], ring: [4, 7], little: [0, 3] };
/* Display bands within the documented palm block. */
const HAND_PRESSURE_PALM_BANDS = { rows: 4, cols: 5 };
/* The residual floor. Not 2: a worn glove's own drift above its saved baseline reaches 4 counts on
   single cells (2026-09-19 rest_pose trial, 793 frames, versus a baseline captured 6 s earlier), and
   a floor of 2 drew ~8 pads on that resting hand. 5 clears the measured drift (0 cells at or above
   5 in all 793 resting frames) while every real contact stays well above it (hard thumb press:
   residual 20+, 11 pads; palm press: 33 pads; fist: 200+). */
const HAND_PRESSURE_RESIDUAL_MIN_COUNT = 5;
const HAND_PRESSURE_PAD_MIN_FRACTION = 0.15;
/* A frame can have every cell above the threshold; the cap keeps the drawing readable and the
   number of pads it suppressed is printed. */
const HAND_PRESSURE_PAD_MAX = 160;
/* Numbers are printed on the strongest pads only: a taxel map can carry dozens of pads and a label
   on each one covers the pose. The colour scale and the read-out carry the rest. */
const HAND_PRESSURE_LABEL_MAX = 12;
/* Metric radius bounds, scaled by the raw count and capped at half the local taxel pitch, so two
   neighbouring taxels stay two pads instead of merging into one blob. */
const HAND_PRESSURE_PAD_RADIUS_M = { finger: [0.0018, 0.0030], palm: [0.0025, 0.0075] };
const HAND_PRESSURE_PAD_PITCH_FRACTION = 0.5;
/* The cells the 2026-09-17 channel-localisation probe found responding, transcribed from
   station_config.json contact_sites (pressure index = frame byte - 6, row = index // 20, col =
   index % 20) and kept in the raw frame the probe measured (a left-hand glove). role=bend is the
   index bend sensor, not contact, and is never cited as contact evidence. The coverage is what the
   probe pressed, not the whole strip: ring only columns 14-15, pinky_3 only column 16. Rows 0-18
   have no site at all, so a palm pad carries no probe evidence either way. */
const HAND_PRESSURE_SITES = [
  { id: 'index_1', finger: 'index', row: 21, cols: [4, 7], role: 'touch' },
  { id: 'index_2', finger: 'index', row: 22, cols: [4, 7], role: 'touch' },
  { id: 'index_3', finger: 'index', row: 20, cols: [4, 7], role: 'touch' },
  { id: 'index_bend', finger: 'index', row: 19, cols: [4, 7], role: 'bend' },
  { id: 'middle_1', finger: 'middle', row: 22, cols: [8, 11], role: 'touch' },
  { id: 'middle_2', finger: 'middle', row: 21, cols: [8, 11], role: 'touch' },
  { id: 'middle_3', finger: 'middle', row: 20, cols: [8, 11], role: 'touch' },
  { id: 'ring_1', finger: 'ring', row: 22, cols: [14, 15], role: 'touch' },
  { id: 'ring_2', finger: 'ring', row: 21, cols: [14, 15], role: 'touch' },
  { id: 'ring_3', finger: 'ring', row: 20, cols: [14, 15], role: 'touch' },
  { id: 'pinky_1', finger: 'pinky', row: 22, cols: [16, 19], role: 'touch' },
  { id: 'pinky_2', finger: 'pinky', row: 21, cols: [16, 18], role: 'touch' },
  { id: 'pinky_3', finger: 'pinky', row: 20, cols: [16, 16], role: 'touch' },
  { id: 'thumb_1', finger: 'thumb', row: 20, cols: [0, 3], role: 'touch' },
  { id: 'thumb_2', finger: 'thumb', row: 21, cols: [0, 3], role: 'touch' },
  { id: 'thumb_3', finger: 'thumb', row: 22, cols: [0, 3], role: 'touch' },
];

/* Small vector helpers for the pad geometry. A point is [x, y, z] in metres in the model frame.
   They are module-level because both the placement (handPressurePadGeometry) and the pad builder
   (handPressurePads) need them, and a second private copy is how two mappings drift apart. */
const padSub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const padAdd = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const padScale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const padDot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const padNorm = (a) => Math.hypot(a[0], a[1], a[2]);
const padUnit = (a) => {
  const length = padNorm(a);
  return length > 1e-9 ? padScale(a, 1 / length) : null;
};
const padLerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t];
/* The part of b perpendicular to the unit vector a: the only direction a column offset may use,
   because it is the measured hand-width axis read in the bone's own frame. */
const padPerp = (b, a) => padUnit(padSub(b, padScale(a, padDot(b, a))));

/* Even split of a documented index range into display bands: 17 palm rows into 4, 20 columns into
   5. Kept as index ranges so a band's value is a max over the documented cells it covers. */
function handPressureBands(total, count) {
  const bands = [];
  for (let i = 0; i < count; i++) {
    const start = Math.floor(i * total / count);
    const end = Math.floor((i + 1) * total / count) - 1;
    if (end >= start) bands.push([start, end]);
  }
  return bands;
}

/* Where a taxel's pad sits on the pose, in metres in the model frame. Everything here is measured
   from the same node positions the wireframe uses; the only conventions are the ones the canvas
   prints (uniform tiling of the six documented rows, row 17 at the knuckle, and the palm's own
   display lattice). A finger or the palm whose nodes are missing gets no geometry and no pad. */
function handPressurePadGeometry(names, positions) {
  const index = new Map(names.map((name, i) => [name, i]));
  const at3 = (name) => {
    const i = index.get(name);
    if (i == null) return null;
    const row = positions[i];
    if (!Array.isArray(row) || row.length < 3) return null;
    const point = [Number(row[0]), Number(row[1]), Number(row[2])];
    return point.every((value) => isFinite(value)) ? point : null;
  };
  const sub = padSub, plus = padAdd, times = padScale, norm = padNorm, unit = padUnit;
  const lerp3 = padLerp, perpendicular = padPerp;

  /* The strip's column axis: the measured knuckle-to-knuckle span of the whole hand, which is what
     the documented 20 columns are ordered across (little -> thumb in the right-hand frame). */
  const littleKnuckle = at3('little_proximal'), thumbKnuckle = at3('thumb_proximal');
  const stripSpanM = littleKnuckle && thumbKnuckle ? norm(sub(thumbKnuckle, littleKnuckle)) : null;
  const stripAxis = littleKnuckle && thumbKnuckle ? unit(sub(thumbKnuckle, littleKnuckle)) : null;
  const columnPitchM = stripSpanM ? stripSpanM / (HAND_PRESSURE_GRID[1] - 1) : null;

  /* One path per finger, from its knuckle node to its tip. The metacarpal node sits at the wrist in
     this model (measured: wrist -> middle metacarpal 17.9 mm, middle metacarpal -> middle proximal
     73.8 mm), so the strip's rows belong on the phalanges and not on the palm bone. */
  const fingers = {};
  for (const [finger, chain] of HAND_CHAINS) {
    const path = chain.slice(1).map(at3);
    if (path.some((point) => !point)) { fingers[finger] = null; continue; }
    const segments = [];
    let lengthM = 0;
    for (let i = 0; i + 1 < path.length; i++) {
      const length = norm(sub(path[i + 1], path[i]));
      segments.push({ from: path[i], to: path[i + 1], length, start: lengthM });
      lengthM += length;
    }
    const bone = unit(sub(path[path.length - 1], path[0]));
    fingers[finger] = lengthM > 0 ? {
      lengthM, path,
      rowPitchM: lengthM / (HAND_PRESSURE_STRIP_ROWS[1] - HAND_PRESSURE_STRIP_ROWS[0] + 1),
      columnPitchM,
      lateral: stripAxis && bone ? perpendicular(stripAxis, bone) : null,
      pointAt(u) {
        const target = Math.min(1, Math.max(0, u)) * lengthM;
        let segment = segments[segments.length - 1];
        for (const candidate of segments) {
          if (target <= candidate.start + candidate.length) { segment = candidate; break; }
        }
        const t = segment.length > 0
          ? Math.min(1, Math.max(0, (target - segment.start) / segment.length)) : 0;
        return { point: lerp3(segment.from, segment.to, t), tangent: unit(sub(segment.to, segment.from)) };
      },
    } : null;
  }

  /* The palm plane: rows from the wrist to the middle knuckle (the palm bone measured on this
     pose), columns from the little to the thumb knuckle made perpendicular to the row axis. */
  const wrist = at3('wrist'), middleKnuckle = at3('middle_proximal');
  const palm = (() => {
    if (!wrist || !middleKnuckle || !stripAxis || !columnPitchM) return null;
    const rowVector = sub(middleKnuckle, wrist);
    const rowAxis = unit(rowVector);
    const colAxis = rowAxis ? perpendicular(stripAxis, rowAxis) : null;
    if (!rowAxis || !colAxis) return null;
    const lengthM = norm(rowVector);
    return {
      lengthM, rowAxis, columnPitchM, origin: wrist,
      rowBandPitchM: lengthM / HAND_PRESSURE_PALM_BANDS.rows,
      colBandPitchM: stripSpanM / HAND_PRESSURE_PALM_BANDS.cols,
      pointAt(rowFraction, colFraction) {
        return plus(plus(wrist, times(rowAxis, lengthM * rowFraction)),
          times(colAxis, (colFraction - 0.5) * stripSpanM));
      },
    };
  })();
  return { fingers, palm, columnPitchM, stripSpanM, available: !!(columnPitchM && palm) };
}
/* Every taxel at or above the threshold as one pad. Returns null only when the grid itself is
   absent; a frame with nothing above the threshold returns an empty pad list plus the numbers the
   read-out needs to say so, so an empty layer is never silently empty. */
function handPressurePads(names, positions, side, options = {}) {
  const plus = padAdd, times = padScale, sub = padSub;
  const {rawGrid = handPressureGrid(), baseline = handPressureBaseline(), rawCounts = false} = options;
  if (!Array.isArray(rawGrid) || rawGrid.length !== HAND_PRESSURE_GRID[0] ||
      !rawGrid.every(row => Array.isArray(row) && row.length === HAND_PRESSURE_GRID[1])) return null;
  const geometry = handPressurePadGeometry(names, positions);
  const left = side === 'left';
  const rawColumn = (c) => (left ? HAND_PRESSURE_GRID[1] - 1 - c : c);
  const palmRows = HAND_PRESSURE_PALM_ROWS[1] - HAND_PRESSURE_PALM_ROWS[0] + 1;
  const palmCols = HAND_PRESSURE_PALM_COLS[1] - HAND_PRESSURE_PALM_COLS[0] + 1;
  const stripRows = HAND_PRESSURE_STRIP_ROWS[1] - HAND_PRESSURE_STRIP_ROWS[0] + 1;
  const cells = palmRows * palmCols + stripRows * HAND_PRESSURE_GRID[1];
  const rawMax = handPressureGridMax(rawGrid);
  /* No saved rest baseline means this grid has no zero reference at all, so nothing may be called
     contact: the raw counts are still reported in words (the layer never hides load it can see), but
     no pad is drawn. A worn glove by itself reaches counts that a raw threshold reads as contact --
     measured on the 2026-09-19 rest capture, that was 21 taxels at threshold 9 with nothing touched. */
  if (!rawCounts && !baseline) {
    return { pads: [], available: false, baseline_ready: false, cells, raw_max: rawMax,
             baseline_max: null, max: 0, threshold: null, side: side || null, above: 0, drawn: 0,
             suppressed: 0, unplaceable: 0, palmMax: 0, palmBandsAbove: 0, palmPads: 0,
             fingerCounts: {}, top: null, labelled: 0 };
  }
  const displayGrid = rawCounts ? rawGrid : handPressureResidualGrid(rawGrid, baseline);
  const cell = (row, c) => {
    const value = Number(displayGrid[row][rawColumn(c)]);
    return isFinite(value) ? value : 0;
  };
  const palmGrid = displayGrid.slice(HAND_PRESSURE_PALM_ROWS[0], HAND_PRESSURE_PALM_ROWS[1] + 1)
    .map(row => left ? row.slice(-palmCols) : row.slice(0, palmCols));
  const stripGrid = displayGrid.slice(HAND_PRESSURE_STRIP_ROWS[0], HAND_PRESSURE_STRIP_ROWS[1] + 1);
  const max = handPressureGridMax([...palmGrid, ...stripGrid]);
  const threshold = rawCounts ? 1 : Math.max(HAND_PRESSURE_RESIDUAL_MIN_COUNT,
    Math.ceil(max * HAND_PRESSURE_PAD_MIN_FRACTION));
  const siteOf = (row, rawCol) => HAND_PRESSURE_SITES.find(
    (site) => site.row === row && rawCol >= site.cols[0] && rawCol <= site.cols[1]) || null;
  /* Metric radius scaled by the raw count, capped by the local taxel pitch so two neighbouring
     taxels stay two pads. */
  const radiusOf = (region, value, pitchM) => {
    const bounds = HAND_PRESSURE_PAD_RADIUS_M[region];
    const level = max > 0 ? Math.min(1, Math.max(0, value / max)) : 0;
    const cap = pitchM ? pitchM * HAND_PRESSURE_PAD_PITCH_FRACTION : bounds[1];
    return Math.min(bounds[0] + (bounds[1] - bounds[0]) * level, cap);
  };
  const mid = (bounds) => bounds[0] + (bounds[1] - bounds[0]) / 2;
  const candidates = [];
  let above = 0, unplaceable = 0;
  for (const [finger, columns] of Object.entries(HAND_PRESSURE_COLS)) {
    const fingerGeometry = geometry.fingers[finger];
    for (let row = HAND_PRESSURE_STRIP_ROWS[0]; row <= HAND_PRESSURE_STRIP_ROWS[1]; row++) {
      for (let c = columns[0]; c <= columns[1]; c++) {
        const value = cell(row, c);
        if (value < threshold) continue;
        above += 1;
        if (!fingerGeometry) { unplaceable += 1; continue; }
        const at = fingerGeometry.pointAt((row - HAND_PRESSURE_STRIP_ROWS[0] + 0.5) / stripRows);
        const centre = fingerGeometry.lateral
          ? plus(at.point, times(fingerGeometry.lateral,
              (c - mid(columns)) * fingerGeometry.columnPitchM))
          : at.point;
        const half = fingerGeometry.rowPitchM * 0.45;
        candidates.push({
          region: 'finger', finger, row, column: c, rawColumn: rawColumn(c), value,
          site: siteOf(row, rawColumn(c)), centre,
          axis: [sub(centre, times(at.tangent, half)), plus(centre, times(at.tangent, half))],
          radiusM: radiusOf('finger', value,
            Math.min(fingerGeometry.columnPitchM || Infinity, fingerGeometry.rowPitchM)),
        });
      }
    }
  }
  /* The palm's own display lattice: one pad per band, carrying that band's maximum. */
  const rowBands = handPressureBands(palmRows, HAND_PRESSURE_PALM_BANDS.rows);
  const colBands = handPressureBands(palmCols, HAND_PRESSURE_PALM_BANDS.cols);
  let palmMax = 0, palmBandsAbove = 0;
  for (const [r0, r1] of rowBands) {
    for (const [c0, c1] of colBands) {
      let value = 0;
      for (let row = r0; row <= r1; row++) {
        for (let col = c0; col <= c1; col++) {
          const count = cell(HAND_PRESSURE_PALM_ROWS[0] + row, HAND_PRESSURE_PALM_COLS[0] + col);
          value = Math.max(value, count);
          if (count >= threshold) above += 1;
        }
      }
      if (value > palmMax) palmMax = value;
      if (value < threshold) continue;
      palmBandsAbove += 1;
      if (!geometry.palm) { unplaceable += 1; continue; }
      const centre = geometry.palm.pointAt((mid([r0, r1]) + 0.5) / palmRows,
        (mid([c0, c1]) + 0.5) / palmCols);
      const half = geometry.palm.rowBandPitchM * 0.45;
      candidates.push({
        region: 'palm', finger: 'wrist', row: null, column: null, rawColumn: null,
        band: { rows: [r0 + HAND_PRESSURE_PALM_ROWS[0], r1 + HAND_PRESSURE_PALM_ROWS[0]], cols: [c0, c1] },
        value, site: null, centre,
        axis: [sub(centre, times(geometry.palm.rowAxis, half)),
               plus(centre, times(geometry.palm.rowAxis, half))],
        radiusM: radiusOf('palm', value,
          Math.min(geometry.palm.rowBandPitchM, geometry.palm.colBandPitchM)),
      });
    }
  }
  /* Strongest first: the cap keeps the strongest pads, and the number it dropped is reported
     instead of disappearing silently. */
  const ranked = candidates.slice().sort((a, b) => b.value - a.value);
  const pads = ranked.slice(0, HAND_PRESSURE_PAD_MAX);
  pads.forEach((pad, i) => { pad.label = i < HAND_PRESSURE_LABEL_MAX; });
  const fingerCounts = {};
  let palmPads = 0;
  for (const pad of pads) {
    if (pad.region === 'palm') { palmPads += 1; continue; }
    fingerCounts[pad.finger] = (fingerCounts[pad.finger] || 0) + 1;
  }
  return {
    pads, max, threshold, side: side || null, available: true, baseline_ready: Boolean(baseline),
    rawCounts,
    raw_max: rawMax, baseline_max: baseline ? handPressureGridMax(baseline) : null,
    cells, above, drawn: pads.length, suppressed: Math.max(0, ranked.length - pads.length),
    unplaceable, palmMax, palmBandsAbove, palmPads, fingerCounts,
    top: pads.length ? pads[0] : null,
    labelled: pads.filter((pad) => pad.label).length,
  };
}

const clamp01 = (v) => v < 0 ? 0 : (v > 1 ? 1 : v);

function handPressureGrid() {
  const grid = (state && state.glove && state.glove.pressure) || null;
  if (!Array.isArray(grid) || grid.length !== HAND_PRESSURE_GRID[0]) return null;
  if (!Array.isArray(grid[0]) || grid[0].length !== HAND_PRESSURE_GRID[1]) return null;
  return grid;
}

/* The resting zero reference for the grid above, captured by the operator's 「采集静置基线 · 3 秒」
   action and delivered with /api/state. It is the per-cell rest median in the *raw* frame (the
   left-hand column mirroring happens after the subtraction, exactly where the raw grid's own
   mirroring happens). Absent means absent: without it the layer cannot separate a worn glove's own
   offset from contact, and it says so instead of drawing that offset as load. */
function handPressureBaseline() {
  const baseline = (state && state.glove && state.glove.pressure_baseline) || null;
  if (!Array.isArray(baseline) || baseline.length !== HAND_PRESSURE_GRID[0]) return null;
  if (!Array.isArray(baseline[0]) || baseline[0].length !== HAND_PRESSURE_GRID[1]) return null;
  return baseline;
}

/* Raw grid minus the resting baseline, clamped at zero, in the raw frame. Measured on the recorded
   2026-09-19 rest capture (glove worn, nothing touched): the raw grid reached 59 with 58 cells at or
   above 2, so a threshold on raw counts drew contact pads on a hand that was touching nothing. */
function handPressureResidualGrid(grid = handPressureGrid(), baseline = handPressureBaseline()) {
  if (!grid || !baseline) return null;
  return grid.map((row, r) => row.map(
    (value, c) => Math.max(0, (Number(value) || 0) - (Number(baseline[r][c]) || 0))));
}

/* Largest raw count in the grid. The grid stays live while the EMF finger pose block is dead, so the
   no-pose branch has to be able to say how much load it is carrying in words: the 3D layer cannot be
   drawn without nodes, and a flat grid is not what this viewport is for. */
function handPressureGridMax(grid) {
  let maximum = 0;
  for (const row of grid) {
    for (const value of row) {
      const number = Number(value);
      if (isFinite(number) && number > maximum) maximum = number;
    }
  }
  return maximum;
}

function tactileColor(value, max) {
  const t = max > 0 ? clamp01(value / max) : 0;
  const r = Math.round(64 + 191 * t), g = Math.round(140 - 78 * t), b = Math.round(228 - 186 * t);
  return 'rgb(' + r + ',' + g + ',' + b + ')';
}

function drawPressureCylinder(ctx, a, b, lengthM, radiusPx, color, alpha) {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const lengthPx = Math.hypot(dx, dy);
  const scale = (Math.abs(a[3]) + Math.abs(b[3])) / 2 || 1;
  const sin = lengthM > 0 ? Math.min(1, lengthPx / (lengthM * scale)) : 1;
  const squash = Math.sqrt(Math.max(0, 1 - sin * sin));
  const angle = lengthPx > 0.01 ? Math.atan2(dy, dx) : 0;
  const perp = lengthPx > 0.01 ? [-dy / lengthPx, dx / lengthPx] : [0, 1];
  ctx.save();
  // body: the silhouette between the two caps
  ctx.globalAlpha = alpha;
  ctx.beginPath();
  ctx.moveTo(a[0] + perp[0] * radiusPx, a[1] + perp[1] * radiusPx);
  ctx.lineTo(b[0] + perp[0] * radiusPx, b[1] + perp[1] * radiusPx);
  ctx.lineTo(b[0] - perp[0] * radiusPx, b[1] - perp[1] * radiusPx);
  ctx.lineTo(a[0] - perp[0] * radiusPx, a[1] - perp[1] * radiusPx);
  ctx.closePath();
  ctx.fillStyle = color; ctx.fill();
  ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.stroke();
  // far cap first, near cap over it, so the tube reads as a body with a direction
  for (const [end, cap] of [[a, 0.55], [b, 1]]) {
    ctx.globalAlpha = Math.min(1, alpha * cap);
    ctx.beginPath();
    ctx.ellipse(end[0], end[1], radiusPx, radiusPx * squash, angle, 0, Math.PI * 2);
    ctx.fillStyle = color; ctx.fill();
  }
  // a highlight along one side: the shading that makes a flat silhouette read as a tube
  ctx.globalAlpha = Math.min(1, alpha * 0.45);
  ctx.strokeStyle = '#ffffff';
  ctx.lineCap = 'round';
  ctx.lineWidth = Math.max(1, radiusPx * 0.45);
  ctx.beginPath();
  ctx.moveTo(a[0] + perp[0] * radiusPx * 0.35, a[1] + perp[1] * radiusPx * 0.35);
  ctx.lineTo(b[0] + perp[0] * radiusPx * 0.35, b[1] + perp[1] * radiusPx * 0.35);
  ctx.stroke();
  ctx.restore();
}

/* The glove's own 23x20 pressure frame, attached to the pose and drawn in the same projection as
   the wireframe. Every taxel above the threshold becomes one short cylinder lying on the bone it
   belongs to (handPressurePads above places it), so the load sits on the hand in 3D instead of in a
   flat inset and several contact sites on one finger stay several pads. Radius and colour carry the
   raw count, the depth alpha and the far-to-near order come from the same projector as the
   wireframe, and the strongest pads print their number so colour is never the only carrier. Nothing
   is drawn for a taxel at or below the threshold: a zero-count tube on a clean wireframe is not a
   measurement. Raw counts from the glove, never converted to force. */
function drawPressurePadLayer(ctx, field, geometry) {
  const span = Math.max(1, field.max);
  const project = geometry.project;
  ctx.save();
  ctx.font = '10px sans-serif';
  const drawn = field.pads.map((pad) => {
    const a = project(pad.axis[0][0], pad.axis[0][1], pad.axis[0][2]);
    const b = project(pad.axis[1][0], pad.axis[1][1], pad.axis[1][2]);
    const centre = project(pad.centre[0], pad.centre[1], pad.centre[2]);
    return { pad, a, b, centre, depth: centre[2] };
  }).sort((one, two) => two.depth - one.depth);
  for (const item of drawn) {
    const { pad, a, b, centre } = item;
    const level = clamp01(pad.value / span);
    const lengthM = Math.hypot(pad.axis[1][0] - pad.axis[0][0], pad.axis[1][1] - pad.axis[0][1],
      pad.axis[1][2] - pad.axis[0][2]);
    const scale = (Math.abs(a[3]) + Math.abs(b[3])) / 2 || 1;
    const near = 1 - clamp01((centre[2] + 0.05) / 0.10);
    drawPressureCylinder(ctx, a, b, lengthM, Math.max(1.4, pad.radiusM * scale),
      tactileColor(pad.value, span), Math.min(0.95, 0.34 + 0.44 * level + 0.14 * near));
    if (!pad.label) continue;
    ctx.globalAlpha = 0.95;
    ctx.fillStyle = '#e7edf2';
    ctx.fillText(String(Math.round(pad.value)), centre[0] + 6, centre[1] - 6);
  }
  ctx.restore();
}

/* ---- job panel ---- */
let shownJobCompletion, shownQcPreview;
function renderJob(job) {
  window.renderPairedImportJob?.(job);
  if (job.stages?.preview?.status === 'complete' && job.started !== shownQcPreview) {
    shownQcPreview = job.started;
    loadSessions({afterChange:true, refreshDetail:job.session_id === selectedSessionId}).catch(() => {});
  }
  if (job.label === 'EXO 录像内参标定') window.renderExoStationJob?.(job);
  if (job.label === 'EXO 标定与对齐') window.renderExoJob?.(job);
  if (job.label === 'EXO 自动扫描') {
    window.renderExoJob?.(job);
    $('jobPanel').classList.add('hidden');
    if (job.status === 'running') return;
    const completion = job.started + ':' + job.finished;
    if (job.finished && shownJobCompletion !== completion) {
      shownJobCompletion = completion;
      if (job.session_id === selectedSessionId) refreshIntakeStatus();
    }
    return;
  }
  const p = $('jobPanel');
  if (job.status === 'running') { p.classList.remove('hidden'); $('jobTitle').textContent = job.label; $('jobText').textContent = job.message; lastJobStatus = job.status; }
  else {
    p.classList.add('hidden');
    const completion = job.finished && job.started + ':' + job.finished;
    const finishedNow = Boolean(completion && shownJobCompletion !== completion);
    if (finishedNow) shownJobCompletion = completion;
    if (job.status === 'failed' && lastJobStatus !== job.status) toast('任务失败：' + job.message, 'error');
    else if (job.status === 'complete' && finishedNow) toast(
      job.label === '整理录制数据（QC）' ? '会话已整理' : job.label + '完成');
    lastJobStatus = job.status;
    if (finishedNow) {
      if (job.status === 'complete' && job.label === '整理录制数据（QC）') notifyEgoCaptureUpdated();
      refreshAfterJob(job);
    }
  }
}
/* The 2026-10-12 report: after 「整理（QC）」 finished, the session list still said 未QC and the
   player still refused with 「没有足够的配对帧」, because the list and the selected session's
   frames were only ever fetched when the review tab was entered. A finished job now refreshes
   both, so the QC button is enough to get from 未QC to a playable, annotated session. */
async function refreshAfterJob(job) {
  try {
    await loadSessions({afterChange:true, refreshDetail:job.session_id === selectedSessionId});
    if (['准备视触复核', '整理录制数据（QC）'].includes(job.label)) {
      window.refreshContactCalibration?.({completedSession:job.session_id});
      refreshIntakeStatus();
      if (job.label === '整理录制数据（QC）') window.refreshIntakeExo?.();
    }
    if (job.label === '导入录制') await loadImports();

  } catch (e) { /* the panel already reported the job; a refresh failure is not a job failure */ }
}

/* ---- calibration tab ---- */
const BADGE = { unverified: ['未验证', 'unverified'], unmeasured: ['未测量', 'unmeasured'], device_reported_unverified: ['设备自报·未验证', 'unverified'], not_received: ['未收到', 'none'], confirmed: ['已确认', 'ok'], measured: ['已测量', 'ok'], unknown: ['未知', 'unverified'], observed: ['已观测', 'ok'], done: ['已完成', 'ok'], needs_operator: ['待你操作', 'unverified'], needs_recording: ['待录制', 'unverified'], waiting_for_device: ['待连接设备', 'unverified'], blocked_on_user_material: ['待你提供标定板', 'unverified'], blocked_on_space_points: ['依赖上一步', 'unverified'], ready: ['可执行', 'ok'] };
function badge(st) { const b = BADGE[st] || [st || '未知', 'none']; return `<span class="badge ${b[1]}">${b[0]}</span>`; }
function eyeLabel(v) { return { left: '物理左目', right: '物理右目', unknown: '未确认' }[v] || '未确认'; }
async function loadCalibration() {
  try {
    const cal = await api('/api/calibration');
    const ident = cal.identity || {};
    const streams = cal.streams || {};
    const eyeOf = (cal.physical_eye && cal.physical_eye.streams) || {};
    const items = [];
    items.push(['双目相机身份', ident.name ? `${ident.name} · SN ${ident.serial || '—'} · 固件 ${ident.firmware || '—'} · ${ident.hardware || ''}`
      : '未连接', ident.name ? 'device_reported_unverified' : 'not_received',
      '连接后由串口协议自报（stream 1 握手）；型号信息未独立验证。']);
    // 2026-12-01 (user: 「这个似乎重复了对吗？ 删除吧」): the device-reported per-eye intrinsics are shown as the 出厂 row of
    // the #headStereoCalibration profile list; not repeated here
    const imu = cal.imu_extrinsics || {};
    items.push(['相机 IMU 外参（设备自报）', imu.status === 'device_reported_unverified'
      ? `${imu.parent_frame_id} → ${imu.child_frame_id} · |t| ${Math.hypot(...(imu.translation_m || [0, 0, 0])).toFixed(4)} m · 旋转 ${imu.rotation_angle_deg}°`
      : (imu.reason || '未收到'), imu.status, imu.note || '设备自报；本项目坐标链尚未使用。']);
    items.push(['校准标识 calibration_id', cal.calibration_id || '—',
      cal.calibration_id ? 'device_reported_unverified' : 'not_received',
      '由设备自报值内容寻址生成：值变则变，仅改排版不变。它不是厂家校准编号。']);
    items.push(['左手手套', '通道映射来源：' + cal.glove.channel_map_source, cal.glove.status, cal.glove.note]);
    $('calibPanels').innerHTML = items.map(([t, v, stt, note]) =>
      `<div class="calib-item"><h3>${t}${badge(stt)}</h3><p>${v}</p><p>${note}</p></div>`).join('');
    renderCalibWizard(cal);
    const devrep = await api('/api/devices');
    const ports = devrep.serial_ports.map(p => `${p.port} (VID ${p.vid}/PID ${p.pid}) ${p.description}`).join('; ') || '无串口设备';
    $('deviceReport').textContent = '串口设备：' + ports +
      '。双目匹配：' + (devrep.camera_match.length ? devrep.camera_match[0].port : '未发现') +
      '；手套匹配：' + (devrep.glove_match.length ? devrep.glove_match[0].port : '未发现') + '。' + devrep.virtual_cameras_note;
  } catch (e) { toast('标定状态获取失败：' + e.message); }
}

/* ---- calibration wizard: state comes from the server, never from a pressed button ---- */
function renderCalibWizard(cal) {
  if ($('eyeCheckRows')) {
    const streams = cal.streams || {};
    const previousEyes = cal.physical_eye?.previous_station_streams;
    const eyeOf = previousEyes || cal.physical_eye?.streams || {};
    $('eyeCheckRows').innerHTML = Object.keys(streams).length
      ? Object.keys(streams).map(topic => `<div class="toolbar"><label>${topic}<select data-eye-topic="${topic}">` +
          ['unknown', 'left', 'right'].map(v => `<option value="${v}"${eyeOf[topic] === v ? ' selected' : ''}>${eyeLabel(v)}</option>`).join('') +
          `</select></label></div>`).join('')
      : '<p class="muted">等待双目连接</p>';
    if (previousEyes && Object.keys(streams).length) {
      const note = document.createElement('p');
      note.className = 'muted';
      note.textContent = '已带入旧设置，保存后会绑定到这台相机。';
      $('eyeCheckRows').prepend(note);
    }
    $('submitEyeCheck').disabled = !Object.keys(streams).length;
  }
}
async function submitEyeAssignment() {
  const rows = Array.from(document.querySelectorAll('[data-eye-topic]'));
  if (!rows.length) { toast('尚未收到相机自报数据流'); return; }
  const streams = {};
  rows.forEach(r => { streams[r.dataset.eyeTopic] = r.value; });
  try {
    await post('/api/calibration/eye-assignment', { streams });
    toast('左右目对应已记录');
    await loadCalibration();
  } catch (e) { toast('提交失败：' + e.message); }
}
/* ---- declared marker table (idx -> position on the hand) + hand->vision registration ----
   The table is what turns "a tag was detected" into "the hand is here in the camera frame":
   T_cam0<-wrist = T_cam0<-marker @ T_marker<-wrist, with T_marker<-wrist taken from the row
   the operator declared. Rows are editable here; the default is ID1 = centre of the back of
   the hand, 4 cm above it, printed face out of the back (+x in wrist_local), and ID2 = 2 cm
   towards the thumb and 2 cm above the back with the printed face towards the thumb, so its
   tag plane is perpendicular to the back of the hand (+y in wrist_local). Each row shows which
   declared posture it uses, so an orientation is never carried silently. A row's quaternion is
   written in the *measured* tag frame: marker +z points into the printed face, so "printed face
   along wrist +x / +y" is a z column of -x / -y (the payload repeats this as
   marker_axis_convention). */
const MARKER_AXIS_ZH = {
  '+x': '手背外 +X', '-x': '手心侧 −X',
  '+y': '拇指侧 +Y', '-y': '小指侧 −Y',
  '+z': '指尖侧 +Z', '-z': '腕侧 −Z'
};
function esc(value) {
  return String(value == null ? '' : value)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}
function markerLayoutStatus(message, state = '') {
  const note = $('markerLayoutNote');
  note.dataset.state = state;
  note.textContent = message;
}
function markerLayoutDraft() {
  return $('markerLayoutNote').dataset.state === 'draft';
}
function markMarkerLayoutDraft() {
  markerLayoutStatus('未保存的位置修改', 'draft');
}
async function loadMarkerLayout() {
  if (!$('markerLayoutRows') || markerLayoutDraft()) return;
  try {
    const data = await api('/api/handpose/marker-layout');
    markerDefaultRow = data.default_row || null;
    markerOrientationOptions = data.orientation_options || [];
    if (!markerLayoutDraft()) renderMarkerLayout(data);
  } catch (e) {
    if (!markerLayoutDraft()) markerLayoutStatus('位置表读取失败：' + e.message, 'error');
  }
}
function renderMarkerLayout(data, draftMessage = '') {
  markerRows = data.summary?.rows || [];
  $('markerLayoutRows').innerHTML = markerRows.map(markerRowHtml).join('')
    || '<p class="marker-empty">暂无标签。可添加标签或导入位置表。</p>';
  const count = markerRows.length + ' 枚标签';
  markerLayoutStatus(draftMessage || (data.from_disk ? '已保存 · ' : '默认位置 · ') + count,
    draftMessage ? 'draft' : 'ready');
}
function markerOrientationKey(row) {
  /* Which declared posture a row's quaternion is; 'custom' means it matches none of them, so the
     row keeps its own quaternion instead of being silently rewritten to a preset. */
  const quaternion = row && row.quaternion_xyzw;
  if (!quaternion) return 'custom';
  let best = 'custom';
  let bestDelta = 1e-6;
  markerOrientationOptions.forEach(option => {
    const preset = option.quaternion_xyzw || [];
    const same = Math.abs(quaternion[0] - preset[0]) + Math.abs(quaternion[1] - preset[1]) +
      Math.abs(quaternion[2] - preset[2]) + Math.abs(quaternion[3] - preset[3]);
    const flipped = Math.abs(quaternion[0] + preset[0]) + Math.abs(quaternion[1] + preset[1]) +
      Math.abs(quaternion[2] + preset[2]) + Math.abs(quaternion[3] + preset[3]);
    if (Math.min(same, flipped) < bestDelta) { bestDelta = Math.min(same, flipped); best = option.key; }
  });
  return best;
}
function markerOrientationLabel(row) {
  const orientation = row.orientation;
  if (!orientation?.face_normal_axis_key) return '';
  const axis = orientation.face_normal_axis_key;
  const face = MARKER_AXIS_ZH[axis] || axis;
  const deviation = orientation.face_normal_off_axis_deg;
  const footprint = orientation.tag_footprint;
  let label = '码面朝向 ' + face;
  if (deviation >= 0.5) label += ' · 偏离 ' + deviation.toFixed(1) + '°';
  if (orientation.perpendicular_to_back_of_hand && footprint?.dips_below_hand_back) {
    label += ' · 标签最低边低于手背基准 ' + (-footprint.lowest_edge_x_m * 1000).toFixed(1) + ' mm';
  }
  return label;
}
function markerRowHtml(row, index) {
  const millimetres = value => value == null ? '' : +value.toFixed(4);
  const key = markerOrientationKey(row);
  const options = markerOrientationOptions.map(option =>
    '<option value="' + esc(option.key) + '"' + (option.key === key ? ' selected' : '') + '>' +
    esc(MARKER_AXIS_ZH[option.face_normal_wrist_axis] || option.label) + '</option>').join('');
  const orientation = row.orientation?.face_normal_axis_key;
  const custom = orientation ? '自定义 · ' + (MARKER_AXIS_ZH[orientation] || orientation) : '自定义姿态';
  const quaternion = (row.quaternion_xyzw || []).map(value => +value.toFixed(6)).join(', ');
  const xy = row.position_mm;
  return '<div class="marker-grid marker-row" data-marker-row="' + index + '">' +
    '<label><span class="marker-field-label">ID</span><input data-marker-field="idx" type="number" min="0" max="999" step="1" value="' + row.idx + '"></label>' +
    '<label><span class="marker-field-label">边长 mm</span><input data-marker-field="side_mm" type="number" min="5" max="500" step="any" value="' + millimetres(row.side_mm) + '"></label>' +
    ['X · 手背外','Y · 拇指','Z · 指尖'].map((label, axis) =>
      '<label><span class="marker-field-label">' + label + '</span><input data-marker-field="' +
      ['x_mm','y_mm','z_mm'][axis] + '" type="number" step="any" value="' + millimetres(xy[axis]) + '"></label>').join('') +
    '<label><span class="marker-field-label">姿态</span><select data-marker-field="orientation">' + options +
    '<option value="custom"' + (key === 'custom' ? ' selected' : '') + '>' + esc(custom) + '</option></select></label>' +
    '<button type="button" class="small quiet" data-marker-more aria-expanded="false" aria-controls="markerRowMore' + index + '">详情</button>' +
    '<div class="marker-row-more" id="markerRowMore' + index + '" hidden>' +
    '<p data-marker-orientation-text>' + esc(markerOrientationLabel(row) || (quaternion ? '四元数 ' + quaternion : '')) + '</p>' +
    '<label>备注<input data-marker-field="note" value="' + esc(row.note) + '"></label>' +
    '<div class="marker-actions"><a class="small" data-marker-print href="' + capturePath(row.print_url) +
    '" target="_blank" rel="noopener">打印标签 PNG</a>' +
    '<button type="button" class="small quiet danger" data-marker-remove="' + index + '">移除标签</button></div></div></div>';
}
function markerPresetQuaternion(key) {
  const option = markerOrientationOptions.find(item => item.key === key);
  return option ? option.quaternion_xyzw : null;
}
function readMarkerRows() {
  const holders = Array.from($('markerLayoutRows').querySelectorAll('[data-marker-row]'));
  return holders.map(holder => {
    const field = (name) => {
      const box = holder.querySelector('[data-marker-field="' + name + '"]');
      return box ? box.value : '';
    };
    const previous = markerRows[+holder.dataset.markerRow] || {};
    const key = field('orientation') || 'custom';
    return {
      idx: Math.trunc(parseFloat(field('idx'))),
      side_m: (parseFloat(field('side_mm')) || 0) / 1000,
      position_m: ['x_mm', 'y_mm', 'z_mm'].map(name => (parseFloat(field(name)) || 0) / 1000),
      quaternion_xyzw: markerPresetQuaternion(key) || previous.quaternion_xyzw ||
        (markerDefaultRow && markerDefaultRow.quaternion_xyzw) || [0, 0, 1, 0],
      note: field('note') || ''
    };
  });
}
async function saveMarkerLayout() {
  const rows = readMarkerRows();
  if (!rows.length) return toast('至少需要一行标记位置');
  try {
    const stored = await post('/api/handpose/marker-layout',
      { layout: { frame: 'wrist_local', markers: rows } });
    renderMarkerLayout(stored);
  } catch (e) { toast('保存失败：' + e.message); }
}
async function importMarkerLayout(file) {
  try {
    const layout = JSON.parse(await file.text());
    if (layout?.frame !== 'wrist_local' || !Array.isArray(layout.markers) || !layout.markers.length) {
      throw new Error('请选择包含标记且坐标系为 wrist_local 的位置表');
    }
    const ids = new Set();
    const isVector = (value, length) =>
      Array.isArray(value) && value.length === length && value.every(Number.isFinite);
    const rows = layout.markers.map((row, index) => {
      const { idx, side_m, position_m, quaternion_xyzw, note } = row || {};
      if (!Number.isInteger(idx) || idx < 0 || idx > 999 || ids.has(idx) ||
          !Number.isFinite(side_m) || side_m < 0.005 || side_m > 0.5 ||
          !isVector(position_m, 3) || position_m.some(value => Math.abs(value) > 1) ||
          !isVector(quaternion_xyzw, 4) || Math.abs(Math.hypot(...quaternion_xyzw) - 1) > 0.01) {
        throw new Error('第 ' + (index + 1) + ' 行的 ID、边长、位置或四元数无效');
      }
      ids.add(idx);
      return { idx, side_m, side_mm: side_m * 1000,
        position_m, position_mm: position_m.map(value => value * 1000), quaternion_xyzw,
        note: typeof note === 'string' ? note : '', print_url: '/api/handpose/marker.png?idx=' + idx };
    });
    renderMarkerLayout({ summary: { rows } }, '已导入 ' + rows.length + ' 枚标签 · 待保存');
  } catch (error) {
    toast('导入位置表失败：' + error.message);
  }
}
function addMarkerLayoutRow() {
  const rows = readMarkerRows();
  const ids = new Set(rows.map(row => row.idx));
  let idx = 1;
  while (ids.has(idx)) idx++;
  if (idx > 999) return toast('标签 ID 已用完');
  const last = rows.at(-1) || { side_m: 0.06, position_m: [0.04, 0, 0.06] };
  const row = { idx, side_mm: last.side_m * 1000, position_mm: last.position_m.map(v => v * 1000),
    quaternion_xyzw: markerPresetQuaternion('back_normal') || markerDefaultRow?.quaternion_xyzw || [0, 0, 1, 0],
    print_url: '/api/handpose/marker.png?idx=' + idx };
  const holder = $('markerLayoutRows');
  holder.querySelector('.marker-empty')?.remove();
  holder.insertAdjacentHTML('beforeend', markerRowHtml(row, markerRows.length));
  markerRows.push(row);
  holder.lastElementChild.querySelector('[data-marker-field="idx"]').focus();
  markMarkerLayoutDraft();
}
async function runMarkerCalibration(useSessionFrame) {
  const payload = {};
  if (useSessionFrame) {
    const id = $('markerCalibrationSession').value;
    if (!id) return;
    payload.session_id = id;
  }
  const box = $('markerCalibResult');
  box.hidden = false;
  box.dataset.state = '';
  $('markerCalibDetails').hidden = true;
  $('markerCalibDetails').open = false;
  $('markerCalibSummary').textContent = markerLayoutDraft()
    ? '正在标定，使用已保存的位置表…' : '正在检测 AprilTag 并计算位姿…';
  try {
    const report = await post('/api/handpose/marker-calibrate', payload);
    renderMarkerRegistration(report);
  } catch (e) {
    box.dataset.state = 'error';
    $('markerCalibSummary').textContent = '标定未完成：' + e.message;
  }
}
function renderMarkerRegistration(report) {
  const box = $('markerCalibResult');
  const agreement = report.agreement || {};
  const lines = [];
  lines.push('图像来源：' + report.source_image + ' · 检测到 ' + (report.estimate_count || 0) + ' 枚声明标记');
  lines.push('一致性：' + agreement.status + ' — ' + (agreement.reason || ''));
  (report.estimates || []).forEach(estimate => {
    const wrist = estimate.wrist_pose_cam0 || {};
    const t = (wrist.translation_m || []).map(v => (v * 1000).toFixed(1)).join(', ');
    lines.push('  IDX ' + estimate.idx + '：手原点在 cam0 = [' + t + '] mm · 重投影 ' +
      (estimate.reprojection_error_px == null ? '—' : estimate.reprojection_error_px.toFixed(3)) +
      ' px · 声明位置 [' + estimate.declared_position_m.map(v => (v * 1000).toFixed(0)).join(', ') + '] mm');
  });
  if ((report.undeclared_ids || []).length) {
    lines.push('检测到但未声明：' + report.undeclared_ids.join(', ') + '（不会自动匹配到任何行）');
  }
  if ((report.missing_ids || []).length) {
    lines.push('已声明但未检测到：' + report.missing_ids.join(', ') + '（不给位姿）');
  }
  lines.push('相机：' + JSON.stringify(report.camera || {}));
  (report.notes || []).forEach(note => lines.push('· ' + note));
  lines.push('记录文件：' + (report.record_path || '—'));
  const outcomes = {
    no_marker: '未检测到已登记的标签',
    single_marker_no_cross_check: '检测到 1 枚标签，无法交叉核对',
    consistent: '检测到 ' + report.estimate_count + ' 枚标签，位姿一致',
    disagree: '检测到 ' + report.estimate_count + ' 枚标签，位姿不一致'
  };
  box.dataset.state = agreement.status === 'consistent' ? 'ready' : 'warning';
  $('markerCalibSummary').textContent = outcomes[agreement.status] || '已生成标定结果';
  $('markerCalibLog').textContent = lines.join('\n');
  $('markerCalibDetails').hidden = false;
}

/* ---- sessions / review / export ---- */
let sessionDirectoryRequest = null;
let sessionDirectoryLoaded = false;
let sessionDirectoryChanged = false;

function refreshSessionDirectory(afterChange) {
  if (sessionDirectoryRequest) {
    if (afterChange) sessionDirectoryChanged = true;
    return sessionDirectoryRequest;
  }
  const button = $('refreshSessions');
  button.disabled = true;
  button.textContent = '刷新中…';
  $('sessionTable').setAttribute('aria-busy', 'true');
  sessionDirectoryRequest = (async () => {
    let rows;
    do {
      sessionDirectoryChanged = false;
      rows = await api('/api/sessions');
      // A save or completed job may have changed the directory during this read.
    } while (sessionDirectoryChanged);
    if (!Array.isArray(rows)) throw new Error('录制目录响应格式有误');
    sessions = rows.filter(session => session.status !== 'recording');
    const previous = selectedSessionId;
    if (requestedReviewSession) {
      selectedSessionId = requestedReviewSession;
      requestedReviewSession = null;
    }
    if (!sessions.some(session => session.session_id === selectedSessionId)) selectedSessionId = '';
    if (previous !== selectedSessionId) resetReview();
    sessionDirectoryLoaded = true;
    renderSessionTable();
    syncSessionPickers();
    window.capturePathSettings?.setSessions(sessions.filter(session => !session.readonly));
  })().catch(error => {
    $('sessionCount').textContent = sessionDirectoryLoaded ? sessions.length + ' 条 · 刷新失败' : '加载失败';
    throw error;
  }).finally(() => {
    sessionDirectoryRequest = null;
    button.disabled = false;
    button.textContent = '刷新';
    $('sessionTable').setAttribute('aria-busy', 'false');
  });
  return sessionDirectoryRequest;
}

async function loadSessions({refreshDetail = false, afterChange = false} = {}) {
  await refreshSessionDirectory(afterChange);
  if (!$('quality').hidden && (refreshDetail || qualitySessionId !== selectedSessionId))
    await loadQualityDetail(selectedSessionId);
  if ($('review').classList.contains('active') &&
      (refreshDetail || reviewSessionId !== selectedSessionId || pendingReviewSegment)) {
    await loadSessionDetail(selectedSessionId);
  }
}

function syncSessionPickers() {
  const calibration = $('calibSyncSession');
  const previousCalibration = calibration.value;
  if ($('sessionSelect').value !== selectedSessionId) $('exportReceipt').hidden = true;
  for (const picker of ['sessionSelect', 'reviewSession', 'calibSyncSession', 'qualitySession', 'markerCalibrationSession']) {
    const select = $(picker);
    const selection = picker === 'markerCalibrationSession' ? (select.value || selectedSessionId) : selectedSessionId;
    select.replaceChildren(new Option('选择录制', ''));
    // Imported recordings are listed read-only; they never enter intake, QC or export.
    for (const session of sessions.filter(row => !row.readonly)) {
      const name = session.name || session.session_id;
      const label = picker === 'sessionSelect' ? name
        : [name, session.capture_mode === 'quick' ? null : session.object_id,
           Number(session.duration_s || 0).toFixed(1) + ' s'].filter(Boolean).join(' · ');
      const option = new Option(label, session.session_id);
      option.dataset.processed = String(Boolean(session.processed));
      select.add(option);
    }
    select.value = selection;
    if (!select.value) select.value = '';
  }
  $('useSessionFrame').disabled = !$('markerCalibrationSession').value;
  if (calibration.value !== previousCalibration) updateIntakeProceed();
  window.refreshExoReadiness?.();
}
const directoryExportIds = new Set();
let directoryExportBusy = false;
function updateDirectoryExportButton() {
  const button = $('exportSelectedRecordings');
  button.disabled = directoryExportBusy || !directoryExportIds.size;
  button.textContent = directoryExportBusy ? '正在导出…' :
    '导出所选录制 ZIP' + (directoryExportIds.size ? '（' + directoryExportIds.size + '）' : '');
}
$('exportSelectedRecordings').addEventListener('click', async () => {
  if (directoryExportBusy || !directoryExportIds.size) return;
  const chosen = sessions.filter(row => !row.readonly && directoryExportIds.has(row.session_id));
  directoryExportBusy = true;
  renderSessionTable();
  const receipts = $('directoryExportReceipts');
  receipts.replaceChildren();
  try {
    for (const [index, row] of chosen.entries()) {
      const line = document.createElement('p');
      const label = row.name || row.session_id;
      line.textContent = '正在导出 ' + (index + 1) + '/' + chosen.length + ' · ' + label;
      receipts.append(line);
      try {
        const result = await api('/api/export?' + new URLSearchParams({id:row.session_id}));
        line.textContent = label + ' · ' + result.export_path + ' · ' + fmtBytes(result.bytes);
        directoryExportIds.delete(row.session_id);
      } catch (error) {
        line.textContent = label + ' · 导出失败 · ' + error.message;
      }
    }
  } finally {
    directoryExportBusy = false;
    renderSessionTable();
  }
});

function renderSessionTable() {
  if (!sessionDirectoryLoaded) return;
  $('sessionCount').textContent = sessions.length + ' 条';
  const exportable = new Set(sessions.filter(row => !row.readonly).map(row => row.session_id));
  for (const id of directoryExportIds) if (!exportable.has(id)) directoryExportIds.delete(id);
  updateDirectoryExportButton();
  const root = $('sessionTable');
  const focused = root.contains(document.activeElement)
    ? {id:document.activeElement.dataset.sessionId, view:document.activeElement.dataset.view}
    : null;
  const rows = sessions.map(session => {
    const row = document.createElement('div');
    row.className = 'session-entry';
    row.dataset.recordingId = session.session_id;
    const details = document.createElement('div');
    details.className = 'session-entry-details';
    const title = document.createElement('strong');
    title.textContent = session.name || session.session_id;
    title.title = session.session_id;
    const detail = document.createElement('span');
    detail.className = 'muted';
    const duration = Number(session.duration_s || 0).toFixed(1) + ' s';
    detail.textContent = session.capture_mode === 'quick' ? duration
      : [session.object_id, session.scene_id, session.split, duration].filter(Boolean).join(' · ');
    const status = document.createElement('span');
    const qcStatus = session.qc_job?.status;
    const qcLabel = {running:'整理中', interrupted:'整理中断', cancelled:'整理已取消', failed:'整理失败'}[qcStatus];
    status.textContent = session.readonly ? '导入录制 · ' + (session.segmentCount || 0) + ' 个已登记片段'
      : qcLabel || (session.processed ? (session.reviewed ? '已复核' : '已整理') : '待整理');
    status.className = 'tag';
    const actions = document.createElement('div');
    actions.className = 'session-entry-actions';
    const views = session.readonly ? (session.segmentCount ? [['workflow','在工作流中打开']] : [])
      : session.processed
      ? [['intake','导入与复核'], ['quality','整理详情'], ['review','选段与交接']]
      : playableRecording(session)
      ? [['intake','导入与复核'], ['quality','质量检查'], ['review','回放与曲线']]
      : [['intake','导入与复核'], ['quality','质量检查']];
    if (!session.readonly || session.origin === 'touchscale_rgbd') views.push(['delete','删除']);
    for (const [view, label] of views) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = view === 'review' && session.processed ? 'small primary' : 'small';
      if (view === 'delete') button.classList.add('quiet', 'danger');
      button.dataset.sessionId = session.session_id;
      button.dataset.view = view;

      button.setAttribute('aria-label', label + ' · ' + session.session_id);
      button.textContent = label;
      actions.append(button);
    }
    details.append(title, detail, status);
    if (session.qr_alignment || session.auto_qr_sync) {
      const qr = document.createElement('span');
      qr.className = 'tag';
      qr.textContent = qrSummary(session.qr_alignment) || '二维码待扫描';
      details.append(qr);
    }
    if (!session.readonly) {
      const label = document.createElement('label');
      const box = document.createElement('input');
      box.type = 'checkbox';
      box.disabled = directoryExportBusy;
      box.checked = directoryExportIds.has(session.session_id);
      box.setAttribute('aria-label', '选择导出 · ' + (session.name || session.session_id));
      box.addEventListener('change', () => {
        if (box.checked) directoryExportIds.add(session.session_id);
        else directoryExportIds.delete(session.session_id);
        updateDirectoryExportButton();
      });
      label.append(box, '选择导出');
      actions.prepend(label);
    }
    row.append(details, actions);
    return row;
  });
  if (!rows.length) {
    const empty = document.createElement('p');
    empty.className = 'muted';
    empty.textContent = '保存或导入后，会话会显示在这里。';
    rows.push(empty);
  }

  root.replaceChildren(...rows);
  if (focused) {
    [...root.querySelectorAll('button')].find(button => button.dataset.sessionId === focused.id &&
      button.dataset.view === focused.view)?.focus({preventScroll:true});
  }
}

function resetReview() {
  reviewLoadGeneration++;
  policyRequest++;
  reviewSessionId = '';
  reviewTimeS = null;
  reviewFrameIndex = -1;
  reviewFrames = [];
  reviewStereoCache = null;
  reviewQuality = null;
  reviewActiveRanges = [];
  reviewOperatorMarks = [];
  reviewSegments = [];
  supersededReviewRanges = [];
  resetReviewTimeline();
  reviewHasAutomatic = false;
  selectedReviewRange = null;
  reviewFirst = 0;
  reviewLast = -1;
  reviewTouchCurves = [];
  reviewTouchSuggestions = [];
  reviewTouchBands = [];
  currentTouchBand = null;
  reviewJoinTarget = null;
  $('reviewSuggestionProgress').hidden = true;
  $('reviewOpenJoined').hidden = true;
  reviewEventView?.clear();
  resetManualEvents();
  $('reviewAnnotations').open = false;
  $('reviewPolicy').open = false;
  $('reviewAutomaticEvents').open = false;
  $('reviewManualEvents').open = false;
  $('reviewGloveDetails').open = false;
  $('reviewToolExtras').open = false;
  $('loaderResult').textContent = '';
  $('loaderResult').classList.remove('show');
  renderReviewExo([]);
  stopReviewPlayback();
  showReviewFrame(-1);
  updateReviewActions();
}
async function chooseSession(id, view, name = null) {
  if (id && !sessions.some(session => session.session_id === id)) await loadSessions();
  if (id && !sessions.some(session => session.session_id === id)) {
    toast('在录制目录找不到这条录制。');
    return;
  }
  if (selectedSessionId !== id) resetReview();
  selectedSessionId = id;
  pendingReviewSegment = name ? {session:id, name} : null;
  syncSessionPickers();
  renderSessionTable();
  await showCaptureTab(view);
}
async function openQuality(id) {
  if (!id) return;
  await chooseSession(id, 'quality');
  if (selectedSessionId === id) $('qualityTitle').focus();
}
function updateIntakeProceed() {
  const current = intakeStatus?.session_id === selectedSessionId;
  $('calibOpenSnapshot').disabled = !current || intakeStatus.needs_review || intakeStatus.exo_pending ||
    Boolean(window.intakeExoDirty?.());
  if (!$('quality').hidden) renderQualityJob(state?.job);
}

async function refreshIntakeStatus() {
  const id = selectedSessionId;
  const request = ++intakeGeneration;
  const proceed = $('calibOpenSnapshot');
  const materials = $('intakeMaterials');
  const record = sessions.find(session => session.session_id === id);
  materials.hidden = !record;
  $('intakeEmpty').hidden = Boolean(record);
  if ((materials.dataset.sessionId || '') !== id) {
    materials.dataset.sessionId = id;
    $('exoDiagnostics').open = false;
    $('intakeLegacyContact').hidden = true;
    $('intakeSummary').textContent = id ? '正在读取录制设置…' : '';
  }
  if (intakeStatus?.session_id !== id) {
    intakeStatus = null;
    proceed.disabled = true;
  }
  if (!id) {
    $('intakeSummary').textContent = '';
    return;
  }
  try {
    const result = await api('/api/intake?' + new URLSearchParams({id}));
    if (request !== intakeGeneration || id !== selectedSessionId) return;
    intakeStatus = result;
    $('intakeLegacyContact').hidden = !result.needs_review;
    $('intakeSummary').textContent = result.timing_profile_error ? '对时档案读取失败'
      : result.timing_profile_version != null ? '已绑定对时档案 V' + result.timing_profile_version
      : '未绑定对时档案';
    const evidence = result.exo_results.map(row => [row.role.toUpperCase(), [
      row.clock_mode === 'offset_only' ? '仅估计时差' : null,
      Number.isFinite(row.residual_ms) ? '对时残差 ' + row.residual_ms.toFixed(1) + ' ms' : '已对时',
      Number.isFinite(row.holdout_rms_px) ? '桌面标定 RMS ' + row.holdout_rms_px.toFixed(2) + ' px' : null
    ].filter(Boolean).join(' · ')]);
    if (result.tactile_status) evidence.push(['视触校准', result.tactile_status === 'applied'
      ? '已应用到正式任务' : '沿用已有时间依据']);
    renderFacts('qcIntakeFacts', evidence);
    $('qcIntakeFacts').hidden = !evidence.length;
    updateIntakeProceed();
  } catch (error) {
    if (request !== intakeGeneration) return;
    $('intakeLegacyContact').hidden = true;
    $('intakeSummary').textContent = error.message;
    $('qcJobMessage').textContent = error.message;
    proceed.disabled = true;
  }
}
async function openIntake(id) {
  await chooseSession(id, 'intake');
}
async function openSessionReview(id, name = null) {
  await chooseSession(id, 'review', name);
}
const recordingDeleteDialog = $('recordingDeleteDialog');
const recordingDeleteConfirm = $('recordingDeleteConfirm');
const recordingDeleteCancel = $('recordingDeleteCancel');
let recordingDeletion = null;

function positionRecordingDeleteDialog() {
  const frame = window.frameElement;
  if (!frame || !recordingDeleteDialog.open) return;
  const rect = frame.getBoundingClientRect();
  const first = Math.max(0, -rect.top);
  const last = Math.min(window.innerHeight, window.parent.innerHeight - rect.top);
  if (last <= first) return;
  recordingDeleteDialog.style.setProperty('--recording-delete-top', (first + last) / 2 + 'px');
  recordingDeleteDialog.style.setProperty('--recording-delete-height', Math.max(1, last - first - 24) + 'px');
}

async function loadRecordingDeleteImpact(request) {
  recordingDeleteConfirm.disabled = true;
  request.signature = null;
  $('recordingDeleteImpact').textContent = '正在核对关联片段…';
  try {
    const impact = await api(request.path + '-impact?id=' + encodeURIComponent(request.id), {cache:'no-store'});
    if (recordingDeletion !== request) return;
    request.signature = impact.signature;
    $('recordingDeleteImpact').textContent = impact.segmentCount
      ? '同时从工作流移除 ' + impact.segmentCount + ' 个片段及其结果入口。'
      : '此录制没有已登记的工作流片段。';
    recordingDeleteConfirm.disabled = false;
  } catch (error) {
    if (recordingDeletion === request) $('recordingDeleteImpact').textContent = error.message;
  }
}

function deleteSessionById(id) {
  const session = sessions.find(row => row.session_id === id);
  if (!session || recordingDeleteDialog.open) return;
  const request = {id, path: session.readonly ? '/api/session/import-delete' : '/api/session/delete',
                   signature:null, submitting:false};
  recordingDeletion = request;
  $('recordingDeleteName').textContent = session.name || id;
  $('recordingDeleteError').hidden = true;
  recordingDeleteCancel.disabled = false;
  recordingDeleteConfirm.textContent = '确认删除';
  stopReviewPlayback();
  recordingDeleteDialog.showModal();
  positionRecordingDeleteDialog();
  recordingDeleteCancel.focus();
  void loadRecordingDeleteImpact(request);
}

recordingDeleteCancel.addEventListener('click', () => recordingDeleteDialog.close());
recordingDeleteDialog.addEventListener('cancel', event => {
  if (recordingDeletion?.submitting) event.preventDefault();
});
recordingDeleteDialog.addEventListener('close', () => {
  if (!recordingDeleteDialog.open) recordingDeletion = null;
});
if (window.frameElement) {
  window.parent.addEventListener('scroll', positionRecordingDeleteDialog, {passive:true});
  window.parent.addEventListener('resize', positionRecordingDeleteDialog);
}
$('recordingDeleteForm').addEventListener('submit', async event => {
  event.preventDefault();
  const request = recordingDeletion;
  if (!request?.signature || request.submitting) return;
  request.submitting = true;
  recordingDeleteConfirm.disabled = true;
  recordingDeleteCancel.disabled = true;
  recordingDeleteConfirm.textContent = '正在删除…';
  $('recordingDeleteError').hidden = true;
  try {
    await post(request.path, {session_id:request.id, signature:request.signature});
  } catch (error) {
    $('recordingDeleteError').textContent = error.message;
    $('recordingDeleteError').hidden = false;
    recordingDeleteConfirm.textContent = '确认删除';
    recordingDeleteCancel.disabled = false;
    request.submitting = false;
    void loadRecordingDeleteImpact(request);
    return;
  }
  recordingDeleteDialog.close();
  notifyEgoCaptureUpdated();
  toast('录制已移至回收目录');
  try {
    await loadSessions({afterChange:true});
  } catch (error) {
    toast('已移除录制，刷新目录失败。' + error.message);
  }
});

let reviewLoadGeneration = 0, reviewEventView = null, reviewTouchCurves = [], visibleReviewTouchCurves = [];
let reviewTouchEvents = {events:[], intervals:[]};
let reviewTouchSuggestions = [], reviewTouchBands = [], currentTouchBand = null;
let reviewJoinTarget = null, supersededReviewRanges = [];
let changingReviewSegment = false;
let reviewSuggestionEvidence = null, registeringSuggestion = false, reviewSuggestionSettings = null;
async function loadSessionDetail(id) {
  const generation = ++reviewLoadGeneration;
  window.guidedCapture?.openArchive(id);
  $('reviewEmpty').hidden = Boolean(id);
  $('reviewEmpty').textContent = '从上方选择一条录制。';
  $('reviewStartQuality').hidden = true;
  if (!id) {
    $('reviewContent').hidden = true;
    $('sessionSummary').textContent = '选择录制后可以复查双目、触觉和事件。';
    return;
  }
  if (!playableRecording(sessions.find(record => record.session_id === id))) {
    $('reviewContent').hidden = true;
    $('reviewEmpty').hidden = false;
    $('reviewEmpty').textContent = '这条会话尚未整理。';
    $('sessionSummary').textContent = '';
    $('reviewStartQuality').hidden = false;
    return;
  }
  const position = reviewSessionId === id ? reviewTimeS : null;
  if (reviewSessionId !== id) {
    $('reviewContent').hidden = true;
    $('sessionSummary').textContent = '正在读取录制…';
  }
  try {
    const detail = await api('/api/session?' + new URLSearchParams({view:'review', id}));
    if (generation !== reviewLoadGeneration || id !== selectedSessionId) return;
    if (reviewSessionId !== id) {
      reviewSuggestionEvidence = null;
      reviewPublications = new Map();
      $('reviewSuggestionStatus').textContent = '';
    }
    reviewSessionId = id;
    reviewQuality = detail.quality;
    reviewTouchCurves = detail.touch_curves || (detail.touch_curve ? [detail.touch_curve] : []);
    reviewDuration = Number(detail.metadata?.duration_s) || 0;
    reviewTaskRange = detail.task_range || null;
    reviewActiveRanges = detail.active_ranges ?? [reviewTaskRange || [0, reviewDuration]];
    reviewOperatorMarks = detail.operator_marks || [];
    supersededReviewRanges = detail.superseded_segment_ranges || [];
    $('reviewContactCalibration').hidden = !detail.metadata?.contact_calibration;
    const hands = detail.metadata?.glove_sides || ['left'];
    const handPicker = $('recordedPressureHand');
    for (const option of handPicker.options) option.disabled = !hands.includes(option.value);
    if (!hands.includes(handPicker.value) || position === null) handPicker.value = hands[0];
    $('recordedPressureHandField').hidden = !hands.includes('right');
    const suggestionPicker = $('reviewSuggestionHand');
    for (const option of suggestionPicker.options) option.disabled = !hands.includes(option.value);
    if (!hands.includes(suggestionPicker.value) || position === null) suggestionPicker.value = hands[0];
    $('reviewSuggestionHandField').hidden = hands.length < 2;
    reviewHasAutomatic = hands.some(hand => hand === 'left' || hand === 'right');
    $('reviewAutomaticEvents').hidden = !reviewHasAutomatic;
    $('reviewTouchEventSide').hidden = hands.length < 2;
    reviewStereoCache = detail.stereo_cache?.frames.length ? detail.stereo_cache : null;
    reviewFrames = reviewStereoCache ? reviewStereoCache.frames.map(([device_ns,right_device_ns,t_s,stereo_delta_ms]) =>
      ({device_ns,right_device_ns,t_s,stereo_delta_ms})) : [...(detail.frames || [])].sort((a,b) => a.t_s-b.t_s);
    renderReviewExo(detail.exo_views || []);
    const reviewScope = reviewTaskRange ? '正式任务 ' + (reviewTaskRange[1] - reviewTaskRange[0]).toFixed(1) + ' s'
      : detail.metadata?.contact_calibration ? '没有标记正式任务' : reviewDuration.toFixed(1) + ' s';
    $('sessionSummary').textContent = [detail.metadata?.object_id, reviewScope].filter(Boolean).join(' · ');
    $('reviewContent').hidden = false;
    $('reviewOpenQuality').hidden = Boolean(detail.quality && reviewFrames.length);
    renderReviewSegments(detail.segments || [], id, position);
    renderReviewSuggestions();
    void refreshReviewPublications();
  } catch (error) {
    if (generation === reviewLoadGeneration && id === selectedSessionId) {
      $('sessionSummary').textContent = '录制读取失败 · ' + error.message;
    }
  }
}

let manualLoad = 0, manualScope = '', manualEditing = null;
function manualContext() {
  const range = selectedReviewRange;
  if (!reviewSessionId || !range || range.session !== reviewSessionId) return null;
  return {id:reviewSessionId, scope:{name:range.name,startS:range.startS,endS:range.endS,custom:Boolean(range.custom)}};
}
function clearManualDraft() {
  manualEditing = null;
  $('manualEventLabel').value = '';
  $('manualEventNote').value = '';
  $('manualEventCancel').hidden = true;
  $('manualEventSave').textContent = '保存标注';
}
function resetManualEvents() {
  manualLoad++;
  manualScope = '';
  clearManualDraft();
  $('manualEventList').replaceChildren();
  $('manualEventStatus').textContent = '';
}
function renderManualActions() {
  const context = manualContext();
  $('manualEventForm').hidden = !context;
  const time = manualEditing?.timeS ?? reviewFrameTimeS ?? reviewTimeS;
  $('manualEventTime').textContent = formatReviewTime(time);
  $('manualEventSave').disabled = !context || !Number.isFinite(time) ||
    time < context.scope.startS || time >= context.scope.endS;
}
function renderManualEvents(events) {
  const list = $('manualEventList');
  list.replaceChildren();
  $('manualEventStatus').textContent = events.length ? '本段手动标注 · ' + events.length + ' 条' : '本段暂无手动标注';
  for (const event of events) {
    const row = document.createElement('div');
    row.className = 'manual-event-row';
    const jump = document.createElement('button');
    jump.type = 'button';
    jump.className = 'small';
    jump.textContent = formatReviewTime(event.timeS) + ' · ' + event.label;
    jump.onclick = () => seekReviewTime(event.timeS);
    const edit = document.createElement('button');
    edit.type = 'button';
    edit.className = 'small';
    edit.textContent = '编辑';
    edit.setAttribute('aria-label', '编辑 ' + event.label);
    edit.onclick = () => {
      seekReviewTime(event.timeS);
      manualEditing = event;
      $('manualEventLabel').value = event.label;
      $('manualEventNote').value = event.note || '';
      $('manualEventCancel').hidden = false;
      $('manualEventSave').textContent = '保存修改';
      renderManualActions();
      $('manualEventLabel').focus();
    };
    row.append(jump, edit);
    if (event.note) {
      const note = document.createElement('div');
      note.className = 'muted';
      note.textContent = event.note;
      row.append(note);
    }
    list.append(row);
  }
}
async function loadManualEvents() {
  const context = manualContext(), key = context ? JSON.stringify(context) : '';
  if (!context) {
    resetManualEvents();
    $('manualEventStatus').textContent = '选择录制分段或应用自选区间后，可在当前时刻补标。';
    return;
  }
  if (manualScope === key) return;
  resetManualEvents();
  manualScope = key;
  const generation = manualLoad;
  $('manualEventStatus').textContent = '正在读取本段手动标注…';
  try {
    const result = await api('/api/manual-events?' +
      new URLSearchParams({id:context.id,scope:JSON.stringify(context.scope)}));
    if (generation === manualLoad && result.sessionId === context.id) renderManualEvents(result.events);
  } catch (error) {
    if (generation === manualLoad) {
      manualScope = '';
      $('manualEventStatus').textContent = '手动标注读取失败 · ' + error.message;
    }
  }
}
$('manualEventLabel').addEventListener('focus', stopReviewPlayback);
$('manualEventNote').addEventListener('focus', stopReviewPlayback);
$('manualEventCancel').onclick = () => { clearManualDraft(); renderManualActions(); };
$('manualEventForm').onsubmit = async event => {
  event.preventDefault();
  stopReviewPlayback();
  const context = manualContext();
  const timeS = manualEditing?.timeS ?? reviewFrameTimeS ?? reviewTimeS, label = $('manualEventLabel').value.trim();
  if (!context || !label || !Number.isFinite(timeS) || timeS < context.scope.startS ||
      timeS >= context.scope.endS) return;
  const generation = ++manualLoad;
  $('manualEventSave').disabled = true;
  try {
    const result = await post('/api/manual-events', {session_id:context.id,scope:context.scope,action:'save',
      event:{id:manualEditing?.id,timeS,label,note:$('manualEventNote').value.trim()}});
    if (generation !== manualLoad || result.sessionId !== context.id) return;
    clearManualDraft();
    renderManualEvents(result.events);
  } catch (error) {
    if (generation === manualLoad) $('manualEventStatus').textContent = '保存失败 · ' + error.message;
  } finally {
    if (generation === manualLoad) renderManualActions();
  }
};

function updateReviewActions() {
  const active = Boolean(reviewSessionId && reviewSessionId === selectedSessionId);
  const workflow = selectedReviewRange?.workflow;
  $('reviewOpenWorkflow').hidden = !active || !workflow || window.parent === window;
  $('reviewSegment').disabled = changingReviewSegment;
  $('reviewOpenEvents').disabled = !active;
  renderManualActions();
  refreshTimelineActions();

}
function reviewSuggestionName(index, existing = new Set(reviewSegments.map(row => row.name)), prefix = null) {
  prefix ??= ($('reviewSuggestionHand').value === 'right' ? 'right-auto-' : 'auto-') + String(index + 1).padStart(2, '0');
  let name = prefix, suffix = 2;
  while (existing.has(name)) name = prefix + '-' + suffix++;
  return name;
}

function previewReviewSuggestion(row, name) {
  const existing = timelineRows().find(candidate => sameSuggestionInterval(row, candidate.startS, candidate.endS));
  timelineSelect(existing || {...row, name, custom:true});
  seekReviewTime(row.startS);
}

function activeReviewInterval(start, end) {
  return reviewActiveRanges.some(([lo, hi]) => lo <= start && end <= hi);
}

function reviewMarkWindows(mark) {
  if (!Number.isFinite(mark.end_s))
    return activeReviewInterval(mark.t_s, mark.t_s) ? [[mark.t_s, null]] : [];
  return reviewActiveRanges.flatMap(([lo, hi]) => {
    const start = Math.max(lo, mark.t_s), end = Math.min(hi, mark.end_s);
    return end > start ? [[start, end]] : [];
  });
}

function renderReviewMarks() {
  const rows = [];
  for (const [i, mark] of reviewOperatorMarks.entries()) {
    const windows = reviewMarkWindows(mark);
    for (const [part, [startS, endS]] of windows.entries()) {
      const prefix = 'mark-' + (i + 1) + (windows.length > 1 ? '-' + (part + 1) : '');
      const proposal = {startS, endS, label:mark.label, source:'manual_mark', prefix};
      const registered = endS === null ? null : reviewSegments.find(row =>
        row.workflow && sameSuggestionInterval(proposal, row.startS, row.endS));
      const row = document.createElement('div');
      row.className = 'review-suggestion';
      const copy = document.createElement('div');
      copy.className = 'review-suggestion-copy';
      const time = document.createElement('strong');
      time.textContent = startS.toFixed(2) + (endS === null ? '' : '–' + endS.toFixed(2)) + ' s';
      const label = document.createElement('span');
      label.className = 'muted';
      label.textContent = mark.label || (endS === null ? '时间点' : '区间');
      copy.append(time, label);
      const actions = document.createElement('div');
      actions.className = 'toolbar';
      const preview = document.createElement('button');
      preview.type = 'button';
      preview.className = 'small';
      preview.textContent = endS === null ? '定位' : '预览';
      preview.onclick = () => {
        const name = registered?.name || reviewSuggestionName(i, undefined, prefix);
        if (endS !== null) {
          previewReviewSuggestion(proposal, name);
        } else {
          seekReviewTime(startS);
        }
      };
      actions.append(preview);
      if (endS !== null) {
        const publish = document.createElement('button');
        publish.type = 'button';
        publish.className = registered ? 'small' : 'small review-suggestion-add';
        publish.textContent = registered ? '在工作流查看' : '加入工作流';
        publish.disabled = registeringSuggestion || changingReviewSegment || !reviewQuality || timelineBaseHidden(proposal);
        publish.onclick = () => {
          if (registered) openSuggestedWorkflow(registered.workflow).catch(error => toast(error.message));
          else addReviewSuggestions([{proposal, index:i}]);
        };
        actions.append(publish);
      }
      row.append(copy, actions);
      rows.push(row);
    }
  }
  if (!rows.length) {
    const empty = document.createElement('p');
    empty.className = 'muted';
    empty.textContent = '本次录制没有手动标记。';
    rows.push(empty);
  }
  $('reviewRecordedMarks').replaceChildren(...rows);
}

let reviewPublications = new Map(), reviewPublicationTimer = null, reviewPublicationQuery = 0;

function selectRegisteredReviewSegment(row) {
  const index = reviewSegments.indexOf(row);
  if (index < 0) return;
  $('reviewSegment').value = String(index);
  chooseReviewSegment(row.startS);
}

function renderRegisteredReviewSegments() {
  const registered = reviewSegments.filter(row => row.workflow?.clip?.startsWith('seg-'));
  const rows = $('reviewRegisteredRows');
  if (!registered.length) {
    const empty = document.createElement('p');
    empty.className = 'muted';
    empty.textContent = '尚未加入片段。';
    rows.replaceChildren(empty);
    return;
  }
  rows.replaceChildren(...registered.map(row => {
    const state = reviewPublications.get(row.workflow.clip);
    const job = state?.publication;
    const item = document.createElement('div');
    item.className = 'review-suggestion';
    const copy = document.createElement('div');
    copy.className = 'review-suggestion-copy';
    const label = document.createElement('strong');
    label.textContent = row.label || row.name;
    const detail = document.createElement('span');
    detail.className = 'muted';
    const range = row.startS.toFixed(2) + '–' + row.endS.toFixed(2) + ' s';
    const status = job?.phase || '';
    detail.textContent = [range, status].filter(Boolean).join(' · ');
    if (job?.reason) detail.title = job.reason;
    copy.append(label, detail);

    const buttons = document.createElement('div');
    buttons.className = 'toolbar';
    const button = (name, style, action) => {
      const control = document.createElement('button');
      control.type = 'button';
      control.className = 'small ' + style;
      control.textContent = name;
      control.onclick = action;
      return control;
    };
    buttons.append(button('预览', 'quiet', () => selectRegisteredReviewSegment(row)));
    if (job && ['failed', 'needs_input'].includes(job.state)) {
      buttons.append(button('重试交付', 'quiet', async () => {
        const id = reviewSessionId;
        try {
          await post('/api/workflow-segments/retry', {session_id:id, identity:row.workflow});
          notifyEgoCaptureUpdated();
          if (id === reviewSessionId) refreshReviewPublications();
        } catch (error) { if (id === reviewSessionId) toast(error.message); }
      }));
    }
    const remove = button('删除片段', 'danger', () => changeRegisteredReviewSegment(row, 'delete'));
    remove.setAttribute('aria-label', '删除片段 ' + (row.label || row.name));
    buttons.append(remove);
    item.append(copy, buttons);
    return item;
  }));
}

async function refreshReviewPublications() {
  const session = reviewSessionId;
  const query = ++reviewPublicationQuery;
  clearTimeout(reviewPublicationTimer);
  if (!session || session !== selectedSessionId) return;
  try {
    const {segments} = await registeredReviewSegments(session);
    if (query !== reviewPublicationQuery || session !== reviewSessionId || session !== selectedSessionId) return;
    reviewPublications = new Map(segments.map(row => [row.key, row]));
    renderRegisteredReviewSegments();
    if (segments.some(row => ['queued', 'running'].includes(row.publication?.state)))
      reviewPublicationTimer = setTimeout(refreshReviewPublications, 1400);
  } catch {
    if (query === reviewPublicationQuery && session === reviewSessionId && session === selectedSessionId &&
        [...reviewPublications.values()].some(row => ['queued', 'running'].includes(row.publication?.state)))
      reviewPublicationTimer = setTimeout(refreshReviewPublications, 2200);
  }
}


async function openSuggestedWorkflow(identity) {
  const result = await registeredReviewSegments(identity.recordingId);
  const row = result.segments.find(item => item.key === identity.clip);
  if (!row) throw Error('工作流 01 中找不到这段录制。');
  navigateToSuggestedWorkflow(identity);
}

function navigateToSuggestedWorkflow(identity) {
  if (window.parent === window) {
    location.assign('/workflow/?' + new URLSearchParams({clip:identity.clip}));
    return;
  }
  window.parent.postMessage({
    type:'ego-capture-open-workflow', sessionId:identity.recordingId, clip:identity.clip
  }, location.origin);
}

function sameSuggestionInterval(proposal, start, end) {
  return Math.abs(start-proposal.startS)<=.001 && Math.abs(end-proposal.endS)<=.001;
}

function registeredReviewSegments(session) {
  return api('/api/workflow-segments?' + new URLSearchParams({session_id:session}));
}

async function addReviewSuggestions(entries, {openWorkflow=false} = {}) {
  const session = reviewSessionId;
  if (!entries.length || registeringSuggestion || changingReviewSegment || !reviewQuality || session !== selectedSessionId) return;
  const active = () => reviewSessionId === session && session === selectedSessionId;
  const showStatus = text => { if (active()) $('reviewSuggestionStatus').textContent = text; };
  const progress = $('reviewSuggestionProgress'), meter = $('reviewSuggestionMeter');
  const open = $('reviewOpenJoined');
  const started = performance.now();
  const showElapsed = () => {
    if (active()) $('reviewSuggestionElapsed').textContent = Math.floor((performance.now() - started) / 1000) + ' s';
  };
  const showProgress = (message, done, total) => {
    if (!active()) return;
    progress.hidden = false;
    $('reviewSuggestionStep').textContent = message;
    if (total) {
      meter.max = total;
      meter.value = done;
    } else {
      meter.removeAttribute('value');
    }
    showElapsed();
  };
  const names = new Set(reviewSegments.map(row => row.name));
  const problems = [];
  const saved = [];
  let attempted = false, opening = false;
  registeringSuggestion = true;
  open.hidden = true;
  reviewJoinTarget = null;
  showStatus('');
  showProgress('正在核对已登记片段');
  const elapsed = setInterval(showElapsed, 1000);
  try {
    renderReviewSuggestions();
    const {segments:before} = await registeredReviewSegments(session);
    for (const row of before) names.add(row.name);
    const pending = entries.filter(({proposal}) =>
      !before.some(row => sameSuggestionInterval(proposal, row.start_s, row.end_s)));
    for (const [i, {proposal, index}] of pending.entries()) {
      const name = reviewSuggestionName(index, names, proposal.prefix);
      names.add(name);
      attempted = true;
      showProgress('正在加入第 ' + (i + 1) + ' / ' + pending.length + ' 段 · ' + name, i, pending.length);
      try {
        const identity = await postReviewSegment(session, name, proposal.startS, proposal.endS, 'normal',
          {label:proposal.label, source:proposal.source || 'auto'});
        saved.push(identity);
        if (identity.manualEventsWarning) toast(identity.manualEventsWarning);
      } catch (error) {
        problems.push(name + '：' + error.message);
      }
    }
    const count = entries.length - pending.length + saved.length;
    const missing = entries.length - count;
    const parts = [count ? count + ' 段已登记，可打开 01 查看进度' : '',
      missing ? missing + ' 段未加入，可重试' : ''].filter(Boolean);
    showStatus(parts.join(' · ') + (problems[0] ? '。' + problems[0] : ''));
    if (active() && count) {
      const first = before.find(row => entries.some(({proposal}) =>
        sameSuggestionInterval(proposal, row.start_s, row.end_s)));
      reviewJoinTarget = saved[0] || {recordingId:session, clip:first.key};
      open.hidden = false;
      if (openWorkflow && !$('review').hidden && !missing) {
        opening = true;
        navigateToSuggestedWorkflow(reviewJoinTarget);
      }
    }
  } catch (error) {
    showStatus((saved.length ? '已提交 ' + saved.length + ' 段，' : '') + '工作流核对失败。' + error.message);
  } finally {
    clearInterval(elapsed);
    registeringSuggestion = false;
    if (active()) progress.hidden = true;
    renderReviewSuggestions();
    if (attempted) {
      if (!opening) notifyEgoCaptureUpdated();
      if (active()) {
        if (entries.length === 1 && saved.length && !openWorkflow)
          pendingReviewSegment = {session, name:saved[0].segmentId};
        loadSessionDetail(session);
      }
    }
  }
}

function suggestionSettings(session, revision) {
  const key = 'ego-capture-review-merges-v1:' + session + ($('reviewSuggestionHand').value === 'right' ? ':right' : '');
  if (reviewSuggestionSettings?.key === key && reviewSuggestionSettings.revision === revision)
    return reviewSuggestionSettings;
  const field = $('reviewSuggestionIdle');
  const joins = new Set(), bounds = new Map(), dismissed = new Set();
  let idleSeconds = Number(field.defaultValue);
  try {
    const saved = JSON.parse(localStorage.getItem(key));
    if (Number.isFinite(saved?.idleSeconds))
      idleSeconds = Math.max(0, Math.min(Number(field.max), saved.idleSeconds));
    if (saved?.revision === revision) {
      if (Array.isArray(saved.joins))
        for (const boundary of saved.joins) if (typeof boundary === 'string') joins.add(boundary);
      if (Array.isArray(saved.bounds))
        for (const entry of saved.bounds) {
          const [id, range] = Array.isArray(entry) ? entry : [];
          if (typeof id === 'string' && Number.isFinite(range?.startS) && Number.isFinite(range?.endS))
            bounds.set(id, range);
        }
      if (Array.isArray(saved.dismissed))
        for (const id of saved.dismissed) if (typeof id === 'string') dismissed.add(id);
    }
  } catch {
    // Editing the active review works even if browser storage is unavailable.
  }
  return reviewSuggestionSettings = {key,revision,joins,bounds,dismissed,idleSeconds};
}

function saveSuggestionSettings(settings, message) {
  const {key,revision,joins,bounds,dismissed,idleSeconds} = settings;
  try {
    localStorage.setItem(key, JSON.stringify({revision, joins:[...joins], bounds:[...bounds],
      dismissed:[...dismissed], idleSeconds}));
  } catch {
    message = [message, '这次调整保留在当前页面'].filter(Boolean).join('。');
  }
  $('reviewSuggestionStatus').textContent = message;
  renderReviewSuggestions({suggestionsOnly:true});
}

$('reviewOpenJoined').onclick = () => {
  if (reviewJoinTarget?.recordingId === reviewSessionId) navigateToSuggestedWorkflow(reviewJoinTarget);
};

function setReviewTouchSuggestions(entries = []) {
  const next = entries.map(({proposal, index}) => ({
    ...proposal, hand:$('reviewSuggestionHand').value, name:reviewSuggestionName(index), suggested:true
  }));
  if (!next.length && !reviewTouchSuggestions.length) return;
  reviewTouchSuggestions = next;
  for (const [key, row] of timelineImportQueue) {
    if ((row.hand || 'left') !== $('reviewSuggestionHand').value) continue;
    const current = next.find(candidate => timelineKey(candidate) === key);
    if (!current || current.startS !== row.startS || current.endS !== row.endS || timelineBaseHidden(current))
      timelineImportQueue.delete(key);
  }
  const selectable = new Set(timelineAutomaticRows().map(timelineKey));
  timelineAutoSelection = new Set([...timelineAutoSelection].filter(key => selectable.has(key)));
  if (!selectable.has(timelineAutoAnchor)) timelineAutoAnchor = null;
  renderTimelineImportQueue();
  drawReviewTouchCurve();
  updateReviewActions();
}

function renderReviewSuggestions({suggestionsOnly=false} = {}) {
  if (!suggestionsOnly) {
    renderRegisteredReviewSegments();
    renderReviewMarks();
  }
  const root = $('reviewSuggestionRows');
  const addAll = $('reviewAddAllSuggestions');
  const idle = $('reviewSuggestionIdle');
  const regenerate = $('reviewRegenerateSuggestions');
  const status = $('reviewSuggestionStatus');
  const report = reviewSuggestionEvidence?.id === reviewSessionId ? reviewSuggestionEvidence.report : null;
  addAll.hidden = true;
  idle.disabled = regenerate.disabled = !reviewHasAutomatic || !reviewQuality || !window.TactileEventReview ||
    !reviewFrames.length || !report || registeringSuggestion || changingReviewSegment;
  if (!reviewHasAutomatic) {
    setReviewTouchSuggestions();
    root.textContent = '暂无自动建议。';
    return;
  }
  if (!reviewQuality || !window.TactileEventReview || !reviewFrames.length) {
    setReviewTouchSuggestions();
    root.replaceChildren();
    status.textContent = !reviewQuality ? '完成 03 整理后可生成建议。'
      : !reviewFrames.length ? '没有可回放的双目帧。' : '事件组件未加载。';
    return;
  }
  if (!report) {
    setReviewTouchSuggestions();
    root.replaceChildren();
    status.textContent = '等待触觉事件';
    return;
  }
  const review = window.TactileEventReview;
  const settings = suggestionSettings(reviewSessionId, report.source_revision);
  if (document.activeElement !== idle) idle.value = settings.idleSeconds;
  const readPadding = () => Number.isFinite(idle.valueAsNumber)
    ? Math.max(0, Math.min(Number(idle.max), idle.valueAsNumber)) : settings.idleSeconds;
  const updatePadding = () => {
    if (idle.disabled || settings.idleSeconds === readPadding()) return;
    settings.idleSeconds = readPadding();
    saveSuggestionSettings(settings, '');
  };
  idle.oninput = () => { if (idle.validity.valid) updatePadding(); };
  idle.onchange = () => {
    updatePadding();
    idle.value = settings.idleSeconds;
  };
  regenerate.onclick = () => {
    if (regenerate.disabled) return;
    settings.idleSeconds = readPadding();
    settings.bounds.clear();
    saveSuggestionSettings(settings, '已重新生成建议。');
  };
  let offset = 0;
  const entries = reviewActiveRanges.flatMap(([lo, hi], block) => {
    const proposals = review.segmentSuggestions(
      report, reviewSuggestionEvidence.decisions, [lo, hi], settings.idleSeconds)
      .map(row => ({...row, startS:Math.max(lo, row.startS), endS:Math.min(hi, row.endS)}))
      .filter(row => row.endS > row.startS);
    const groups = review.groupSegmentSuggestions(proposals, settings.joins).map(entry => {
      const editKey = ($('reviewSuggestionHand').value === 'right' ? 'right:' : '') + entry.members.map(member => member.mergeAnchor).join('|');
      const bounds = settings.bounds.get(editKey);
      const proposal = {...entry.proposal, editKey};
      if (bounds && lo <= bounds.startS && bounds.startS < bounds.endS && bounds.endS <= hi)
        Object.assign(proposal, bounds);
      return {...entry, proposal, block, index:entry.index + offset};
    }).filter(({proposal}) => !timelineOverlapsImported(proposal) && !settings.dismissed.has(proposal.editKey) &&
      !supersededReviewRanges.some(row => sameSuggestionInterval(proposal, row.startS, row.endS)));
    offset += proposals.length;
    return groups;
  });
  if (['等待触觉事件', '完成 03 整理后可生成建议。', '没有可回放的双目帧。',
       '事件组件未加载。', '没有检测到可建议的完整动作区间。'].includes(status.textContent)) status.textContent = '';
  if (!entries.length) {
    setReviewTouchSuggestions();
    root.textContent = '暂无待审核建议。';
    return;
  }
  setReviewTouchSuggestions(entries);
  const queued = timelineAutomaticRows();
  const available = new Set(queued.map(timelineKey));
  const visible = entries.filter(entry => available.has(timelineKey(entry.proposal)));
  addAll.hidden = !queued.length;
  addAll.disabled = registeringSuggestion || changingReviewSegment;
  addAll.textContent = '全部移到待添加（' + queued.length + '）';
  addAll.onclick = () => stageTimelineSuggestions(queued);
  root.replaceChildren(...visible.map(({proposal,index,members,block}, position) => {
    const row = document.createElement('div');
    row.className = 'review-suggestion';
    row.dataset.autoKey = timelineKey(proposal);
    row.tabIndex = 0;
    row.draggable = true;
    row.title = 'Shift 多选 · 拖到已导入列';
    const auto = queued.find(candidate => timelineKey(candidate) === row.dataset.autoKey);
    row.onclick = event => { if (!event.target.closest('button')) selectTimelineSuggestion(auto, event.shiftKey); };
    row.onkeydown = event => {
      if (event.target !== row || !['Enter', ' '].includes(event.key)) return;
      event.preventDefault();
      event.stopPropagation();
      selectTimelineSuggestion(auto, event.shiftKey);
    };
    row.ondragstart = event => {
      if (registeringSuggestion || changingReviewSegment) return event.preventDefault();
      timelineListDrag = auto;
      event.dataTransfer.effectAllowed = 'move';
      event.dataTransfer.setData('text/plain', row.dataset.autoKey);
    };
    row.ondragend = clearTimelineImportDrag;
    row.classList.toggle('multi-selected', timelineAutoSelection.has(row.dataset.autoKey));
    row.classList.toggle('review-suggestion-previewed', Boolean(selectedReviewRange &&
      sameSuggestionInterval(proposal, selectedReviewRange.startS, selectedReviewRange.endS)));
    const text = document.createElement('div');
    text.className = 'review-suggestion-copy';
    const time = document.createElement('strong');
    time.className = 'review-suggestion-time';
    time.textContent = proposal.startS.toFixed(2) + '–' + proposal.endS.toFixed(2) + ' s';
    const before = Math.max(0, proposal.actionStart - proposal.startS).toFixed(2);
    const after = Math.max(0, proposal.endS - proposal.actionEnd).toFixed(2);
    const padding = document.createElement('span');
    padding.className = 'muted review-suggestion-padding';
    padding.textContent = '留白 ' + before + ' / ' + after + ' s';
    padding.title = '动作前／后的实际留白';
    const detail = document.createElement('span');
    detail.className = 'muted';
    detail.textContent = [members.length > 1 ? '合并 ' + members.length + ' 段' :
      proposal.contactOnly ? '持续接触' : proposal.uncertainEnd ? '持续夹持' : '夹持 → 释放',
      proposal.uncertainStart || proposal.uncertainEnd || proposal.inferredBoundary ? '边界待核对' : '',
      proposal.gap ? '中途触觉短缺' : ''].filter(Boolean).join(' · ');
    text.append(time,padding,detail);
    const buttons = document.createElement('div');
    buttons.className = 'toolbar';
    const preview = document.createElement('button');
    preview.type = 'button';
    preview.className = 'small';
    preview.textContent = '预览';
    preview.dataset.suggestionStart = proposal.startS;
    preview.dataset.suggestionEnd = proposal.endS;
    preview.onclick = event => event.shiftKey ? selectTimelineSuggestion(auto, true)
      : previewReviewSuggestion(proposal, reviewSuggestionName(index));
    buttons.append(preview);
    const next = visible[position + 1];
    if (next?.block === block) {
      const merge = document.createElement('button');
      merge.type = 'button';
      merge.className = 'small quiet';
      merge.textContent = '与下一段合并';
      merge.disabled = registeringSuggestion;
      merge.onclick = () => {
        settings.joins.add(review.suggestionBoundary(members.at(-1), next.members[0]));
        saveSuggestionSettings(settings, '已合并，可预览整个区间');
      };
      buttons.append(merge);
    }
    if (members.length > 1) {
      const split = document.createElement('button');
      split.type = 'button';
      split.className = 'small quiet';
      split.textContent = '拆回原建议';
      split.disabled = registeringSuggestion;
      split.onclick = () => {
        for (let i = 1; i < members.length; i++) {
          settings.joins.delete(review.suggestionBoundary(members[i-1], members[i]));
        }
        saveSuggestionSettings(settings, '已拆回原建议');
      };
      buttons.append(split);
    }
    const confirm = document.createElement('button');
    confirm.type = 'button';
    confirm.className = 'small review-suggestion-add';
    confirm.textContent = '移到待添加';
    confirm.disabled = registeringSuggestion || changingReviewSegment;
    confirm.onclick = () => stageTimelineSuggestions(timelineSelectionForImport(auto));
    buttons.append(confirm);
    row.append(text,buttons);
    return row;
  }));
}

function updateReviewAnnotations() {
  const opening = $('reviewAnnotations').open;
  $('reviewOpenEvents').setAttribute('aria-expanded', String(opening));
  $('reviewOpenEvents').textContent = opening ? '收起分段建议' : '分段建议';
  if (!$('review').classList.contains('active') || !reviewSessionId) return;
  if ($('reviewManualEvents').open) loadManualEvents();
  if (reviewGloveOpen() && reviewTimeS !== null) queueRecordedPressure(reviewTimeS);
  if ($('reviewToolExtras').open && $('reviewPolicy').open) loadPolicyLabels();
  if ($('reviewAutomaticEvents').hidden) {
    if (reviewEventView?.sid && reviewEventView.sid !== reviewSessionId) reviewEventView.clear();
    return;
  }
  if (!reviewQuality || !window.TactileEventReview) {
    reviewEventView?.clear();
    reviewEventView = null;
    $('eventReview').textContent = reviewQuality ? '事件组件未加载。' : '完成 03 整理后再复查事件。';
    return;
  }
  if (!reviewEventView) {
    $('eventReview').replaceChildren();
    reviewEventView = new window.TactileEventReview($('eventReview'), seekReviewTime, {
      compact:true,
      expandedList:true,
      pageSize:10,
      onTimelineChange(report, events) {
        reviewTouchEvents = {events, intervals:report?.intervals || []};
        drawReviewTouchCurve();
      },
      onEvidence(id, report, decisions) {
        if (id !== reviewSessionId) return;
        reviewSuggestionEvidence = {id,report,decisions};
        renderReviewSuggestions();
      }
    });
  }
  const hand = $('reviewSuggestionHand').value || 'left';
  if (reviewEventView.sid !== reviewSessionId || reviewEventView.hand !== hand) reviewEventView.select(reviewSessionId, {hand});
  reviewEventView.setRange(selectedReviewRange ? [selectedReviewRange.startS, selectedReviewRange.endS] : null);
}
$('reviewSuggestionHand').onchange = () => {
  reviewSuggestionEvidence = null;
  updateReviewAnnotations();
};

function lowerReviewFrame(time) {
  let lo=0, hi=reviewFrames.length;
  while(lo<hi){const mid=(lo+hi)>>>1;if(reviewFrames[mid].t_s<time)lo=mid+1;else hi=mid;}
  return lo;
}
function formatReviewTime(seconds) {
  return Number.isFinite(seconds) ? seconds.toFixed(3) + ' s' : '—';
}
let timelineView = null, timelineTool = 'select', timelineSelection = null;
let timelineGroups = [], timelineUndo = [], timelineSequence = 0, timelineDrag = null;
let timelineDraw = 0;
let timelineAutoSelection = new Set(), timelineAutoAnchor = null, timelineListDrag = null;
const timelineImportQueue = new Map();

function resetReviewTimeline() {
  timelineView = null;
  timelineGroups = [];
  timelineUndo = [];
  timelineSelection = timelineDrag = timelineAutoAnchor = null;
  timelineAutoSelection.clear();
  timelineImportQueue.clear();
  $('reviewImportStatus').textContent = '';
  clearTimelineImportDrag();
  renderTimelineImportQueue();
  timelineSetTool('select');
  $('reviewPlaySelected').checked = false;
}

function reviewTouchBounds() {
  return timelineView || [0, reviewDuration];
}

function reviewPlaybackBounds() {
  const range = $('reviewPlaySelected').checked && selectedReviewRange;
  return range ? [range.startS, range.endS] : [0, reviewDuration];
}

function reviewTimelineActiveRanges() {
  const [start, end] = reviewTaskRange || [0, reviewDuration];
  return reviewActiveRanges.map(([lo, hi]) => [Math.max(start, lo), Math.min(end, hi)])
    .filter(([lo, hi]) => lo < hi);
}

function timelineBoundsFor(row) {
  return reviewTimelineActiveRanges().find(([lo, hi]) => lo <= row.startS && row.endS <= hi);
}

function timelineValid(row) {
  return row.endS - row.startS > .001 && Boolean(timelineBoundsFor(row)) &&
    (!reviewFrames.length || lowerReviewFrame(row.endS) > lowerReviewFrame(row.startS));
}

function timelineKey(row) {
  return row.timelineId || row.workflow?.clip || (row.editKey ? 'auto:' + row.editKey :
    row.name + ':' + row.startS + ':' + row.endS);
}

function timelineBaseHidden(row) {
  const key = timelineKey(row);
  return timelineGroups.some(group => group.bases.some(base => timelineKey(base) === key));
}

function timelineIsAutomatic(row) {
  return Boolean(row?.suggested && !row.timelineId);
}

function timelineOverlap(a, b) {
  return a.startS < b.endS && b.startS < a.endS;
}

function timelineOverlapsImported(row) {
  return reviewSegments.some(saved => saved.workflow && timelineOverlap(row, saved));
}

function timelineAutomaticRows() {
  return reviewTouchSuggestions.filter(row => !timelineBaseHidden(row) && !timelineOverlapsImported(row) &&
    !timelineImportQueue.has(timelineKey(row))).sort((a,b) => a.startS - b.startS);
}

function selectTimelineSuggestion(row, extend = false) {
  if (registeringSuggestion || changingReviewSegment) return;
  const available = timelineAutomaticRows().map(timelineKey);
  const key = timelineKey(row), from = available.indexOf(timelineAutoAnchor), to = available.indexOf(key);
  if (to < 0) return;
  if (!extend || from < 0) timelineAutoAnchor = key;
  timelineAutoSelection = new Set(extend && from >= 0
    ? available.slice(Math.min(from, to), Math.max(from, to) + 1) : [key]);
  timelineSelect(row);
  $('reviewSuggestionRows').querySelectorAll('[data-auto-key]').forEach(item =>
    item.classList.toggle('multi-selected', timelineAutoSelection.has(item.dataset.autoKey)));
}

function timelineSelectionForImport(row) {
  const key = timelineKey(row);
  return timelineAutoSelection.has(key)
    ? timelineAutomaticRows().filter(candidate => timelineAutoSelection.has(timelineKey(candidate))) : [row];
}

function stageTimelineSuggestions(rows) {
  if (registeringSuggestion || changingReviewSegment) return;
  let added = 0;
  for (const row of rows) {
    if (!timelineValid(row) || timelineOverlapsImported(row) ||
        [...timelineImportQueue.values()].some(staged => timelineOverlap(row, staged))) continue;
    timelineImportQueue.set(timelineKey(row), row);
    timelineAutoSelection.delete(timelineKey(row));
    added += 1;
  }
  if (added) {
    $('reviewImportStatus').textContent = added < rows.length ? '重叠的建议已跳过。' : '';
    renderReviewSuggestions({suggestionsOnly:true});
  }
}

function renderTimelineImportQueue() {
  const rows = [...timelineImportQueue.values()].sort((a,b) => a.startS - b.startS);
  const root = $('reviewImportQueue');
  root.hidden = !rows.length;
  $('reviewImportAdd').textContent = '添加（' + rows.length + '）';
  $('reviewTimelineImportAdd').textContent = $('reviewImportAdd').textContent;
  $('reviewTimelineImportAdd').hidden = !rows.length;
  $('reviewImportRows').replaceChildren(...rows.map(row => {
    const item = document.createElement('div');
    item.className = 'review-suggestion';
    const label = document.createElement('span');
    label.className = 'review-suggestion-time';
    label.textContent = row.startS.toFixed(2) + '–' + row.endS.toFixed(2) + ' s';
    const undo = document.createElement('button');
    undo.type = 'button';
    undo.className = 'small quiet';
    undo.textContent = '撤回';
    undo.onclick = () => {
      if (changingReviewSegment || registeringSuggestion) return;
      timelineImportQueue.delete(timelineKey(row));
      $('reviewImportStatus').textContent = '';
      renderReviewSuggestions({suggestionsOnly:true});
    };
    item.append(label,undo);
    return item;
  }));
}

function timelineRows() {
  const marks = reviewOperatorMarks.flatMap((mark, i) => reviewMarkWindows(mark)
    .filter(([, end]) => end !== null).map(([startS, endS], part) => ({
      startS, endS, name:'mark-' + (i + 1) + '-' + (part + 1), label:mark.label, source:'manual_mark'
    })));
  const sourceRows = [...reviewSegments.filter(row => row.workflow?.clip?.startsWith('seg-')),
    ...reviewTouchSuggestions.filter(row => !timelineOverlapsImported(row)), ...marks];
  return [...sourceRows.filter((row, index) => !timelineBaseHidden(row) &&
    sourceRows.findIndex(other => sameSuggestionInterval(other, row.startS, row.endS)) === index),
    ...timelineGroups.flatMap(group => group.parts)];
}

function timelineGroup(row) {
  return timelineGroups.find(group => group.parts.some(part => timelineKey(part) === timelineKey(row))) ||
    {bases:[row], parts:[row]};
}

function timelinePart(row, startS, endS) {
  const {workflow, editKey, timelineSource, ...part} = row;
  return {...part, name:timelineSource ? 'clip' : part.name, startS, endS, custom:true,
    timelineId:'draft-' + ++timelineSequence, session:reviewSessionId};
}

function timelineSelect(row) {
  timelineSelection = row ? timelineKey(row) : null;
  const index = row ? reviewSegments.findIndex(item => timelineKey(item) === timelineSelection) : -1;
  $('reviewSegment').value = index < 0 ? '' : String(index);
  selectReviewRange(row ? {...row, session:reviewSessionId} : null, reviewTimeS);
}

function timelineCommit(groups, replacing, parts, selection) {
  timelineUndo.push({groups:timelineGroups, selected:timelineSelection});
  if (timelineUndo.length > 60) timelineUndo.shift();
  const bases = groups.flatMap(group => group.bases);
  const remain = timelineGroups.filter(group => !groups.includes(group));
  const siblings = groups.flatMap(group => group.parts).filter(part => !replacing.includes(timelineKey(part)));
  timelineGroups = [...remain, {bases, parts:[...siblings, ...parts]}];
  timelineSelect(selection || null);
  if (reviewSuggestionEvidence) renderReviewSuggestions();
}

function timelineSnap(time, lo = 0, hi = reviewDuration) {
  time = Math.min(hi, Math.max(lo, time));
  if (time === lo || time === hi || !reviewFrames.length) return time;
  const next = lowerReviewFrame(time);
  const candidates = [reviewFrames[next - 1]?.t_s, reviewFrames[next]?.t_s]
    .filter(t => Number.isFinite(t) && lo <= t && t <= hi);
  return candidates.sort((a, b) => Math.abs(time - a) - Math.abs(time - b))[0] ?? time;
}

function timelineCut(row, time) {
  if (changingReviewSegment || registeringSuggestion) return;
  if (row.timelineSource) {
    const group = timelineGroups.find(item => item.bases.some(base => base.timelineSource &&
      timelineKey(base) === timelineKey(row)));
    if (group) {
      row = group.parts.find(part => part.startS < time && time < part.endS);
      if (!row) return;
    }
  }
  const at = timelineSnap(time, row.startS, row.endS);
  if (at <= row.startS || at >= row.endS) return;
  const left = timelinePart(row, row.startS, at), right = timelinePart(row, at, row.endS);
  if (!timelineValid(left) || !timelineValid(right)) return;
  timelineCommit([timelineGroup(row)], [timelineKey(row)], [left, right], right);
  seekReviewTime(at);
}

function timelineSetTool(tool) {
  timelineTool = tool;
  $('reviewTouchSegments').dataset.tool = tool;
  for (const [id, mode] of [['reviewTimelineSelect','select'],['reviewTimelineCut','cut']])
    $(id).setAttribute('aria-pressed', String(mode === tool));
}

function timelineSelectedRow() {
  return timelineRows().find(row => timelineKey(row) === timelineSelection);
}

function timelineNeighbor(row) {
  return timelineRows().filter(other => other !== row && timelineKey(other) !== timelineKey(row) &&
    other.startS >= row.endS - .001 && timelineGroup(other).bases.some(base => base.workflow) === timelineGroup(row).bases.some(base => base.workflow) &&
    activeReviewInterval(row.startS, other.endS)).sort((a,b) => a.startS - b.startS)[0];
}

function timelineBatchCandidates() {
  const registered = reviewSegments.filter(row => row.workflow);
  const intersects = (a,b) => Math.min(a.endS,b.endS) - Math.max(a.startS,b.startS) > .001;
  const candidates = timelineRows().filter(row => !row.workflow && timelineValid(row) &&
    !timelineGroup(row).bases.some(base => base.workflow) && !registered.some(saved => intersects(row,saved)))
    .sort((a,b) => Number(Boolean(a.suggested && !a.timelineId)) - Number(Boolean(b.suggested && !b.timelineId)) ||
      a.startS - b.startS);
  const ready = [];
  for (const row of candidates) if (!ready.some(other => intersects(other,row))) ready.push(row);
  return ready;
}

function refreshTimelineActions() {
  const row = timelineSelectedRow();
  const group = row ? timelineGroup(row) : null;
  const removal = !row && timelinePendingRemoval();
  const replace = (group || removal)?.bases.some(base => base.workflow);
  const busy = changingReviewSegment || registeringSuggestion;
  const automatic = reviewQuality ? timelineAutomaticRows() : [];
  const selected = automatic.filter(candidate => timelineAutoSelection.has(timelineKey(candidate)));
  const drafts = reviewQuality && !automatic.length ? timelineBatchCandidates().filter(candidate => !timelineIsAutomatic(candidate)) : [];
  const batchCount = selected.length || automatic.length || drafts.length;
  const batch = $('reviewTimelineBatch');
  batch.disabled = busy || !batchCount;
  batch.textContent = automatic.length ? '移到待添加（' + batchCount + '）'
    : drafts.length ? '一键加入草稿（' + drafts.length + '）' : '一键加入';
  const importDisabled = busy || !reviewQuality || !timelineImportQueue.size ||
    [...timelineImportQueue.values()].some(timelineOverlapsImported);
  $('reviewImportAdd').disabled = $('reviewTimelineImportAdd').disabled = importDisabled;
  const waiting = Boolean(row && timelineImportQueue.has(timelineKey(row)));
  $('reviewTimelineMerge').disabled = busy || waiting || !row || !timelineNeighbor(row);
  $('reviewTimelineDelete').disabled = busy || waiting || !row;
  $('reviewTimelineUndo').disabled = busy || !timelineUndo.length;
  const automaticRow = timelineIsAutomatic(row);
  $('reviewTimelineApply').disabled = busy || (!row && !removal) ||
    Boolean(row?.workflow && !row.timelineId) || (!reviewQuality && !removal) ||
    waiting;
  $('reviewTimelineApply').textContent = automaticRow ? '移到待添加' : replace ? '应用到 01' : '加入 01';
  if (row) $('reviewTimelineSelection').textContent = (row.label || row.name) + ' · ' +
    row.startS.toFixed(3) + '–' + row.endS.toFixed(3) + ' s';
  else $('reviewTimelineSelection').textContent = removal ? '待删除 · ' +
    removal.bases.filter(base => base.workflow).map(base => base.label || base.name).join('、') : '';
  $('reviewPlaySelected').disabled = !selectedReviewRange;
}

function timelineDeleteSelected() {
  const row = timelineSelectedRow();
  if (!row || timelineImportQueue.has(timelineKey(row)) || changingReviewSegment || registeringSuggestion) return;
  const group = timelineGroup(row);
  if (group.bases.some(base => base.workflow) && !window.confirm('删除选中分段？应用到 01 后生效。')) return;
  const remaining = group.parts.find(part => timelineKey(part) !== timelineKey(row));
  timelineCommit([group], [timelineKey(row)], [], remaining);
}

function timelineUndoEdit() {
  if (changingReviewSegment || registeringSuggestion) return;
  const previous = timelineUndo.pop();
  if (!previous) return;
  timelineGroups = previous.groups;
  timelineSelect(timelineRows().find(row => timelineKey(row) === previous.selected));
  if (reviewSuggestionEvidence) renderReviewSuggestions();
}

function timelinePendingRemoval() {
  return timelineGroups.findLast(group => !group.parts.length && group.bases.some(row => row.workflow));
}

async function timelinePublish(batch = null, {fromImportQueue = false, statusId = 'reviewTimelineStatus'} = {}) {
  if (changingReviewSegment || registeringSuggestion ||
      (batch ? !batch.length || !reviewQuality : $('reviewTimelineApply').disabled)) return;
  const session = reviewSessionId, selected = timelineSelectedRow();
  const group = batch ? null : selected ? timelineGroup(selected) : timelinePendingRemoval();
  if (!batch && !group) return;
  const replace = group ? group.bases.flatMap(row => row.workflow ? [row.workflow] : []) : [];
  const parts = batch || (replace.length ? group.parts : selected ? [selected] : []);
  const committedGroups = batch ? new Set(parts.map(timelineGroup)) : new Set([group]);
  const used = new Set(reviewSegments.filter(row => row.workflow &&
    !replace.some(identity => identity.clip === row.workflow.clip)).map(row => row.name));
  const clips = [...parts].sort((a,b) => a.startS - b.startS).map(row => {
    const base = (row.name || 'clip').slice(0, 85);
    const name = reviewSuggestionName(0, used, /^[a-z0-9][a-z0-9_-]*$/.test(base) ? base : 'clip');
    used.add(name);
    return {name, start_s:row.startS, end_s:row.endS, label:row.label || null,
      category:row.category || 'normal', source:row.source || (row.suggested ? 'auto' : 'manual')};
  });
  changingReviewSegment = true;
  refreshTimelineActions();
  const status = $(statusId);
  status.textContent = '正在登记' + (batch ? ' ' + clips.length + ' 段' : '') + '…';
  $('reviewTimelineProgress').hidden = false;
  try {
    const result = await post('/api/workflow-segments/timeline', {session_id:session, replace, clips,
      nonoverlapping:Boolean(batch)});
    notifyEgoCaptureUpdated();
    if (session !== reviewSessionId) return;
    timelineGroups = timelineGroups.flatMap(item => {
      if (!committedGroups.has(item)) return [item];
      const rest = item.parts.filter(row => !parts.includes(row));
      return rest.length ? [{...item,parts:rest}] : [];
    });
    if (reviewSuggestionSettings) {
      const edited = [...committedGroups].flatMap(item => item.bases).filter(row => row.editKey && !parts.some(part =>
        sameSuggestionInterval(row, part.startS, part.endS)));
      if (edited.length) {
        for (const row of edited) reviewSuggestionSettings.dismissed.add(row.editKey);
        saveSuggestionSettings(reviewSuggestionSettings, '');
      }
    }
    timelineUndo = [];
    timelineSelection = null;
    if (fromImportQueue) for (const row of parts) timelineImportQueue.delete(timelineKey(row));
    pendingReviewSegment = !fromImportQueue && result.clips.length ? {session, name:result.clips[0].segmentId} : null;
    await loadSessionDetail(session);
    if (session !== reviewSessionId) return;
    status.textContent = result.manualEventsWarning || (clips.length ?
      clips.length + ' 段已登记，可在 01 查看进度。' : '已从工作流 01 撤下。');
    if (batch && !fromImportQueue && result.clips.length && !$('review').hidden)
      navigateToSuggestedWorkflow(result.clips[0]);
  } catch (error) {
    if (session === reviewSessionId) status.textContent = error.message;
  } finally {
    $('reviewTimelineProgress').hidden = true;
    changingReviewSegment = false;
    refreshTimelineActions();
  }
}

function moveReviewTimeline(anchor, ratio, span) {
  span = Math.min(reviewDuration, Math.max(.2, span));
  if (!(span > 0)) return;
  const start = Math.min(reviewDuration - span, Math.max(0, anchor - ratio * span));
  timelineView = [start, start + span];
  if (!timelineDraw) timelineDraw = requestAnimationFrame(() => {
    timelineDraw = 0;
    drawReviewTouchCurve();
  });
}

function timelineZoom(factor) {
  const [start, end] = reviewTouchBounds(), span = end - start;
  const anchor = Math.min(end, Math.max(start, reviewTimeS ?? (start + end) / 2));
  moveReviewTimeline(anchor, (anchor - start) / span, span * factor);
}

function positionReviewBand(band, from, to, start, end) {
  band.style.left = ((from - start) / (end - start) * 100) + '%';
  band.style.width = ((to - from) / (end - start) * 100) + '%';
}

function renderReviewTouchBands(ranges, start, end) {
  const track = $('reviewTouchSegments');
  currentTouchBand = null;
  reviewTouchBands = [];
  const staged = row => timelineImportQueue.has(timelineKey(row));
  const layers = [
    ['automatic', '自动分段', ranges.filter(row => timelineIsAutomatic(row) && !staged(row))],
    ['import', '已导入', ranges.filter(row => row.workflow || staged(row))],
    ['recording', '录制／草稿', [
      ...reviewTimelineActiveRanges().map(([startS,endS]) => ({
        startS,endS,name:'录制',timelineSource:true,source:'manual'
      })),
      ...ranges.filter(row => !row.workflow && !timelineIsAutomatic(row))
    ]]
  ];
  const lanes = layers.map(([layer, label, rows]) => {
    const lane = document.createElement('div');
    lane.className = 'review-touch-lane';
    lane.dataset.layer = layer;
    lane.setAttribute('aria-label', label);
    const occupied = [];
    for (const row of [...rows].sort((a,b) => a.startS - b.startS)) {
      const from = Math.max(start, row.startS), to = Math.min(end, row.endS);
      if (to <= from) continue;
      let slot = occupied.findIndex(right => right <= from + .000001);
      if (slot < 0) slot = occupied.length;
      occupied[slot] = to;
      const band = document.createElement('div'), name = row.label || row.name;
      band.className = 'review-touch-segment';
      band.dataset.timelineId = timelineKey(row);
      const waiting = staged(row);
      band.classList.toggle('suggested', timelineIsAutomatic(row) && !waiting);
      band.classList.toggle('staged', waiting);
      band.classList.toggle('multi-selected', timelineAutoSelection.has(band.dataset.timelineId));
      band.classList.toggle('editing', band.dataset.timelineId === timelineSelection);
      band.classList.toggle('recorded-source', Boolean(row.timelineSource));
      band.style.top = slot * 25 + 'px';
      band.title = name + ' · ' + row.startS.toFixed(3) + '–' + row.endS.toFixed(3) + ' s';
      band.setAttribute('role', 'button');
      band.setAttribute('tabindex', '0');
      band.setAttribute('aria-label', band.title);
      if (row.timelineSource) band.dataset.source = 'true';
      positionReviewBand(band, from, to, start, end);
      const caption = document.createElement('span');
      caption.textContent = waiting ? '待添加 · ' + name : name;
      if (waiting) band.setAttribute('aria-label', '待添加 · ' + band.title);
      if (timelineIsAutomatic(row) && !waiting)
        band.setAttribute('aria-pressed', String(timelineAutoSelection.has(band.dataset.timelineId)));
      band.append(caption);
      if (!row.timelineSource && !waiting && timelineBoundsFor(row)) {
        band.classList.add('editable');
        for (const [edge, label] of [['startS','调整起点'],['endS','调整终点']]) {
          if (edge === 'startS' ? row.startS < start : row.endS > end) continue;
          const marker = document.createElement('span');
          marker.className = 'review-touch-edge';
          marker.dataset.edge = edge;
          marker.title = label;
          band.append(marker);
        }
      }
      lane.append(band);
      reviewTouchBands.push({from,to,band,source:row,suggested:row.suggested});
    }
    lane.style.height = Math.max(1, occupied.length) * 25 + 'px';
    return lane;
  });
  track.replaceChildren(...lanes);
  $('reviewTouchLaneLabels').replaceChildren(...lanes.map(lane => {
    const label = document.createElement('span');
    label.textContent = lane.getAttribute('aria-label');
    label.style.height = Number.parseFloat(lane.style.height) + 1 + 'px';
    return label;
  }));
  if (timelineDrag?.previewBand) track.append(timelineDrag.previewBand);
  const height = lanes.reduce((sum, lane) => sum + Number.parseFloat(lane.style.height) + 1, 0);
  track.closest('.review-touch-chart').style.setProperty('--review-track-height', height + 'px');
  track.hidden = !(end > start);
  refreshTimelineActions();
}

function timelineTimeAt(event, box = $('reviewTouchSegments').getBoundingClientRect()) {
  const [start, end] = reviewTouchBounds();
  return start + (end - start) * Math.min(1, Math.max(0, (event.clientX - box.left) / box.width));
}

const timelineTrack = $('reviewTouchSegments');
const timelineImportColumn = $('reviewRegisteredSegments');

function clearTimelineImportDrag() {
  timelineListDrag = null;
  timelineImportColumn.classList.remove('drop-ready');
  timelineTrack.querySelector('[data-layer="import"]')?.classList.remove('drop-ready');
}

function handleTimelineListDrop(event, target) {
  if (!target || !timelineListDrag) return;
  event.preventDefault();
  if (event.type === 'dragover') {
    target.classList.add('drop-ready');
    event.dataTransfer.dropEffect = 'move';
    return;
  }
  const rows = timelineSelectionForImport(timelineListDrag);
  clearTimelineImportDrag();
  stageTimelineSuggestions(rows);
}

timelineImportColumn.ondragover = timelineImportColumn.ondrop = event =>
  handleTimelineListDrop(event, timelineImportColumn);
timelineImportColumn.ondragleave = event => {
  if (!timelineImportColumn.contains(event.relatedTarget)) timelineImportColumn.classList.remove('drop-ready');
};
timelineTrack.ondragover = timelineTrack.ondrop = event =>
  handleTimelineListDrop(event, event.target.closest('[data-layer="import"]'));
timelineTrack.ondragleave = event => {
  const lane = event.target.closest('[data-layer="import"]');
  if (lane && !lane.contains(event.relatedTarget)) lane.classList.remove('drop-ready');
};

function timelineDropTarget(event) {
  return [timelineTrack.querySelector('[data-layer="import"]'), timelineImportColumn].find(target => {
    if (!target) return false;
    const box = target.getBoundingClientRect();
    return event.clientX >= box.left && event.clientX <= box.right &&
      event.clientY >= box.top && event.clientY <= box.bottom;
  });
}

function previewTimelineRow(row, extend) {
  if (timelineIsAutomatic(row) && !timelineImportQueue.has(timelineKey(row)))
    selectTimelineSuggestion(row, extend);
  else timelineSelect(row);
}

timelineTrack.onpointerdown = event => {
  if (event.button !== 0 || changingReviewSegment || registeringSuggestion) return;
  const band = event.target.closest('[data-timeline-id]');
  const row = reviewTouchBands.find(item => item.band === band)?.source;
  const time = timelineTimeAt(event);
  if (row && timelineImportQueue.has(timelineKey(row))) {
    event.preventDefault();
    timelineSelect(row);
    return;
  }
  if (timelineTool === 'cut') {
    event.preventDefault();
    $('reviewPlayer').focus({preventScroll:true});
    if (row) timelineCut(row, time);
    return;
  }
  const bounds = row && !row.timelineSource ? timelineBoundsFor(row) :
    reviewTimelineActiveRanges().find(([lo, hi]) => lo <= time && time <= hi);
  if (!bounds) {
    if (row && !row.timelineSource) previewTimelineRow(row, event.shiftKey);
    return;
  }
  event.preventDefault();
  $('reviewPlayer').focus({preventScroll:true});
  stopReviewPlayback();
  const edge = event.target.closest('[data-edge]')?.dataset.edge;
  timelineDrag = {pointer:event.pointerId, row, band, edge, time, x:event.clientX, y:event.clientY, bounds};
  timelineTrack.setPointerCapture(event.pointerId);
};
timelineTrack.onpointermove = event => {
  const drag = timelineDrag;
  if (drag?.pointer !== event.pointerId || Math.hypot(event.clientX - drag.x, event.clientY - drag.y) < 3 &&
      !drag.preview && !drag.drop) return;
  drag.drop?.classList.remove('drop-ready');
  drag.drop = timelineIsAutomatic(drag.row) && !drag.edge ? timelineDropTarget(event) : null;
  if (drag.drop) {
    drag.drop.classList.add('drop-ready');
    drag.previewBand?.remove();
    drag.preview = drag.previewBand = null;
    return;
  }
  if (Math.abs(event.clientX - drag.x) < 3 && !drag.preview) return;
  const [lo, hi] = drag.bounds, time = timelineSnap(timelineTimeAt(event), lo, hi);
  const row = drag.row;
  let startS, endS;
  if (drag.edge === 'startS') [startS,endS] = [time,row.endS];
  else if (drag.edge === 'endS') [startS,endS] = [row.startS,time];
  else if (row && !row.timelineSource) {
    const length = row.endS - row.startS;
    startS = Math.min(hi - length, Math.max(lo, timelineSnap(row.startS + time - drag.time, lo, hi)));
    endS = startS + length;
  } else {
    const origin = timelineSnap(drag.time, lo, hi);
    [startS,endS] = [Math.min(origin,time),Math.max(origin,time)];
  }
  if (!timelineValid({startS,endS})) return;
  drag.preview = {startS,endS};
  const [start, end] = reviewTouchBounds();
  if (!drag.previewBand) {
    drag.previewBand = document.createElement('div');
    drag.previewBand.className = 'review-touch-segment review-timeline-drag';
    timelineTrack.append(drag.previewBand);
  }
  positionReviewBand(drag.previewBand, Math.max(start,startS), Math.min(end,endS), start,end);
};
function finishTimelineDrag(event) {
  const drag = timelineDrag;
  if (drag?.pointer !== event.pointerId) return;
  timelineDrag = null;
  drag.drop?.classList.remove('drop-ready');
  drag.previewBand?.remove();
  if (event.type === 'pointercancel') return;
  if (timelineIsAutomatic(drag.row) && !drag.edge &&
      Math.hypot(event.clientX - drag.x, event.clientY - drag.y) >= 3 && timelineDropTarget(event)) {
    stageTimelineSuggestions(timelineSelectionForImport(drag.row));
    return;
  }
  if (!drag.preview) {
    if (drag.row && !drag.row.timelineSource) previewTimelineRow(drag.row, event.shiftKey);
    else seekReviewTime(drag.time);
    return;
  }
  const original = drag.row && !drag.row.timelineSource ? drag.row : null;
  const base = original || {name:'clip',source:'manual'};
  const part = timelinePart(base, drag.preview.startS, drag.preview.endS);
  timelineCommit(original ? [timelineGroup(original)] : [], original ? [timelineKey(original)] : [], [part], part);
}
timelineTrack.onpointerup = timelineTrack.onpointercancel = finishTimelineDrag;
timelineTrack.onkeydown = event => {
  if (!['Enter',' '].includes(event.key)) return;
  const row = reviewTouchBands.find(item => item.band === event.target)?.source;
  if (row && !row.timelineSource) {
    event.preventDefault();
    event.stopPropagation();
    previewTimelineRow(row, event.shiftKey);
  }
};
$('reviewTouchTrace').addEventListener('wheel', event => {
  const box = timelineTrack.getBoundingClientRect();
  const [start,end] = reviewTouchBounds(), span = end - start;
  if (!box.width || !span || timelineDrag || event.target.closest('input,button,select')) return;
  event.preventDefault();
  const scale = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 120 : 1;
  if (event.shiftKey || Math.abs(event.deltaX) > Math.abs(event.deltaY)) {
    moveReviewTimeline(start + (event.deltaX || event.deltaY) * scale * span / box.width, 0, span);
  } else {
    const ratio = Math.min(1, Math.max(0, (event.clientX - box.left) / box.width));
    moveReviewTimeline(start + ratio * span, ratio, span * Math.exp(Math.max(-1, Math.min(1, event.deltaY * scale * .003))));
  }
}, {passive:false});
$('reviewTimelineSelect').onclick = () => timelineSetTool('select');
$('reviewTimelineCut').onclick = () => timelineSetTool('cut');
$('reviewTimelineZoomIn').onclick = () => timelineZoom(.65);
$('reviewTimelineZoomOut').onclick = () => timelineZoom(1.55);
$('reviewTimelineFit').onclick = () => moveReviewTimeline(0, 0, reviewDuration);
$('reviewTimelineDelete').onclick = timelineDeleteSelected;
$('reviewTimelineUndo').onclick = timelineUndoEdit;
$('reviewTimelineApply').onclick = () => {
  const row = timelineSelectedRow();
  if (timelineIsAutomatic(row)) stageTimelineSuggestions(timelineSelectionForImport(row));
  else timelinePublish();
};
$('reviewTimelineBatch').onclick = () => {
  const automatic = timelineAutomaticRows();
  const selected = automatic.filter(row => timelineAutoSelection.has(timelineKey(row)));
  if (automatic.length) stageTimelineSuggestions(selected.length ? selected : automatic);
  else timelinePublish(timelineBatchCandidates().filter(row => !timelineIsAutomatic(row)));
};
for (const [id, statusId] of [['reviewImportAdd', 'reviewImportStatus'],
  ['reviewTimelineImportAdd', 'reviewTimelineStatus']]) {
  $(id).onclick = () => {
    const rows = [...timelineImportQueue.values()];
    if (rows.length && !rows.some(timelineOverlapsImported))
      timelinePublish(rows, {fromImportQueue:true, statusId});
  };
}
$('reviewPlaySelected').onchange = () => selectReviewRange(selectedReviewRange, reviewTimeS);
$('reviewTimelineMerge').onclick = () => {
  const row = timelineSelectedRow(), next = row && timelineNeighbor(row);
  if (!next || changingReviewSegment || registeringSuggestion) return;
  const part = timelinePart(row, row.startS, next.endS);
  if (!timelineValid(part)) return;
  timelineCommit([...new Set([timelineGroup(row), timelineGroup(next)])],
    [timelineKey(row),timelineKey(next)], [part], part);
};

async function changeRegisteredReviewSegment(row, action) {
  if (action !== 'delete' || changingReviewSegment || registeringSuggestion) return;
  const session = reviewSessionId;
  if (!window.confirm('删除片段「' + (row.label || row.name) + '」？这会从工作流 01 撤下该段。')) return;
  changingReviewSegment = true;
  refreshTimelineActions();
  try {
    await post('/api/workflow-segments/change', {session_id:session, identity:row.workflow, action});
    notifyEgoCaptureUpdated();
    if (session === reviewSessionId) {
      timelineGroups = timelineGroups.filter(group => !group.bases.some(base => base.workflow?.clip === row.workflow.clip));
      timelineUndo = [];
      if (selectedReviewRange?.workflow?.clip === row.workflow.clip) timelineSelection = selectedReviewRange = null;
      await loadSessionDetail(session);
    }
  } catch (error) { if (session === reviewSessionId) toast(error.message); }
  finally { changingReviewSegment = false; refreshTimelineActions(); }
}

function drawReviewTouchCurve() {
  const [start, end] = reviewTouchBounds();
  visibleReviewTouchCurves = reviewTouchCurves.map(curve => ({
    ...curve, samples:curve.samples.filter(([time]) => time >= start && time <= end)
  })).filter(curve => curve.samples.some(([,value]) => Number.isFinite(value)));
  for (const hand of ['left', 'right']) {
    const curve = visibleReviewTouchCurves.find(series => series.hand === hand);
    const legend = $('reviewTouch-' + hand);
    legend.hidden = !curve;
    if (curve) legend.title = curve.aligned ? '视触校准时间' : '电脑接收时间';
  }
  const spans = reviewTouchEvents.intervals.filter(span => span.region === 'any_taxel' &&
    span.start_s < end && (span.end_s ?? span.last_observed_s) > start);
  const markers = reviewTouchEvents.events.filter(({t_s}) => t_s >= start && t_s <= end);
  const hasCurve = visibleReviewTouchCurves.length > 0;
  const trace = $('reviewTouchTrace');
  const ranges = timelineRows();
  trace.hidden = start >= end;
  trace.classList.toggle('no-touch-curves', !hasCurve);
  $('reviewTouchTitle').textContent = hasCurve ? '触觉响应' : spans.length || markers.length ? '触觉事件' : '分段';
  renderReviewTouchBands(ranges, start, end);
  $('reviewEventKey').hidden = !spans.length && !markers.length;
  if (trace.hidden) return;
  const canvas = $('reviewTouchCurve');
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  const xAt = time => (time - start) / (end - start) * width;
  for (const {from, to, suggested, source} of reviewTouchBands) {
    if (source.timelineSource) continue;
    const left = xAt(from), right = xAt(to);
    ctx.fillStyle = suggested ? 'rgba(100, 173, 230, .08)' : 'rgba(100, 173, 230, .16)';
    ctx.fillRect(left, 0, right - left, height);
    ctx.strokeStyle = suggested ? '#4d7798' : '#82b6d7';
    ctx.setLineDash(suggested ? [3, 3] : []);
    ctx.beginPath();
    for (const edge of [left, right]) {
      const x = Math.max(.5, Math.min(width - .5, Math.round(edge) + .5));
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
    }
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.fillStyle = 'rgba(85, 201, 169, .13)';
  for (const span of spans) {
    const from = xAt(Math.max(start, span.start_s));
    const to = xAt(Math.min(end, span.end_s ?? span.last_observed_s));
    ctx.fillRect(from, 0, to - from, height);
  }
  const tickCount = width < 425 ? 2 : width < 720 ? 4 : 6;
  const ticks = Array.from({length:tickCount + 1}, (_, index) => {
    const fraction = index / tickCount;
    const x = Math.max(.5, Math.min(width - .5, fraction * width));
    ctx.strokeStyle = 'rgba(128, 159, 178, .18)';
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
    const label = document.createElement('span');
    label.style.left = (100 * fraction) + '%';
    const time = start + fraction * (end - start);
    const boundary = index === 0 || index === tickCount;
    const text = boundary ? time.toFixed(3).replace(/\.?0+$/, '')
      : time.toFixed(end - start >= 20 ? 0 : end - start >= 4 ? 1 : 2);
    label.textContent = text + ' s';
    return label;
  });
  $('reviewTouchTicks').replaceChildren(...ticks);
  const top = 2, bottom = height - 2;
  ctx.strokeStyle = 'rgba(128, 159, 178, .27)';
  ctx.beginPath();
  for (const y of [top, height / 2, bottom]) {
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
  }
  ctx.stroke();
  ctx.lineWidth = 1.5;
  ctx.lineJoin = 'round';
  const strokeRun = run => {
    if (!run.length) return;
    const [firstX, firstY] = run[0];
    ctx.beginPath();
    ctx.moveTo(firstX, firstY);
    for (const [x,y] of run.slice(1)) ctx.lineTo(x,y);
    if (run.length === 1) ctx.lineTo(firstX + 1, firstY);
    ctx.stroke();
    ctx.lineTo(run.at(-1)[0], bottom);
    ctx.lineTo(firstX, bottom);
    ctx.closePath();
    ctx.fill();
  };
  for (const {hand, samples} of visibleReviewTouchCurves) {
    const right = hand === 'right';
    const color = right ? '170, 176, 253' : '98, 220, 194';
    const shade = ctx.createLinearGradient(0, top, 0, bottom);
    shade.addColorStop(0, 'rgba(' + color + ', ' + (visibleReviewTouchCurves.length > 1 ? .16 : .30) + ')');
    shade.addColorStop(1, 'rgba(' + color + ', .035)');
    ctx.fillStyle = shade;
    ctx.strokeStyle = right ? '#bec3ff' : '#79ddc9';
    ctx.setLineDash(right ? [5, 3] : []);
    let run = [];
    for (const [time, value] of samples) {
      if (!Number.isFinite(value)) {
        strokeRun(run);
        run = [];
      } else {
        run.push([(time - start) / (end - start) * width, bottom - value / 100 * (bottom - top)]);
      }
    }
    strokeRun(run);
  }
  const marksByPixel = new Map();
  for (const event of markers) {
    const pixel = Math.min(width - 1, Math.round(xAt(event.t_s) / 4) * 4);
    marksByPixel.set(pixel, event.kind.endsWith('_candidate') || marksByPixel.get(pixel));
  }
  for (const [pixel, candidate] of marksByPixel) {
    ctx.fillStyle = candidate ? '#f0bf62' : '#7bd6ac';
    ctx.fillRect(pixel, 0, 2, candidate ? 11 : 6);
  }
  positionReviewTouchCursor(reviewTimeS);
}
new ResizeObserver(entries => {
  if (entries[0].contentRect.width) drawReviewTouchCurve();
}).observe($('reviewTouchCurve'));
const timelineRuler = $('reviewTouchTicks');
let timelineScrub = null, timelineScrubFrame = 0;
timelineRuler.onpointerdown = event => {
  if (event.button !== 0) return;
  $('reviewPlayer').focus({preventScroll:true});
  timelineRuler.setPointerCapture(event.pointerId);
  timelineScrub = event.pointerId;
  seekReviewTime(timelineTimeAt(event));
};
timelineRuler.onpointermove = event => {
  if (timelineScrub !== event.pointerId) return;
  const time = timelineTimeAt(event);
  cancelAnimationFrame(timelineScrubFrame);
  timelineScrubFrame = requestAnimationFrame(() => seekReviewTime(time));
};
timelineRuler.onpointerup = timelineRuler.onpointercancel = event => {
  if (timelineScrub !== event.pointerId) return;
  timelineScrub = null;
  cancelAnimationFrame(timelineScrubFrame);
  if (event.type === 'pointerup') seekReviewTime(timelineTimeAt(event));
};
$('reviewTouchCurve').onclick = event => {
  $('reviewPlayer').focus({preventScroll:true});
  seekReviewTime(timelineTimeAt(event));
};

function positionReviewTouchCursor(time) {
  const cursor = $('reviewTouchCursor');
  const [start, end] = reviewTouchBounds();
  cursor.hidden = !Number.isFinite(time) || time < start || time > end || end <= start;
  if (!cursor.hidden) cursor.style.left = ((time - start) / (end - start) * 100) + '%';
  const active = cursor.hidden ? null : reviewTouchBands.findLast(row => !row.source.timelineSource && row.from <= time &&
    (time < row.to || (time === end && time === row.to)))?.band;
  if (active !== currentTouchBand) {
    currentTouchBand?.classList.remove('current');
    active?.classList.add('current');
    currentTouchBand = active;
  }
  return !cursor.hidden;
}

function updateReviewCursor(time) {
  reviewTimeS = time;
  const inRange = positionReviewTouchCursor(time);
  for (const {hand, samples} of visibleReviewTouchCurves) {
    let lo = 0, hi = samples.length;
    while (lo < hi) {
      const middle = (lo + hi) >>> 1;
      if (samples[middle][0] < time) lo = middle + 1;
      else hi = middle;
    }
    const [before, after] = [samples[lo - 1], samples[lo]];
    const nearest = !before || (after && time - before[0] > after[0] - time) ? after : before;
    const show = inRange && nearest && Math.abs(nearest[0] - time) <= .25 && Number.isFinite(nearest[1]);
    const value = show ? Math.round(nearest[1]) + '%' : '—';
    const label = $('reviewTouch-' + hand).querySelector('.review-touch-value');
    if (label.textContent !== value) label.textContent = value;
  }
  if (reviewGloveOpen()) queueRecordedPressure(time);
}
function seekReviewTime(time, tolerance = .15) {
  stopReviewPlayback();
  if (!Number.isFinite(time) || !reviewSessionId) return;
  const [start, end] = reviewPlaybackBounds();
  time = Math.max(start, Math.min(time, $('reviewPlaySelected').checked ? Math.max(start, end - .000001) : end));
  if (reviewLast >= reviewFirst) {
    const next = Math.min(reviewLast, Math.max(reviewFirst, lowerReviewFrame(time)));
    const previous = Math.max(reviewFirst, next - 1);
    const index = Math.abs(reviewFrames[previous].t_s - time) <= Math.abs(reviewFrames[next].t_s - time)
      ? previous : next;
    if (Math.abs(reviewFrames[index].t_s - time) <= tolerance) {
      showReviewFrame(index, time);
      return;
    }
  }
  showReviewFrame(-1, time);
}
async function loadPolicyLabels() {
  const request = ++policyRequest;
  const identity = selectedReviewRange?.workflow;
  const status = $('policyLabelStatus');
  $('refreshPolicyLabels').disabled = !identity;
  $('policyLabels').replaceChildren();
  if (!identity) {
    status.textContent = '选择已加入工作流的片段后查看。';
    return;
  }
  if (!$('reviewToolExtras').open || !$('reviewPolicy').open) return;
  status.textContent = '正在查找当前片段的工作流 04 回执…';
  try {
    const result = await api('/api/policy-labels?' + new URLSearchParams(identity));
    if (request !== policyRequest) return;
    if (!result.events?.length) {
      status.textContent = result.message;
      return;
    }
    status.textContent = 'Isaac 回放候选 · ' + result.execution + (result.physicalPass ? ' · 物理任务已通过' : ' · 物理任务未验收');
    const fingerNames = {thumb:'拇指', index:'食指', middle:'中指', ring:'无名指', little:'小指'};
    for (const [index, event] of result.events.entries()) {
      const row = document.createElement('div');
      row.className = 'policy-label';
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'small';
      button.textContent = event.startS.toFixed(3) + '–' + event.endS.toFixed(3) + ' s · ' + fingerNames[event.finger] + '承载候选';
      button.onclick = () => seekReviewTime(event.startS);
      const choice = document.createElement('select');
      choice.setAttribute('aria-label', button.textContent + '的复查结果');
      choice.add(new Option('待复查', 'pending'));
      choice.add(new Option('保留标注', 'confirmed'));
      choice.add(new Option('否定候选', 'rejected'));
      let saved = result.decisions?.[index] || 'pending';
      choice.value = saved;
      choice.onchange = async () => {
        choice.disabled = true;
        try {
          const decision = await post('/api/policy-labels/review', {
            segment:identity, traceSha256:result.traceSha256, index, choice:choice.value
          });
          saved = decision.choice;
          toast('已保存此片段的 04 候选复查。');
        } catch (error) {
          toast(error.message);
          choice.value = saved;
        } finally {
          choice.disabled = false;
        }
      };
      row.append(button, choice);
      $('policyLabels').append(row);
    }
  } catch (error) {
    if (request === policyRequest) status.textContent = '读取 04 候选失败 · ' + error.message;
  }
}
function selectReviewRange(range, position = null) {
  stopReviewPlayback();
  const previous = selectedReviewRange;
  selectedReviewRange = range;
  timelineSelection = range ? timelineKey(range) : null;
  if (timelineSelection !== (previous ? timelineKey(previous) : null)) $('reviewPlaySelected').checked = false;
  const [start, end] = reviewPlaybackBounds();
  reviewFirst = lowerReviewFrame(start);
  reviewLast = $('reviewPlaySelected').checked ? lowerReviewFrame(end) - 1 : reviewFrames.length - 1;
  const count = Math.max(0, reviewLast - reviewFirst + 1);
  const slider = $('reviewSlider');
  const qcRate = count > 1 ? (count - 1) / (reviewFrames[reviewLast].t_s - reviewFrames[reviewFirst].t_s) : 0;
  $('reviewStereoRate').textContent = reviewStereoCache ? reviewStereoCache.fps.toFixed(1) + ' fps · 共享双目缓存'
    : Number.isFinite(qcRate) && qcRate > 0 ? qcRate.toFixed(1) + ' fps · QC 抽样预览' : '';
  slider.min = start;
  slider.max = end;
  slider.value = start;
  slider.disabled = end <= start || (!count && !reviewTouchCurves.length && !reviewExoViews.length);
  $('reviewPlay').disabled = count < 2;
  $('reviewTimelineStart').textContent = formatReviewTime(start);
  $('reviewTimelineEnd').textContent = formatReviewTime(end);
  drawReviewTouchCurve();
  if (position !== null && position >= start && position <= end) {
    seekReviewTime(position);
  } else {
    showReviewFrame(count ? reviewFirst : -1, count ? null : start);
  }
  updateReviewActions();
  updateReviewAnnotations();
  if ($('reviewAnnotations').open) {
    for (const row of $('reviewSuggestionRows').children) {
      const button = row.querySelector('button[data-suggestion-start]');
      row.classList.toggle('review-suggestion-previewed', Boolean(button && range &&
        sameSuggestionInterval({startS:Number(button.dataset.suggestionStart), endS:Number(button.dataset.suggestionEnd)},
                               range.startS, range.endS)));
    }
  }
}
function renderReviewSegments(segments, id, position) {
  const select = $('reviewSegment'), previous = selectedReviewRange;
  const wanted = pendingReviewSegment?.session === id ? pendingReviewSegment.name : null;
  if (wanted) pendingReviewSegment = null;
  reviewSegments = segments;
  select.replaceChildren(...(reviewTaskRange ? [] : [new Option('整条会话', '')]));
  for (const [index,row] of segments.entries()) {
    const outcome = {success:'成功',failed:'失败',incomplete:'未完成'}[row.outcome];
    const description = [row.label || row.name,
      row.startS.toFixed(2) + '–' + row.endS.toFixed(2) + ' s',
      outcome, row.workflow ? '已登记' : '录制分段'].filter(Boolean).join(' · ');
    select.add(new Option(description, String(index)));
  }
  let index = segments.findIndex(row => wanted ? row.name === wanted :
    previous?.session === id && row.name === previous.name &&
    row.startS === previous.startS && row.endS === previous.endS);
  if (!wanted && index < 0 && previous?.session === id && previous.custom) {
    selectReviewRange(previous, position);
    return;
  }
  if (index < 0 && reviewTaskRange) index = segments.findIndex(row =>
    row.startS === reviewTaskRange[0] && row.endS === reviewTaskRange[1]);
  select.value = index < 0 ? '' : String(index);
  chooseReviewSegment(wanted ? segments[index]?.startS ?? position : position);
}
function chooseReviewSegment(position = reviewTimeS) {
  const value = $('reviewSegment').value;
  const row = value === '' ? null : reviewSegments[Number(value)];
  selectReviewRange(row ? {...row, session:reviewSessionId} : null, position);
}
$('reviewSegment').addEventListener('change', () => chooseReviewSegment());
window.openCaptureSegment = (session, name) => openSessionReview(session, name).catch(error => toast(error.message));

function decodeReviewImage(url, current) {
  if (current.getAttribute('src') === url && current.complete && current.naturalWidth)
    return Promise.resolve(current);
  const candidate = new Image();
  candidate.src = url;
  return candidate.decode().then(() => candidate, () => null);
}

function showReviewImage(previous, decoded) {
  if (!decoded) previous.removeAttribute('src');
  if (!decoded || previous === decoded) return previous;
  if (previous.id) decoded.id = previous.id;
  decoded.className = previous.className;
  decoded.alt = previous.alt;
  previous.replaceWith(decoded);
  return decoded;
}

function showReviewExo(view, matched) {
  const {camera, figure, status, video, empty, download} = view;
  const raw = !matched;
  figure.classList.toggle('review-camera-unsynced', raw);
  const previewLabel = view.syncLabel ? view.syncLabel + ' · 此刻无匹配帧，显示原片' : '原片预览 · 未对时';
  status.firstChild.nodeValue = raw ? previewLabel : view.syncLabel;
  status.title = raw && view.syncLabel ? '当前时刻无对应帧' : camera.reason || '';
  download.hidden = !raw || !view.originalUnavailable;
  const showVideo = raw && Boolean(camera.video_url) && !view.originalUnavailable;
  const showPoster = raw && view.originalUnavailable && Boolean(camera.poster_url);
  if (!showVideo) video.pause();
  if (showVideo && !video.hasAttribute('src')) video.src = capturePath(camera.video_url);
  video.hidden = !showVideo;
  if (showPoster) {
    const poster = capturePath(camera.poster_url);
    if (view.image.getAttribute('src') !== poster) view.image.src = poster;
  } else {
    view.image = showReviewImage(view.image, matched);
  }
  view.image.hidden = !matched && !showPoster;
  empty.hidden = showVideo || !view.image.hidden;
}

function renderReviewExo(cameras) {
  const key = JSON.stringify(cameras);
  if (key === reviewExoKey) return;
  reviewExoKey = key;
  for (const view of reviewExoViews) {
    view.video.removeAttribute('src');
    view.video.load();
    view.figure.remove();
  }
  const grid = $('reviewCameraGrid');
  reviewExoViews = cameras.map(camera => {
    const figure = document.createElement('figure');
    figure.className = 'review-camera review-exo-camera';
    figure.dataset.exoRole = camera.id;

    const caption = document.createElement('figcaption');
    const title = document.createElement('span');
    const roleNumber = camera.id.match(/\d+$/)?.[0];
    const role = roleNumber ? 'EXO ' + roleNumber : 'EXO';
    const titleText = camera.label && camera.label !== role ? role + ' · ' + camera.label : role;
    title.textContent = titleText;
    const status = document.createElement('span');
    status.className = 'review-camera-status muted';
    const syncLabel = {host_receipt:'主机时间对齐', offset_only:'仅时差校正',
      offset_and_drift:'二维码对时'}[camera.sync];
    const download = document.createElement('a');
    download.className = 'tool-link';
    if (camera.video_url) download.href = capturePath(camera.video_url);
    download.download = '';
    download.textContent = ' · 下载原片';
    download.hidden = true;
    status.append(document.createTextNode(''), download);
    caption.append(title, status);

    const feed = document.createElement('div');
    feed.className = 'feed';
    const video = document.createElement('video');
    video.className = 'review-video';
    video.preload = 'metadata';
    video.playsInline = true;
    video.muted = true;
    video.controls = true;
    video.setAttribute('aria-label', titleText + '原片');
    if (camera.poster_url) video.poster = capturePath(camera.poster_url);
    const image = document.createElement('img');
    image.className = 'review-image';
    image.alt = titleText;
    const empty = document.createElement('span');
    empty.className = 'empty';
    feed.append(video, image, empty);
    figure.append(caption, feed);
    grid.append(figure);

    empty.textContent = '原片不可用';
    const view = {camera, figure, status, syncLabel, video, image, empty, download, originalUnavailable: false};
    video.addEventListener('error', () => {
      if (!figure.isConnected) return;
      view.originalUnavailable = true;
      if (figure.classList.contains('review-camera-unsynced')) showReviewExo(view, null);
    });
    video.hidden = image.hidden = empty.hidden = true;
    return view;
  });
}

function loadReviewExo(view, time) {
  const {camera, image} = view;
  if (!camera.frame_url || !Number.isFinite(time) || time < camera.start_s || time > camera.end_s)
    return null;
  return decodeReviewImage(capturePath(camera.frame_url + '&time_s=' + time), image);
}

async function showReviewFrame(index, time = null) {
  const generation = ++reviewPairGeneration;
  const id = reviewSessionId;
  const frame = index >= reviewFirst && index <= reviewLast ? reviewFrames[index] : null;
  const cursor = time ?? frame?.t_s ?? null;
  const images = [$('reviewImage0'), $('reviewImage1')];
  const exo = reviewExoViews;
  // At an event between stereo exposures, all camera views follow the stereo frame actually shown.
  const exposure = frame?.t_s ?? cursor;
  const [heads, extras] = await Promise.all([
    Promise.all(images.map((image, eye) => {
      if (!frame || !id) return null;
      const url = reviewStereoCache ? '/api/stereo-frame?' + new URLSearchParams({
        id, eye, ns:eye === 0 ? frame.device_ns : frame.right_device_ns, v:reviewStereoCache.generation
      }) : '/api/image?' + new URLSearchParams({id, image:eye === 0 ? frame.image : frame.image1});
      return decodeReviewImage(capturePath(url), image);
    })),
    Promise.all(exo.map(view => loadReviewExo(view, exposure))),
  ]);
  if (generation !== reviewPairGeneration || id !== reviewSessionId) return;

  images.forEach((image, eye) => showReviewImage(image, heads[eye]));
  exo.forEach((view, camera) => showReviewExo(view, extras[camera]));
  reviewFrameIndex = frame ? index : -1;
  reviewFrameTimeS = frame?.t_s ?? null;
  updateReviewCursor(cursor);
  const count = Math.max(0, reviewLast - reviewFirst + 1);
  $('reviewPrevious').disabled = !count || (frame ? index <= reviewFirst : cursor <= reviewFrames[reviewFirst].t_s);
  $('reviewNext').disabled = !count || (frame ? index >= reviewLast : cursor >= reviewFrames[reviewLast].t_s);
  setReviewTimelinePosition(cursor);
  $('reviewFrameTag').textContent = (frame ? index - reviewFirst + 1 : 0) + ' / ' + count + ' 帧';
  updateReviewActions();
  $('reviewPlaybackNote').textContent = !frame || !id
    ? !id ? '' : count ? '这个时刻附近没有双目配对画面。' : '所选区间没有双目配对画面。'
    : !heads.every(Boolean) ? '一个或两个相机画面载入失败。'
      : time !== null && Math.abs(time - frame.t_s) >= .005 ? '对应画面 ' + formatReviewTime(frame.t_s) : '';
  $('reviewPlaybackNote').title = Number.isFinite(frame?.stereo_delta_ms)
    ? '双目设备时间差 ' + frame.stereo_delta_ms + ' ms' : '';
}

function setReviewTimelinePosition(time) {
  const label = formatReviewTime(time);
  $('reviewTime').textContent = label;
  const slider = $('reviewSlider');
  slider.setAttribute('aria-valuetext', label);
  if (Number.isFinite(time)) slider.value = time;
}

function stopReviewPlayback() {
  if (reviewPlaying) reviewPairGeneration++;
  reviewPlaying = false;
  reviewPlayRun++;
  clearTimeout(reviewTimer);
  clearTimeout(reviewSeekTimer);
  reviewTimer = reviewSeekTimer = null;
  $('reviewPlayText').textContent = '播放';
  $('reviewPlayIcon').textContent = '▶';
}

function scheduleReviewFrame(index, run, clock) {
  if (!reviewPlaying || run !== reviewPlayRun) return;
  const atEnd = index >= reviewLast;
  const now = performance.now();
  const due = atEnd ? now + 200 / clock.speed :
    clock.startedAt + (reviewFrames[index + 1].t_s - clock.startTime) * 1000 / clock.speed;
  reviewTimer = setTimeout(async () => {
    if (!reviewPlaying || run !== reviewPlayRun) return;
    if (atEnd) {
      if (!$('reviewLoop').checked) { stopReviewPlayback(); return; }
      await playReviewFrom(reviewFirst, run);
      return;
    }
    const time = clock.startTime + (performance.now() - clock.startedAt) * clock.speed / 1000;
    const upper = lowerReviewFrame(time);
    const dueIndex = reviewFrames[upper]?.t_s === time ? upper : upper - 1;
    // Keep every visible camera on the same exposure. Skip expired preview frames at high speeds.
    const next = Math.min(reviewLast, Math.max(index + 1, dueIndex));
    await showReviewFrame(next);
    scheduleReviewFrame(next, run, clock);
  }, Math.max(0, due - now));
}

async function playReviewFrom(index, run) {
  const clock = {startedAt:performance.now(), startTime:reviewFrames[index].t_s,
    speed:Number($('reviewSpeed').value) || 1};
  await showReviewFrame(index);
  scheduleReviewFrame(index, run, clock);
}

function toggleReviewPlayback() {
  if (reviewPlaying) { stopReviewPlayback(); return; }
  if (reviewLast - reviewFirst < 1) return;
  clearTimeout(reviewSeekTimer);
  reviewSeekTimer = null;
  reviewPlaying = true;
  $('reviewPlayText').textContent = '暂停';
  $('reviewPlayIcon').textContent = 'Ⅱ';
  const index = reviewFrameIndex < reviewFirst ? lowerReviewFrame(reviewTimeS ?? -Infinity) : reviewFrameIndex;
  playReviewFrom(index >= reviewLast ? reviewFirst : Math.max(reviewFirst, index), ++reviewPlayRun);
}

function stepReviewFrame(step) {
  stopReviewPlayback();
  if (reviewLast < reviewFirst) return;
  const next = reviewFrameIndex >= 0 ? reviewFrameIndex + step :
    lowerReviewFrame(reviewTimeS ?? -Infinity) + (step < 0 ? -1 : 0);
  showReviewFrame(Math.max(reviewFirst, Math.min(reviewLast, next)));
}

$('reviewPlay').onclick = toggleReviewPlayback;
$('reviewPrevious').onclick = () => stepReviewFrame(-1);
$('reviewNext').onclick = () => stepReviewFrame(1);
$('reviewSpeed').onchange = () => {
  if (!reviewPlaying) return;
  stopReviewPlayback();
  toggleReviewPlayback();
};
const pinnedReviewPlayer = $('reviewPlayer');
const reviewLayout = pinnedReviewPlayer.parentElement;
const reviewFrame = document.documentElement.classList.contains('capture-embedded') ? window.frameElement : null;
const reviewViewport = reviewFrame ? window.parent : window;
function visibleReviewFrameTop() {
  return reviewFrame.getBoundingClientRect().top + reviewFrame.clientTop;
}
let reviewViewportTick = 0;
function syncReviewPlayerViewport() {
  if (reviewViewportTick) return;
  reviewViewportTick = requestAnimationFrame(() => {
    reviewViewportTick = 0;
    if ($('review').hidden || $('reviewContent').hidden) return;
    const viewport = reviewViewport.visualViewport;
    const visibleTop = viewport?.offsetTop ?? 0;
    const visibleHeight = viewport?.height ?? reviewViewport.innerHeight;
    if (reviewFrame) {
      // Scrolling the outer workspace moves the iframe, while its own scroll position stays at zero.
      reviewLayout.style.setProperty('--review-player-inset', Math.max(8, visibleTop + 8 - visibleReviewFrameTop()) + 'px');
    }
    reviewLayout.style.setProperty('--review-viewport-height', Math.round(visibleHeight) + 'px');
    reviewLayout.style.setProperty('--review-player-clearance', Math.ceil(pinnedReviewPlayer.getBoundingClientRect().height) + 16 + 'px');
  });
}
if (reviewFrame) reviewViewport.addEventListener('scroll', syncReviewPlayerViewport, {passive:true});
reviewViewport.addEventListener('resize', syncReviewPlayerViewport, {passive:true});
reviewViewport.visualViewport?.addEventListener('resize', syncReviewPlayerViewport, {passive:true});
reviewViewport.visualViewport?.addEventListener('scroll', syncReviewPlayerViewport, {passive:true});
new ResizeObserver(syncReviewPlayerViewport).observe(pinnedReviewPlayer);
$('reviewPlayer').addEventListener('keydown', event => {
  if (event.target.id === 'reviewCameraGrid' || event.altKey ||
      event.target.closest('input:not(#reviewSlider),textarea,select,[contenteditable="true"]')) return;
  const key = event.key.toLowerCase();
  if ((event.ctrlKey || event.metaKey) && key === 'z' && !event.shiftKey) {
    event.preventDefault();
    timelineUndoEdit();
    return;
  }
  if (event.ctrlKey || event.metaKey) return;
  if (key === 'c' || key === 'v') {
    timelineSetTool(key === 'c' ? 'cut' : 'select');
  } else if (key === 'delete' || key === 'backspace') {
    timelineDeleteSelected();
  } else if (key === '+' || key === '=' || key === '-') {
    timelineZoom(key === '-' ? 1.55 : .65);
  } else if (event.target.id !== 'reviewSlider' && event.target.closest('button,a,video')) return;
  else if (event.key === ' ') {
    if (!event.repeat) toggleReviewPlayback();
  } else if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
    const step = event.key === 'ArrowLeft' ? -1 : 1;
    if (event.shiftKey) seekReviewTime((reviewTimeS ?? reviewTouchBounds()[0]) + step * 5);
    else stepReviewFrame(step);
  } else if (event.key === 'Home' || event.key === 'End') {
    stopReviewPlayback();
    if (reviewLast >= reviewFirst) showReviewFrame(event.key === 'Home' ? reviewFirst : reviewLast);
  } else return;
  event.preventDefault();
});
$('sessionTable').addEventListener('click', event => {
  const button = event.target.closest('[data-session-id]');
  if (!button) return;
  const id = button.dataset.sessionId;
  if (button.dataset.view === 'delete') {
    deleteSessionById(id);
  } else if (button.dataset.view === 'workflow') {
    const session = sessions.find(row => row.session_id === id);
    window.parent.postMessage({type:'ego-capture-open-workflow', sessionId:id,
                               clip:session?.workflowSegments?.[0]}, location.origin);
  } else if (button.dataset.view === 'quality') {
    openQuality(id).catch(error => toast(error.message));
  } else if (button.dataset.view === 'intake') {
    openIntake(id).catch(error => toast(error.message));
  } else {
    chooseSession(id, 'review').catch(error => toast(error.message));
  }
});
$('reviewSession').onchange = event => chooseSession(event.target.value, 'review').catch(error => toast(error.message));
$('qualitySession').onchange = event => chooseSession(event.target.value, 'quality').catch(error => toast(error.message));
/* 标定档案 · 腕部标签: profiles (immutable, imported as JSON) and which profile each recording uses. */
let wristArchive=null;
function wristArchiveTime(iso){return iso?new Date(iso).toLocaleString('zh-CN',{hour12:false}):'—';}
let wristShowHidden=false;
function wristRecordingName(r){
  // Human-readable recording: its name (e.g. 录制 009) or segment summary (e.g. normal-1..10), then the id.
  const name=r.name||(r.segments?r.segments:'');
  return (name?'<strong>'+esc(name)+'</strong><br>':'')+'<code>'+esc(r.id)+'</code>'+(r.name&&r.segments?'<br><span class="muted">'+esc(r.segments)+'</span>':'');
}
function wristProfileName(p){return 'v'+p.version+' · '+(p.label||p.id);}
function renderWristArchive(){
  const v=wristArchive;if(!v)return;
  const statusNames = {validated:'已验证', operator_adjusted:'手动调整', draft:'草稿', archived:'已归档'};
  const all=[...v.profiles].sort((a,b)=>Number(b.id===v.activeProfileId)-Number(a.id===v.activeProfileId)||b.version-a.version);
  const shown=all.filter(p=>!p.hidden||wristShowHidden), hiddenCount=all.filter(p=>p.hidden).length;
  $('wristArchiveTag').textContent=all.filter(p=>!p.hidden).length+' 份在用档案'+(hiddenCount?' · '+hiddenCount+' 份已隐藏':'');
  const usedBy=p=>(p.usedBy||[]).map(u=>esc(u.name||u.segments||u.id)+(u.kind==='explicit'?'（指定）':'（按时间）')).join('<br>')||'<span class="muted">—</span>';
  const rows=shown.map(p=>{
    const active=p.id===v.activeProfileId;
    const state=active?'新录制默认使用':statusNames[p.status]||p.status;
    const side=p.hand==='right'?'右手':p.hand==='left'?'左手':'<span title="'+esc(p.handProblem||'')+'">手别不明</span>';
    const tags=p.markers.map(m=>'<a href="'+capturePath('/api/handpose/marker.png?idx='+m.idx)+'" target="_blank" rel="noopener" title="打开可打印标签">ID '+m.idx+' · '+Number(m.sizeMm.toFixed(2))+' mm</a>').join(' ');
    const actions='<button type="button" class="small quiet" data-wrist-edit="'+esc(p.id)+'">实时调整</button>'+
      (p.canActivate&&!active?'<button type="button" class="small" data-wrist-activate="'+esc(p.id)+'">设为新录制默认</button>':'');
    return '<tr data-active="'+active+'"'+(p.hidden?' class="wrist-hidden"':'')+'><td><strong>'+esc(wristProfileName(p))+'</strong><br><small class="muted">'+side+' · '+tags+'</small></td>'+
      '<td>'+esc(wristArchiveTime(p.effectiveFrom))+'</td><td><span class="tag">'+esc(state)+'</span>'+(p.hidden?' <span class="muted">已隐藏</span>':'')+'</td>'+
      '<td>'+usedBy(p)+'</td><td><div class="row-actions">'+actions+'</div></td></tr>';
  }).join('');
  $('wristArchiveProfiles').innerHTML=all.length?'<table class="wrist-archive-table"><thead><tr><th>标定档案</th><th>生效时间</th><th>状态</th><th>哪些录制在用</th><th>操作</th></tr></thead><tbody>'+rows+'</tbody></table>'+
    (hiddenCount?'<button type="button" class="small quiet" data-wrist-toggle-hidden>'+(wristShowHidden?'收起已隐藏的旧档案':'显示已隐藏的 '+hiddenCount+' 份旧档案')+'</button>':'')
    :'<p class="muted">导入档案，或从默认位置表开始。<button type="button" class="small quiet" data-wrist-edit="">实时调整</button></p>';
  const label=id=>{const p=v.profiles.find(x=>x.id===id);return p?wristProfileName(p):id;};
  $('wristArchiveRecordings').innerHTML=v.recordings.map(r=>{
    const how=r.binding?.kind==='explicit'?'单独指定':r.binding?'按录制时间':'';
    const current=r.profileId?'<strong>'+esc(label(r.profileId))+'</strong><br><span class="muted">'+how+(r.binding?.reason?' · '+esc(r.binding.reason):'')+'</span>':'<span class="warn">'+esc(r.problem||'没有适用的档案')+'</span>';
    const segs=r.alignedSegments?r.alignedSegments+' 段'+(r.segmentsNotOnProfile?'<br><span class="warn">'+r.segmentsNotOnProfile+' 段需按当前档案重新对齐</span>':''):'—';
    const choices=v.profiles.filter(p=>(!p.hidden||p.id===r.profileId)&&(!p.recordingIds?.length||p.recordingIds.includes(r.id)));
    const options=['<option value="">按录制时间（默认）</option>',...choices.map(p=>'<option value="'+esc(p.id)+'"'+(r.binding?.kind==='explicit'&&r.profileId===p.id?' selected':'')+'>'+esc(wristProfileName(p))+'</option>')].join('');
    return '<tr><td>'+wristRecordingName(r)+'</td><td>'+esc(wristArchiveTime(r.recordedAt))+'</td><td>'+current+'</td><td>'+segs+
      '</td><td><div class="row-actions"><select data-wrist-recording="'+esc(r.id)+'" aria-label="'+esc(r.name||r.id)+' 使用的档案">'+options+'</select><button type="button" class="small" data-wrist-apply="'+esc(r.id)+'">应用</button></div></td></tr>';
  }).join('')||'<tr><td colspan="5" class="muted">没有录制。</td></tr>';
}
async function loadWristArchive(){
  try{wristArchive=await api('/api/calibration/wrist-profiles');renderWristArchive();$('wristArchiveStatus').textContent='';}
  catch(e){$('wristArchiveStatus').textContent='档案读取失败：'+e.message;}
}
$('wristArchiveRefresh').onclick=loadWristArchive;
$('wristArchiveProfiles').addEventListener('click', async event => {
  if (event.target.closest('[data-wrist-toggle-hidden]')) { wristShowHidden = !wristShowHidden; renderWristArchive(); return; }
  const edit = event.target.closest('[data-wrist-edit]');
  if (edit) {
    await showCaptureTab('calib');
    document.querySelector('[data-calib-view="calibWrist"]').click();
    $('liveWristPanel').open = true;
    window.recordingWrist?.openProfile(edit.dataset.wristEdit);
    $('liveWristPanel').scrollIntoView({block:'nearest'});
    return;
  }
  const button = event.target.closest('[data-wrist-activate]');
  if (!button) return;
  const profile = wristArchive?.profiles.find(p => p.id === button.dataset.wristActivate);
  if (!profile) return;
  button.disabled = true;
  const status = $('wristArchiveStatus');
  try {
    await post('/api/handpose/wrist-assist', {action:'activate', profile_id:profile.id,
      active_id:wristArchive.activeProfileId, sha256:profile.sha256});
    await loadWristArchive();
    status.textContent = '已设为在用 · ' + (profile.label || profile.id);
  } catch (error) {
    status.textContent = error.message;
    button.disabled = false;
  }
});
$('wristArchiveImport').onclick=()=>$('wristArchiveFile').click();
$('wristArchiveFile').onchange=async()=>{
  const file=$('wristArchiveFile').files[0];$('wristArchiveFile').value='';if(!file)return;
  try{
    if(file.size>256*1024)throw Error('档案文件应小于 256 KB');
    let profile;try{profile=JSON.parse(await file.text());}catch{throw Error('无法读取 JSON');}
    wristArchive=await post('/api/calibration/wrist-profiles/import',{profile});renderWristArchive();
    $('wristArchiveStatus').textContent='已导入 '+wristArchive.imported.profileId+'（sha256 '+wristArchive.imported.sha256.slice(0,12)+'）';
  }catch(e){$('wristArchiveStatus').textContent='导入失败：'+e.message;}
};
$('wristArchiveRecordings').addEventListener('click',async event=>{
  const id=event.target.dataset?.wristApply;if(!id)return;
  const select=[...$('wristArchiveRecordings').querySelectorAll('select')].find(s=>s.dataset.wristRecording===id);
  event.target.disabled=true;
  try{
    wristArchive=await post('/api/calibration/wrist-profiles/bind',{recording_id:id,profile_id:select.value||null});renderWristArchive();
    $('wristArchiveStatus').textContent=id+' 已改为 '+(select.value||'按录制时间')+'；请重新整理这条录制。';
  }catch(e){$('wristArchiveStatus').textContent='修改失败：'+e.message;event.target.disabled=false;}
});
loadWristArchive();
$('closeQuality').onclick = () => openIntake(selectedSessionId).catch(error => toast(error.message));
$('qualityOpenReview').onclick = () => showCaptureTab('review');
$('reviewOpenQuality').onclick = $('reviewStartQuality').onclick = () =>
  openQuality(selectedSessionId).catch(error => toast(error.message));
$('openDeviceCalibration').onclick = () => showCaptureTab('calib');
$('reviewOpenEvents').onclick = () => {
  $('reviewAnnotations').open = !$('reviewAnnotations').open;
  if ($('reviewAnnotations').open) {
    const suggestions = $('reviewAnnotations');
    suggestions.querySelector('summary').focus({preventScroll:true});
    syncReviewPlayerViewport();
    requestAnimationFrame(() => {
      if (!suggestions.open || $('review').hidden) return;
      if (!reviewFrame) {
        suggestions.scrollIntoView({block:'start'});
        return;
      }
      const visibleTop = reviewViewport.visualViewport?.offsetTop ?? 0;
      const clear = pinnedReviewPlayer.getBoundingClientRect().height + 20;
      const top = suggestions.getBoundingClientRect().top + visibleReviewFrameTop() - visibleTop - clear;
      reviewViewport.scrollBy({top});
    });
  }
};
$('reviewAnnotations').addEventListener('toggle', updateReviewAnnotations);
$('reviewAutomaticEvents').addEventListener('toggle', () => {
  if ($('reviewAutomaticEvents').open) updateReviewAnnotations();
});
$('reviewManualEvents').addEventListener('toggle', () => {
  if ($('reviewManualEvents').open) loadManualEvents();
});
function reviewGloveOpen() {
  return $('reviewToolExtras').open && $('reviewGloveDetails').open;
}
function updateReviewGlove() {
  queueRecordedPressure(reviewGloveOpen() ? reviewTimeS : null);
}
$('reviewGloveDetails').addEventListener('toggle', updateReviewGlove);
$('reviewToolExtras').addEventListener('toggle', () => {
  if ($('reviewGloveDetails').open) updateReviewGlove();
  if ($('reviewToolExtras').open && $('reviewPolicy').open) loadPolicyLabels();
});
$('reviewPolicy').addEventListener('toggle', () => {
  if ($('reviewPolicy').open) loadPolicyLabels();
});
$('deleteSession').addEventListener('click', () => deleteSessionById($('sessionSelect').value));
$('reviewSetup').onchange = async event => {
  const id = qualitySessionId;
  if (!id || id !== selectedSessionId) return;
  const select = event.target;
  select.disabled = true;
  try {
    const result = await post('/api/review-setup', {session_id:id, source_id:select.value});
    if (qualitySessionId === id && selectedSessionId === id) reviewSetup = result;
  } catch (error) { toast(error.message); }
  if (qualitySessionId === id && selectedSessionId === id) renderReviewSetup();
};
$('refreshPolicyLabels').onclick = loadPolicyLabels;
$('reviewOpenWorkflow').onclick = () => {
  const identity = selectedReviewRange?.workflow;
  if (identity) window.parent.postMessage({
    type:'ego-capture-open-workflow', sessionId:identity.recordingId, clip:identity.clip
  }, location.origin);
};

let liveQrRecording = false;
let liveQrRecordingRevision = 0;
let liveQrClock;
function setLiveQrRecording(recording) {
  if (liveQrRecording === recording) return;
  liveQrRecording = recording;
  updateLiveQr();
}

function updateLiveQr() {
  const dialog = $('liveQrDialog');
  const live = !$('directory').hidden && !$('live').hidden;
  const available = $('liveQrPanel').open && liveQrRecording === true;
  const active = live && available && !document.hidden;
  const display = $('liveQrCode');
  const status = $('liveQrStatus');
  display.hidden = !liveQrRecording;
  $('enlargeLiveQr').disabled = !available;
  if ((!live || !available) && dialog.open) dialog.close();
  if (active && !liveQrClock) {
    liveQrClock = window.EgoQrClock?.create({display, status});
  }
  liveQrClock?.setActive(active);
  if (!liveQrRecording) {
    status.textContent = liveQrRecording === null ? '录制状态未连接，二维码已暂停' : '未录制，二维码已暂停';
  }
}
$('liveQrPanel').addEventListener('toggle', () => {
  $('liveOpenQr').setAttribute('aria-expanded', String($('liveQrPanel').open));
  updateLiveQr();
});
$('enlargeLiveQr').onclick = () => {
  $('liveQrDialogBody').append($('liveQrDisplay'));
  $('liveQrDialog').showModal();
};
$('liveQrDialog').addEventListener('close', () => $('liveQrBody').append($('liveQrDisplay')));
document.addEventListener('visibilitychange', updateLiveQr);

$('calibOpenLive').onclick = async () => {
  await showCaptureTab('directory');
  $('liveTitle').focus();
};

const calibrationViews = [...document.querySelectorAll('[data-calib-view]')];
$('wristLegacyTools').addEventListener('toggle', () => {
  if ($('wristLegacyTools').open) loadMarkerLayout();
});
function refreshCalibrationView() {
  window.recordingWrist?.refresh();
  const advanced = $('calib').querySelector('[data-calib-view="calibAdvanced"]');
  if (!$('calib').hidden && advanced.getAttribute('aria-pressed') !== 'true') refreshLiveSources();
  if (!$('calib').hidden && advanced.getAttribute('aria-pressed') === 'true') {
    loadWristArchive();
    if ($('wristLegacyTools').open) loadMarkerLayout();
  }
}
for (const button of calibrationViews) {
  button.onclick = () => {
    for (const candidate of button.closest('nav').querySelectorAll('[data-calib-view]')) {
      candidate.setAttribute('aria-pressed', String(candidate === button));
      $(candidate.dataset.calibView).hidden = candidate !== button;
    }
    refreshCalibrationView();
  };
}
$('calibSyncSession').addEventListener('change', event => {
  chooseSession(event.target.value, 'intake').catch(error => toast(error.message));
});
$('calibOpenSnapshot').onclick = () => {
  openQuality($('calibSyncSession').value).catch(error => toast(error.message));
};


function livePreviewVisible() {
  return !$('live').hidden && !$('directory').hidden && !document.hidden;
}

$('liveOpenQr').onclick = () => {
  const panel = $('liveQrPanel');
  panel.open = true;
  panel.scrollIntoView({block:'nearest', behavior:'smooth'});
  panel.querySelector('summary').focus({preventScroll:true});
};
$('liveBackToDirectory').onclick = () => showCaptureTab('library');
const captureTabs = [...document.querySelectorAll('.capture-tabs [role="tab"]')];
const exportViews = [...document.querySelectorAll('[data-export-view]')];
for (const button of exportViews) {
  button.onclick = () => showCaptureTab(button.dataset.exportView);
}
async function showCaptureTab(id) {
  if (id === 'exportPage') id = 'library';
  const exportView = exportViews.find(button => button.dataset.exportView === id);
  const section = exportView ? 'exportPage' : id;
  const selected = captureTabs.find(tab => tab.dataset.tab === section);
  if (!selected) return;
  for (const button of exportViews) {
    const active = button === exportView;
    button.setAttribute('aria-pressed', String(active));
    const panel = $(button.dataset.exportView);
    panel.hidden = !active;
    panel.classList.toggle('active', active);
  }
  for (const tab of captureTabs) {
    const active = tab === selected;
    tab.classList.toggle('active', active);
    tab.setAttribute('aria-selected', String(active));
    tab.tabIndex = active ? 0 : -1;
    const panel = $(tab.dataset.tab);
    panel.hidden = !active;
    panel.classList.toggle('active', active);
  }
  $('live').hidden = id !== 'directory';
  $('live').classList.toggle('active', id === 'directory');
  if (livePreviewVisible()) {
    refreshLiveSources();
    pollMeta();
    pollTouch();
  } else disconnectLivePreviews();
  window.recordingWrist?.refresh();
  window.recordingWorld?.refresh();
  updateLiveQr();
  if (id !== 'review') {
    stopReviewPlayback();
    for (const view of reviewExoViews) view.video.pause();
  }
  if (id === 'library') {
    loadSessions().catch(error => toast(error.message));
    loadImports().catch(error => toast(error.message));
  }
  if (id === 'review') {
    if (reviewSessionId !== selectedSessionId || !reviewSessionId || pendingReviewSegment ||
        Boolean(reviewQuality) !== Boolean(sessions.find(s => s.session_id === selectedSessionId)?.processed)) {
      await loadSessionDetail(selectedSessionId);
    } else {

      updateReviewAnnotations();
    }
  }
  if (id === 'calib') loadCalibration();
  if (id === 'intake') {
    refreshIntakeStatus();
    window.refreshIntakeExo?.();
  }
  if (id === 'calib') refreshCalibrationView();
  if (id === 'quality') await loadQualityDetail(selectedSessionId);
}
for (const tab of captureTabs) {
  tab.addEventListener('click', () => {
    showCaptureTab(tab.dataset.tab);
  });
  tab.addEventListener('keydown', event => {
    const index = captureTabs.indexOf(tab);
    const next = {ArrowRight: (index+1)%captureTabs.length,
      ArrowLeft: (index+captureTabs.length-1)%captureTabs.length,
      Home: 0, End: captureTabs.length-1}[event.key];
    if (next === undefined) return;
    event.preventDefault();
    showCaptureTab(captureTabs[next].dataset.tab);
    captureTabs[next].focus();
  });
}
window.addEventListener('message', event => {
  if (event.source !== window.parent || event.origin !== location.origin) return;
  const {type,sessionId,clip,message} = event.data || {};
  if (type === 'ego-capture-workflow-error' && selectedSessionId === sessionId) {
    if (reviewJoinTarget?.clip === clip) $('reviewSuggestionStatus').textContent += '。打开 01 失败。' + message;
    else if (selectedReviewRange?.workflow?.clip === clip) toast(message);
  }
  if (type === 'ego-capture-open-review' && typeof sessionId === 'string' && /^[a-z0-9_-]{1,96}$/i.test(sessionId)) {
    openSessionReview(sessionId).catch(error => toast(error.message));
  }
});
$('reviewSlider').addEventListener('input', event => {
  stopReviewPlayback();
  reviewPairGeneration++;
  const time = Number(event.target.value);
  setReviewTimelinePosition(time);
  reviewSeekTimer = setTimeout(() => seekReviewTime(time), 55);
});
$('reviewSlider').addEventListener('change', event => {
  const time = Number(event.target.value);
  if (reviewSeekTimer !== null || Math.abs((reviewTimeS ?? -Infinity) - time) >= .001)
    seekReviewTime(time);
});
$('refreshCalib').addEventListener('click', loadCalibration);
if ($('submitEyeCheck')) $('submitEyeCheck').addEventListener('click', submitEyeAssignment);

for (const hand of ['left', 'right']) {
  const suffix = hand === 'right' ? 'Right' : '';
  for (const action of ['start', 'reuse', 'capture', 'cancel']) {
    const button = $(action + 'QnBotCalibration' + suffix);
    button.addEventListener('click', async () => {
      const glove = state?.[hand === 'right' ? 'glove_right' : 'glove'];
      button.disabled = true;
      try {
        await post('/api/qnbot/calibration/' + action, {hand, request_id: glove?.calibration_state?.request_id});
      } catch (error) {
        toast(error.message);
      } finally {
        await pollState();
      }
    });
  }
}
$('refreshSessions').addEventListener('click', () => loadSessions().catch(error => toast(error.message)));
/* Marker layout controls: the declared IDX -> position table, and the hand->vision registration
   it feeds. The table is written to outputs/capture-station/calibration/marker_layout.json. */
if ($('addMarkerRow')) $('addMarkerRow').addEventListener('click', addMarkerLayoutRow);
if ($('saveMarkerLayout')) $('saveMarkerLayout').addEventListener('click', saveMarkerLayout);
if ($('importMarkerLayout')) {
  const input = $('markerLayoutImportFile');
  $('importMarkerLayout').addEventListener('click', () => input.click());
  input.addEventListener('change', async () => {
    const file = input.files[0];
    input.value = '';
    if (file) await importMarkerLayout(file);
  });
}
if ($('runMarkerCalibration')) $('runMarkerCalibration').addEventListener('click', () => runMarkerCalibration(false));
$('useSessionFrame').addEventListener('click', () => runMarkerCalibration(true));
$('markerCalibrationSession').addEventListener('change', (e) => {
  $('useSessionFrame').disabled = !e.target.value;
});
$('markerLayoutRows').addEventListener('click', (e) => {
  const row = e.target.closest('[data-marker-row]');
  if (!row) return;
  const more = e.target.closest('[data-marker-more]');
  if (more) {
    const details = $(more.getAttribute('aria-controls'));
    details.hidden = !details.hidden;
    more.setAttribute('aria-expanded', String(!details.hidden));
  }
  if (e.target.closest('[data-marker-remove]')) {
    row.remove();
    if (!$('markerLayoutRows').childElementCount) {
      $('markerLayoutRows').innerHTML = '<p class="marker-empty">暂无标签。可添加标签或导入位置表。</p>';
    }
    markMarkerLayoutDraft();
  }
});
$('markerLayoutRows').addEventListener('input', (e) => {
  const field = e.target.closest('[data-marker-field]');
  if (!field) return;
  const row = field.closest('[data-marker-row]');
  markMarkerLayoutDraft();
  if (field.dataset.markerField === 'idx') {
    const link = row.querySelector('[data-marker-print]');
    link.hidden = !/^[0-9]{1,3}$/.test(field.value);
    if (!link.hidden) link.href = capturePath('/api/handpose/marker.png?idx=' + field.value);
  }
  if (field.dataset.markerField === 'orientation') {
    const previous = markerRows[+row.dataset.markerRow];
    const quaternion = markerPresetQuaternion(field.value) || previous.quaternion_xyzw;
    row.querySelector('[data-marker-orientation-text]').textContent = quaternion?.length
      ? '四元数 ' + quaternion.map(value => +value.toFixed(6)).join(', ') : '';
  }
});
/* The 3 s window closes server-side, so the button confirms what was actually saved instead of
   leaving the operator to guess. Both zero references come out of that one window: the byte baseline
   the contact candidate uses, and the 23x20 resting grid the 3D taxel layer subtracts. */
async function captureTouchBaseline(hand = 'left') {
  try {
    await post('/api/touch/baseline', {hand});
    toast('开始记录基线：请保持手套静置 3 秒');
    setTimeout(async () => {
      await pollState();
      const glove = state?.[hand === 'right' ? 'glove_right' : 'glove'] || {};
      if (hand === 'right') {
        toast(glove.baseline_message || '等待右手数据');
        return;
      }
      if (!glove.baseline_ready) {
        toast('基线未保存：' + ((state && state.notice) || '数据不足'));
        return;
      }
      const summary = glove.pressure_baseline_summary || {};
      toast(handPressureBaseline()
        ? ('基线已保存：字节基线 + 23×20 静置基线（最大 ' + summary.max + '、≥3 的格 '
           + summary.cells_at_least_3 + '，原始计数）')
        : '字节基线已保存，但压感静置基线未保存');
    }, 3600);
  } catch (e) { toast(e.message); }
}
$('calibTouchBaselineRight').addEventListener('click', () => captureTouchBaseline('right'));
$('calibTouchBaseline').addEventListener('click', () => captureTouchBaseline());
// 触觉映射标定档 for the next recording (live hand card): '' = the latest version when capture starts. Kept across
// reloads; locked while recording. The choice is written into the recording's binding at start (01 only reads it).
const TOUCH_PICK_KEY = 'ego.capture.liveTouchProfile';
async function loadLiveTouchProfiles() {
  const select = $('liveTouchProfile');
  if (!select) return;
  try {
    const card = await api('/api/calibration/touch-layouts');
    const p = card.profile;
    const hand = { left: '左手', right: '右手' };
    const options = [['', p ? `最新（v${p.version}）` : '最新（尚无标定档）'],
      ...((p && p.versions) || []).map(v => [v.id, `${p.label} v${v.version} · ${hand[p.hand] || p.hand || '左手'}`])];
    select.replaceChildren(...options.map(([value, text]) => { const o = document.createElement('option'); o.value = value; o.textContent = text; return o; }));
    const kept = localStorage.getItem(TOUCH_PICK_KEY) || '';
    select.value = options.some(([value]) => value === kept) ? kept : '';
  } catch { /* the card stays on 「最新」 */ }
}
$('liveTouchProfile')?.addEventListener('change', (e) => { try { localStorage.setItem(TOUCH_PICK_KEY, e.target.value); } catch {} });
loadLiveTouchProfiles();
// 头戴双目标定档 version for the next recording ('' = the headset's latest when capture starts). Locked while
// recording; sent as head_stereo_version and bound to the recording at start (01 only reads that binding).
const HEAD_STEREO_PICK_KEY = 'ego.capture.liveHeadStereoProfile';
async function loadLiveHeadStereoProfiles() {
  const select = $('liveHeadStereoProfile');
  if (!select) return;
  try {
    const card = await api('/api/calibration/head-stereo');
    const latest = card.latest;
    const options = [['', latest ? `最新（v${latest.version}）` : (card.serial ? '最新（尚无标定档，用出厂值）' : '最新')],
      ...(card.versions || []).filter(v => !v.error).map(v => [String(v.version), `v${v.version} · 基线 ${Number(v.baselineMm).toFixed(1)} mm`])];
    select.replaceChildren(...options.map(([value, text]) => { const o = document.createElement('option'); o.value = value; o.textContent = text; return o; }));
    let kept = '';
    try { kept = localStorage.getItem(HEAD_STEREO_PICK_KEY) || ''; } catch {}
    select.value = options.some(([value]) => value === kept) ? kept : '';
  } catch { /* stays on 「最新」 */ }
}
$('liveHeadStereoProfile')?.addEventListener('change', (e) => { try { localStorage.setItem(HEAD_STEREO_PICK_KEY, e.target.value); } catch {} });
window.addEventListener('head-stereo-updated', loadLiveHeadStereoProfiles);
loadLiveHeadStereoProfiles();
async function startRecording() {
  if (recordStartPending || state?.recording) return;
  const blocker = recordingBlocker();
  if (blocker) return toast(blocker);
  recordStartPending = true;
  setRecordingButtons(false);
  try {
    const recording_world = await window.recordingWorld?.startSettings();
    const name = $('recordingName').value.trim();
    activeCaptureName = name || nextCaptureName;
    await post('/api/record/quick', {name, recording_world, touch_map_id: $('liveTouchProfile')?.value || null,
      head_stereo_version: Number($('liveHeadStereoProfile')?.value) || null});
    toast('录制已开始');
    await pollState();
  } catch (e) { toast(e.message); }
  finally {
    recordStartPending = false;
    setRecordingButtons(Boolean(state?.recording));
  }
}
$('recordToggle').addEventListener('click', () => state?.recording ? stopRecording() : startRecording());
async function stopRecording() {
  const sessionId = state?.recording?.session_id;
  if (!sessionId || recordStopPending || recordControlPending) return;
  recordStopPending = true;
  setRecordingButtons(true);
  try {
    const r = await post('/api/record/stop', {session_id:sessionId});
    // A status request sent before stopping can still return the previous recording.
    liveQrRecordingRevision++;
    setLiveQrRecording(false);
    if (state?.recording?.session_id === sessionId) state.recording = null;
    if (r.session_id) {
      requestedReviewSession = r.session_id;
      notifyEgoCaptureUpdated();
      $('recordingName').value = '';
      activeCaptureName = '';
      const incomplete = Object.keys(r.exo || {}).filter(role => r.exo[role].status !== 'saved');
      toast(incomplete.length ? '会话已保存，EXO 视频不完整：' + incomplete.join('、') : '会话已保存，请在 02 添加 EXO 原片并复核');
    }
    await loadSessions({afterChange:true});
    if (r.session_id) await openIntake(r.session_id);
  }
  catch (e) { toast(e.message); }
  finally {
    await pollState();
    recordStopPending = false;
    setRecordingButtons(Boolean(state?.recording));
  }
}
$('process').addEventListener('click', async () => {
  const id = qualitySessionId;
  if (!id || id !== selectedSessionId) return;
  renderQualityJob(state?.job, true);
  try {
    const job = await post('/api/process', { session_id:id });
    if (selectedSessionId === id) renderQualityJob(job);
    void loadSessions({afterChange:true}).catch(() => {});
    await pollState();
  } catch (error) {
    if (selectedSessionId === id) {
      renderQualityJob(state?.job);
      $('qcJobMessage').textContent = error.message;
    }
  }
});
$('cancelQc').addEventListener('click', async () => {
  const id = qualitySessionId;
  if (!id || id !== selectedSessionId || $('cancelQc').disabled) return;
  $('cancelQc').disabled = true;
  try {
    const job = await post('/api/process/cancel', {session_id:id});
    if (selectedSessionId === id) renderQualityJob(job);
    await pollState();
  } catch (error) {
    if (selectedSessionId === id) {
      renderQualityJob(state?.job);
      $('qcJobMessage').textContent = error.message;
    }
  }
});
$('exportBtn').addEventListener('click', async () => {
  const id = $('sessionSelect').value;
  if (!id) return toast('请选择会话');
  const button = $('exportBtn');
  const receipt = $('exportReceipt');
  if (button.disabled) return;
  button.disabled = true;
  receipt.hidden = false;
  $('exportMessage').textContent = '正在打包所选录制…';
  setCopyableText('exportLocation', '');
  try {
    const exportInfo = await api('/api/export?' + new URLSearchParams({id}));
    if ($('sessionSelect').value !== id) return;
    $('exportMessage').textContent = 'ZIP 已保存到本机 · ' + fmtBytes(exportInfo.bytes);
    setCopyableText('exportLocation', exportInfo.export_path);
  } catch (error) {
    if ($('sessionSelect').value === id) $('exportMessage').textContent = error.message;
  } finally {
    button.disabled = false;
  }
});
/* Camera images stream independently. Polling only handles device and recording state. */
let lastQuickTouchDraw = 0;
let metaBusy = false, touchBusy = false, stateBusy = false;
let metaStaleSince = 0, touchStaleSince = 0, stateStaleSince = 0;

function markStale(sinceVar, el) {
  const stale = sinceVar && Date.now() - sinceVar > 3000;
  const tag = $(el);
  if (tag) tag.classList.toggle('hidden', !stale);
  return stale;
}

function updatePreviewText(el, value) {
  if (el.textContent !== value) el.textContent = value;
}

function disconnectLivePreviews() {
  for (const id of ['cam0', 'cam1', 'exoPreview1', 'exoPreview2', 'exoPreview3']) {
    const img = $(id);
    if (img.hasAttribute('src')) img.removeAttribute('src');
    delete img.dataset.stream;
    delete img.dataset.frame;
  }
}

function updatePreviewStream(img, role, overlay, available) {
  img.hidden = !available;
  const stream = role + (overlay ? '-pose' : '');
  if (!available) {
    if (img.hasAttribute('src')) img.removeAttribute('src');
    delete img.dataset.stream;
  } else if (img.dataset.stream !== stream && performance.now() >= Number(img.dataset.retryAt || 0)) {
    img.dataset.stream = stream;
    img.src = capturePath('/preview/live/' + role + '.mjpg?open=' + Date.now() + (overlay ? '&overlay=pose' : ''));
  }
}

function updateCameraPreview(cam, available, meta) {
  const img = $('cam' + cam), empty = $('empty' + cam);
  updatePreviewStream(img, cam, false, available);
  empty.hidden = available;
  const resolution = $('resolution' + cam);
  if (!available) {
    const message = state?.camera?.message;
    updatePreviewText(empty, !state?.camera?.connected && message ? message : '等待相机画面');
    updatePreviewText(resolution, '');
    return;
  }
  const size = meta.preview_size?.[cam] || meta.cam_shape[cam];
  const hz = (meta.preview_hz || [])[cam] || 0;
  updatePreviewText(resolution,
    (size ? size.join('×') + ' · ' : '') + (hz ? hz.toFixed(0) + ' fps' : '实时'));
}

for (const id of ['cam0', 'cam1', 'exoPreview1', 'exoPreview2', 'exoPreview3']) {
  const image = $(id);
  image.addEventListener('error', () => {
    if (!image.dataset.stream) return;
    delete image.dataset.stream;
    image.dataset.retryAt = String(performance.now() + 400);
  });
}

document.addEventListener('visibilitychange', () => {
  if (livePreviewVisible()) {
    pollMeta();
    pollTouch();
  } else disconnectLivePreviews();
});

async function pollMeta() {
  if (metaBusy || (!livePreviewVisible() && !state?.recording)) return;
  metaBusy = true;
  const recordingRevision = liveQrRecordingRevision;
  let recording = null;
  try {
    const m = await api('/api/live/meta');
    if (recordingRevision !== liveQrRecordingRevision) return;
    recording = Boolean(m.recording);
    const changed = metaStaleSince || state?.mode !== m.mode || state?.recording?.session_id !== m.recording?.session_id ||
      state?.recording?.paused !== m.recording?.paused || (m.next_name && m.next_name !== nextCaptureName);
    metaStaleSince = 0;
    const replaying = m.mode === 'replay';
    updatePreviewText($('modeTag'), replaying ? '回放模式（无触觉）' : '实时模式');
    updatePreviewText($('notice'), m.notice || '');
    if (state) { state.mode = m.mode; state.recording = m.recording; }
    if (m.next_name) nextCaptureName = m.next_name;
    const rec = m.recording;
    updatePreviewText($('recordTimer'), rec ? formatRecordTimer(rec) : '未录制');
    updatePreviewText($('recordingInfo'), rec ? rec.name || activeCaptureName || '会话 ' + rec.session_id : '');
    if (changed) setRecordingButtons(recording);
    if (!livePreviewVisible()) return;
    window.recordingWorld?.updateEyeLabels(m.physical_eyes);
    window.recordingWorld?.updateExoSources(replaying ? {} : m.exo || {}, replaying ? [] : m.preview_hz);
    for (const cam of [0, 1]) updateCameraPreview(cam, m.previews_present[cam] && !replaying, m);
    for (let i = 1; i <= 3; i++) {
      const info = m.exo?.['exo' + i];
      const img = $('exoPreview' + i), empty = $('exoEmpty' + i), status = $('exoStatus' + i);
      const visible = Boolean(info?.ready && info.preview_id && !replaying && !$('recordingExoFeed' + i).hidden);
      updatePreviewStream(img, 'exo' + i, false, visible);
      empty.hidden = visible;
      updatePreviewText(empty, info?.error ? '无法读取所选来源' : info ? '等待相机画面' : '选择相机后预览');
      updatePreviewText(status, visible ? info.shape.join(' × ') : info?.error ? '连接异常' : info ? '连接中' : '未使用');
      const title = info?.error || '';
      if (status.title !== title) status.title = title;
    }
  } catch (e) {
    if (!metaStaleSince) metaStaleSince = Date.now();
  } finally {
    if (recording !== null && recordingRevision === liveQrRecordingRevision) setLiveQrRecording(recording);
    markStale(metaStaleSince, 'previewStale');
    metaBusy = false;
  }
}

async function pollTouch() {
  const now = performance.now();
  if (touchBusy || !livePreviewVisible()) return;
  touchBusy = true;
  try {
    const t = await api('/api/live/touch?compact=1');
    touchStaleSince = 0;
    if (!livePreviewVisible()) return;
    window.recordingWorld?.updateGloveJoints(t.joints || {});
    renderEmfHemisphere('left', t.glove && !t.glove_stale && !t.glove.stale ? t.glove.emf_hemisphere : null);
    renderEmfHemisphere('right', t.glove_right && !t.glove_right.stale ? t.glove_right.emf_hemisphere : null);
    if (now - lastQuickTouchDraw >= 80) {
      lastQuickTouchDraw = now;
      deviceGloves.update('left', t.glove, t.joints?.left);
      deviceGloves.update('right', t.glove_right, t.joints?.right);
    }
  } catch (e) { if (!touchStaleSince) touchStaleSince = Date.now(); }
  finally {
    if (touchStaleSince && Date.now() - touchStaleSince > 3000) {
      deviceGloves.update('left', null, null);
      deviceGloves.update('right', null, null);
    }
    touchBusy = false;
  }
}

// 2026-12-01 (load time): the capture page lives in a hidden iframe while the workbench shows another node; poll the
// station state every 2 s only while visible or recording, else every 10 s (keeps the single page server free).
let lastStatePoll = 0;
function captureHidden() {
  try { return document.hidden || Boolean(window.frameElement && window.frameElement.offsetParent === null); }
  catch { return document.hidden; }
}
async function pollState() {
  if (stateBusy) return;
  if (captureHidden() && !state?.recording && state?.job?.status !== 'running' && performance.now() - lastStatePoll < 10000) return;
  lastStatePoll = performance.now();
  stateBusy = true;
  try {
    const recordingRevision = liveQrRecordingRevision;
    const next = await api('/api/state');
    if (recordingRevision !== liveQrRecordingRevision) return;
    const reconnected = Boolean(stateStaleSince || (TOKEN && TOKEN !== next.token));
    state = next;
    setLiveQrRecording(Boolean(state.recording));
    for (const advanced of document.querySelectorAll('[data-full-workflow]')) {
      advanced.hidden = Boolean(state.standalone);
    }
    const touchLayout = $('touchLayoutEditor');
    if (!state.standalone && touchLayout && window.EgoTouchLayout && !touchLayout.dataset.mounted) {
      touchLayout.dataset.mounted = 'true';
      window.EgoTouchLayout.mount(touchLayout, {apiBase:'.'});
    }
    TOKEN = state.token;
    stateStaleSince = 0;
    renderState();
    if (reconnected) void loadSessions({refreshDetail:true}).catch(() => {});
  } catch (e) {
    if (!stateStaleSince) stateStaleSince = Date.now();
    $('jobPanel').classList.add('hidden');
    setRecordingButtons(Boolean(state?.recording));
    if (!$('quality').hidden) renderQualityJob(state?.job);
  }
  finally { stateBusy = false; }
}

Promise.all([loadSessions(), pollState()]).then(async () => {
  if ($('tabCalib').getAttribute('aria-selected') === 'true') {
    await showCaptureTab(state?.recording ? 'directory' : 'calib');
  }
  if (captureQuery.get('contactReview') === '1' && selectedSessionId) {
    await window.openContactCalibration?.(selectedSessionId, {firstPart:true});
  }
}).catch(error => toast(error.message));
loadImports().catch(error => toast(error.message));
setInterval(pollMeta, 200);
setInterval(pollTouch, 50);
setInterval(pollState, 2000);

/* ---- 04 glove channel-localization probe (UA-P2-04) ----
   Operator-driven evidence tool: candidate channels only, never auto-confirm. */
const PROBE_POSITIONS = ['thumb_tip','index_tip','middle_tip','ring_tip','pinky_tip',
  'thumb_pad','index_pad','middle_pad','ring_pad','pinky_pad','palm_center','palm_heel',
  'hand_neutral','hand_rotate','table_slide'];
const PROBE_POSITION_ZH = {thumb_tip:'拇指尖',index_tip:'食指尖',middle_tip:'中指尖',ring_tip:'无名指尖',
  pinky_tip:'小指尖',thumb_pad:'拇指肚',index_pad:'食指肚',middle_pad:'中指肚',ring_pad:'无名指肚',
  pinky_pad:'小指肚',palm_center:'掌心',palm_heel:'掌根',hand_neutral:'手部中立',
  hand_rotate:'手旋转',table_slide:'桌面滑动',hand_relaxed:'正常放松手掌',
  hand_fist:'手掌握拳',fingers_together:'五指并拢'};
const PROBE_COLORS = ['#168764','#3a9e8f','#bc694a','#7d6bb0','#b09a3a','#5b8fbf',
  '#9e3a63','#4f9e3a','#8a8a8a','#2f4858','#c2703a','#3a6e9e'];
let probeResult = null, probeTrial = null;

function probeInitPos() {
  $('probePos').replaceChildren(...PROBE_POSITIONS.map(p => {
    const o = document.createElement('option');
    o.value = p; o.textContent = p + ' · ' + PROBE_POSITION_ZH[p];
    return o;
  }));
}

function drawProbeChart(t) {
  const c = $('probeTrialCanvas'), ctx = c.getContext('2d'), w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  const curve = (t && t.curve) || [];
  if (!curve.length) { ctx.fillStyle = '#93a3b0'; ctx.fillText('尚无曲线数据', 10, 20); return; }
  const n = curve.length, ch = curve[0].length;
  let lo = 0, hi = 1;
  for (const row of curve) for (const v of row) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  const span = Math.max(1, hi - lo);
  // With 54 channels a full overlay is unreadable: draw only the 12 channels
  // with the largest |peak_abs_delta| (fall back to all when unspecified).
  let shown = [...Array(ch).keys()];
  if (t && t.peak_abs_delta && t.peak_abs_delta.length === ch) {
    shown = t.peak_abs_delta.map((v, i) => [i, Math.abs(v)]).sort((a, b) => b[1] - a[1])
      .slice(0, 12).map(o => o[0]);
  }
  for (const i of shown) {
    ctx.strokeStyle = PROBE_COLORS[i % PROBE_COLORS.length]; ctx.beginPath();
    for (let j = 0; j < n; j++) {
      const x = 4 + (w - 8) * j / (n - 1), y = h - 6 - (h - 16) * (curve[j][i] - lo) / span;
      j ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.stroke();
  }
  ctx.fillStyle = '#93a3b0';
  ctx.fillText('范围 ' + lo.toFixed(0) + '–' + hi.toFixed(0) + '（相对基线字节值；未标定）', 6, 12);
}

function drawProbeBars(peaks, dirs) {
  const c = $('probeTrialBars'), ctx = c.getContext('2d'), w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  if (!peaks || !peaks.length) { ctx.fillStyle = '#93a3b0'; ctx.fillText('尚无峰值数据', 10, 20); return; }
  const order = peaks.map((v, i) => [i, Math.abs(v)]).sort((a, b) => b[1] - a[1]).slice(0, 12);
  const mx = Math.max(1, ...order.map(o => o[1]));
  ctx.font = '10px Segoe UI';
  order.forEach(([i, v], k) => {
    const y = 8 + k * 9.2, bw = (w - 130) * v / mx;
    ctx.fillStyle = PROBE_COLORS[i % PROBE_COLORS.length];
    ctx.fillRect(96, y, Math.max(1, bw), 6);
    ctx.fillStyle = dirs && dirs[i] === 'down' ? '#ef9a9a' : '#e7edf2';
    ctx.fillText('CH' + i + (dirs && dirs[i] === 'down' ? ' ↓' : ' ↑'), 40, y + 6);
    ctx.fillStyle = '#93a3b0'; ctx.fillText(v.toFixed(0), 100 + bw + 4, y + 6);
  });
}

function probeChip(text, cls) {
  const s = document.createElement('span');
  s.className = 'probe-chip ' + (cls || ''); s.textContent = text; return s;
}

function renderProbe() {
  const r = probeResult;
  if (!r) return;
  $('probeVersionTag').textContent = '映射版本 ' + (r.version || 0) + ' · ' +
    (r.source === 'operator_confirmed_via_channel_localization_probe' ? '操作员已确认' : '未确认');
  const b = r.baseline;
  $('probeBaselineTag').textContent = b ? ('基线 ' + b.captured_at) : '基线未采集';
  const st = $('probeStatuses'); st.replaceChildren();
  const STATUS_ZH = {baseline_zeroing:'基线清零', position_mapping:'位置映射',
    contact_detection:'接触检测', force_calibration:'力学标定'};
  Object.entries(r.statuses || {}).forEach(([k, v]) =>
    st.append(probeChip((STATUS_ZH[k] || k) + '：' + String(v).replace(/_/g, ' '))));
  const t = probeTrial;
  if (t && t.trial_id) {
    const pa = t.peak_abs_delta || [];
    $('probeTrialInfo').textContent = '最近一次：' + (PROBE_POSITION_ZH[t.position] || t.position) +
      ' · ' + t.trial_type + ' · ' + t.samples + ' 样本 · ' + t.captured_at +
      ' · 峰值|Δ| CH' + pa.indexOf(Math.max(...pa, 0));
    drawProbeChart(t); drawProbeBars(t.peak_abs_delta, t.direction);
  }
  const box = $('probeCandidates'); box.replaceChildren();
  const cands = Object.entries(r.candidates || {});
  if (!cands.length) {
    const p = document.createElement('p'); p.className = 'muted';
    p.textContent = '尚无候选：每个位置需要 ≥2 次按压试验，另需 ≥2 次 rest 对照。'; box.append(p);
  }
  cands.forEach(([pos, c]) => {
    const row = document.createElement('div'); row.className = 'probe-row';
    let txt = '<b>' + (PROBE_POSITION_ZH[pos] || pos) + '</b> <span class="dim">(' + c.press_trials + ' 次按压)</span> · ';
    if (c.control_status !== 'ok') txt += '<strong>缺 rest 对照，不给压力候选</strong> · ';
    txt += 'z候选 [' + (c.responder_channels_z || []).join(',') + '] · 可复现 [' +
      (c.repeatable_channels || []).join(',') + '] · 压力样 [' +
      (c.pressure_like_channels || []).join(',') + ']';
    row.innerHTML = txt;
    box.append(row);
  });
  renderProbeDiscovery(r);
  renderProbeLabels(r);
  renderProbeMatrix(r);
  const audit = r.baseline && r.baseline.decode_audit;
  if (audit && audit.frames) {
    $('probeDecodeAudit').innerHTML = '每帧 ' + audit.frame_bytes + ' 字节 × ' + audit.frames + ' 帧<br>' +
      JSON.stringify(audit.channels || audit, null, 1).slice(0, 900);
  }
}

async function probeRefresh() {
  try { probeResult = await api('/api/probe/report'); renderProbe(); }
  catch (e) { /* devices not ready yet; next tick retries */ }
}

function renderProbeDiscovery(r) {
  const disc = r.discovery || {};
  const dbox = $('probeDiscovery'); dbox.replaceChildren();
  if (!(disc.bytes || []).length) return;
  const head = document.createElement('div'); head.className = 'probe-disc';
  head.innerHTML = '全帧扫描（响应最强的 ' + disc.bytes.length + ' 个字节）：' +
    (disc.strongest_outside_selected_offsets
      ? '<strong>最强响应字节在选定偏移之外 → 解码假设可能不完整，需重新审计</strong>' : '最强响应仍在选定偏移内');
  dbox.append(head);
  disc.bytes.forEach(x => {
    const row = document.createElement('div'); row.className = 'probe-row';
    row.innerHTML = '字节 ' + x.byte + (x.in_selected_offsets ? '（选定偏移）' : '<strong>（偏移外）</strong>') +
      ' · z中位 ' + x.median_p90_z + ' · 位置 ' + x.positions.map(p => PROBE_POSITION_ZH[p] || p).join('/');
    dbox.append(row);
  });
}

function renderProbeLabels(r) {
  const lab = $('probeLabels'); const labels = r.labels || [];
  if (lab.childElementCount !== labels.length) {
    lab.replaceChildren(...labels.map((v, i) => {
      const l = document.createElement('label');
      l.textContent = 'CH' + i + '（' + (r.offsets ? r.offsets[i] : '?') + '）';
      const inp = document.createElement('input'); inp.value = v; inp.maxLength = 20;
      l.append(inp); return l;
    }));
  } else {
    [...lab.querySelectorAll('input')].forEach((inp, i) => { if (inp.value !== labels[i]) inp.value = labels[i]; });
  }
}

function renderProbeMatrix(r) {
  const m = $('probeMatrix');
  if (!(r.matrix || []).length) return;
  const rows = r.matrix.map(row => {
    const d = document.createElement('div'); d.className = 'probe-row';
    const peaks = row.median_peak || row.peak_delta || [];
    const ch = row.channels || peaks.length;
    d.innerHTML = '<b>' + (PROBE_POSITION_ZH[row.position] || row.position) + '</b> · ' +
      row.trial_type + ' · ' + ch + 'CH · ' + (row.trials || 1) + ' 次 · 阈值响应 ' +
      (peaks.map((v, i) => Math.abs(v) >= r.on_delta ? 'CH' + i : '').filter(Boolean).join(',') || '无') +
      (row.captured_at ? ' <span class="dim">' + row.captured_at + '</span>' : '');
    return d;
  });
  if (r.legacy_rows) {
    const note = document.createElement('div'); note.className = 'muted';
    note.textContent = '另有 ' + r.legacy_rows + ' 行旧通道数记录（不同解码时代），仅展示、不参与候选计算。';
    rows.unshift(note);
  }
  m.replaceChildren(...rows);
}

/* ---- probe actions ---- */
probeInitPos();
probeRefresh();
setInterval(() => { if (!$('calib').hidden && $('probe').open) probeRefresh().catch(error => toast(error.message)); }, 3000);
$('probeRefresh').addEventListener('click', probeRefresh);
$('probeBaseline').addEventListener('click', async () => {
  try {
    probeTrial = (await post('/api/probe/baseline', { seconds: 3 })).baseline;
    toast('定位基线已保存：相对字节基线，不是压力标定');
    probeRefresh();
  } catch (e) { toast(e.message); }
});
$('probePress').addEventListener('click', async () => {
  try {
    probeTrial = (await post('/api/probe/trial', { position: $('probePos').value, trial_type: 'press', seconds: 4 })).trial;
    toast('按压试验已记录 · ' + $('probePos').value);
    probeRefresh();
  } catch (e) { toast(e.message); }
});
$('probeBend').addEventListener('click', async () => {
  try {
    probeTrial = (await post('/api/probe/trial', { position: $('probePos').value, trial_type: 'bend_control', seconds: 4 })).trial;
    toast('弯曲对照已记录'); probeRefresh();
  } catch (e) { toast(e.message); }
});
$('probeRest').addEventListener('click', async () => {
  try {
    probeTrial = (await post('/api/probe/trial', { position: $('probePos').value, trial_type: 'rest', seconds: 4 })).trial;
    toast('Rest 对照已记录：手保持不动，不按压'); probeRefresh();
  } catch (e) { toast(e.message); }
});
async function captureHandState(position, trialType, label) {
  try {
    probeTrial = (await post('/api/probe/trial', { position, trial_type: trialType, seconds: 4 })).trial;
    toast(label + '已记录'); probeRefresh();
  } catch (e) { toast(e.message); }
}
$('probeRelaxed').addEventListener('click', () => captureHandState('hand_relaxed', 'rest_pose', '正常放松手掌静置'));
$('probeFist').addEventListener('click', () => captureHandState('hand_fist', 'fist_pose', '手掌握拳'));
$('probeTogether').addEventListener('click', () => captureHandState('fingers_together', 'together_pose', '五指并拢'));
$('probeSaveMap').addEventListener('click', async () => {
  const labels = [...$('probeLabels').querySelectorAll('input')].map(i => i.value.trim() || 'unknown');
  try {
    const x = await post('/api/probe/mapping', { labels, note: $('probeNote').value });
    toast('映射已保存，版本 ' + x.version + '（操作员确认记录）');
    probeRefresh();
  } catch (e) { toast(e.message); }
});

/* ---- one-click guided probe sequence ----
   Server runs a fixed step script (baseline, bend controls, tip/pad presses,
   palm, rotation, slide, closing rest). Each step is a real capture; the UI
   only shows the cue and a local countdown synced via step_end_epoch. */
let seqPollTimer = null;

function probeSeqRender(st) {
  const box = $('probeSeqStatus');
  if (!st || (!st.running && !(st.results || []).length)) {
    box.innerHTML = '<span class="muted">尚未运行。一键序列共 24 步：放松基线 → 放松/握拳/五指并拢 → 逐指弯曲对照 → 逐指尖/指肚按压 → 掌心/掌根 → 手旋转/桌面滑动 → 收尾静置。每步 3 秒采集 + 1 秒准备。</span>';
    $('probeSeqTag').textContent = '未运行';
    $('probeSeqStart').disabled = false; $('probeSeqStop').disabled = true;
    return;
  }
  let html = '';
  const cur = st.current;
  if (st.running && cur) {
    const remain = Math.max(0, cur.step_end_epoch - Date.now() / 1000);
    const frac = Math.max(0, Math.min(1, 1 - remain / (cur.seconds + (cur.gap || 0))));
    html += '<div class="seq-cue"><b>第 ' + (cur.index + 1) + '/' + st.total + ' 步</b> ' + cur.instruction + '</div>' +
      '<div class="seq-timer">' + remain.toFixed(1) + ' <small>s</small></div>' +
      '<div class="seq-bar"><div style="width:' + (frac * 100).toFixed(1) + '%"></div></div>' +
      '<div class="muted">' + (cur.status === 'preparing' ? '准备中…' : '采集中…') + '</div>';
  } else if (st.running) {
    html += '<div class="muted">序列启动中…</div>';
  } else {
    const oks = (st.results || []).filter(r => r.ok).length;
    html += '<div><b>序列' + (st.stopped ? '已手动停止' : '结束') + '</b> · 成功 ' + oks +
      ' / 失败 ' + ((st.results || []).length - oks) + '</div>';
  }
  const rows = (st.results || []).map(r =>
    '<div class="probe-row">' + (r.ok ? '✓' : '<strong>✗ ' + (r.error || '失败') + '</strong>') +
    ' · 第' + (r.index + 1) + '步 · ' + r.instruction + '</div>').join('');
  $('probeSeqResults').innerHTML = rows || '<span class="muted">尚无完成步骤。</span>';
  $('probeSeqStart').disabled = !!st.running;
  $('probeSeqStop').disabled = !st.running;
  $('probeSeqTag').textContent = st.running ? '运行中 · 第 ' + ((st.index ?? -1) + 1) + '/' + st.total + ' 步'
    : (st.stopped ? '已停止' : '已结束');
  box.innerHTML = html;
}

function probeSeqLoop() {
  if (seqPollTimer) return; // already polling
  const tick = async () => {
    let st = null;
    try { st = await api('/api/probe/sequence'); } catch (e) { /* retry next tick */ }
    probeSeqRender(st);
    if (st && st.running) seqPollTimer = setTimeout(tick, 250);
    else { seqPollTimer = null; if (st && (st.results || []).length) probeRefresh(); }
  };
  seqPollTimer = setTimeout(tick, 0);
}

$('probeSeqStart').addEventListener('click', async () => {
  try {
    await post('/api/probe/sequence/start', {});
    toast('序列已开始：跟随屏幕提示做动作');
    probeSeqLoop();
  } catch (e) { toast(e.message); }
});
$('probeSeqStop').addEventListener('click', async () => {
  try { await post('/api/probe/sequence/stop', {}); toast('将在当前步采集结束后停止'); }
  catch (e) { toast(e.message); }
});
probeSeqLoop(); // resume the countdown if the page was reloaded mid-sequence

/* ---- motion-bank calibration (evidence-only axis grouping) ----
   Same runner pattern as the probe sequence: the server executes a fixed
   script (rest -> single-axis slow rotation -> rest), the UI only shows the
   cue and a local countdown, then renders the automatic grouping result.
   Everything shown is evidence only; no motion byte feeds any feature. */
let mcalPollTimer = null;

function mcalRenderResult(st) {
  const box = $('mcalResult');
  const res = st && st.result;
  if (!res) { box.innerHTML = '尚无标定结果。'; return; }
  if (res.error) { box.innerHTML = '<div>分析未完成：' + (res.detail || res.error) + '</div>'; return; }
  let html = '<div><b>候选轴分组（仅证据）</b> · 活动字节 ' + (res.active_bytes || []).length +
    ' 个 · 分组 ' + (res.groups || []).length + ' 个 · 静置帧 ' + res.rest_frames + '</div>';
  html += (res.groups || []).map(g => {
    const shown = g.bytes.slice(0, 16).join(',');
    const more = g.bytes.length > 16 ? '…共 ' + g.bytes.length + ' 个' : '';
    const bias = g.rest_bias.slice(0, 8).map(v => Math.round(v)).join('/');
    const stepP90 = Object.keys(g.per_step_p90).map(k =>
      k + ':' + Math.round(Math.max.apply(null, g.per_step_p90[k]))).join(' · ');
    return '<div class="probe-row"><b>' + (g.flag_like ? '标志簇' : '候选轴组') +
      '</b> · 字节 ' + shown + more + ' · 偏置 ' + bias +
      ' · 各步响应 ' + stepP90 +
      (g.u16_pairs.length ? ' · u16对 ' + g.u16_pairs.map(p => p.join('+')).join(',') : '') +
      '</div>';
  }).join('');
  if (!(res.groups || []).length) {
    const d = res.diagnostic || {}, dr = d.rest_drift_summary || {};
    const al = d.activity_lift || {}, top = (d.top_candidates || [])[0];
    if ((al.bytes || []).length) {
      const a = (al.top || [])[0] || {};
      const mp = Math.max.apply(null, Object.keys(a.motion_activity || {}).map(k => a.motion_activity[k]).concat([0]));
      html += '<div class="probe-row"><b>未发现可标定运动轴，但检测到运动闸门字节</b> ' +
        (al.bytes || []).join(',') + ' · 静止偏离帧占比 ≤ ' + a.rest_activity + ' → 运动最小 ' +
        a.motion_frac_min + ' · 运动 p90 最高 ' + mp + '（中位数不变）' +
        '<br><span class="muted">含义：这几个字节只在手运动时抖动，是"手在动/没动"的活动信号，不是关节角度，' +
        '不能当作轴读数；可用于剔除被运动污染的触觉帧。证据等级：仅证据，未接入任何特征。</span></div>';
    } else {
      html += '<div class="probe-row"><b>也未发现运动闸门字节</b> · 判据：要求某字节在' +
        '<b>每一个</b>静止窗口都安静（偏离帧占比 ≤ ' + (al.rest_frame_ceiling === undefined ? '?' : al.rest_frame_ceiling) +
        '）、且在<b>每一个</b>运动窗口都活跃（占比 ≥ ' + (al.motion_frame_floor === undefined ? '?' : al.motion_frame_floor) +
        '，p90 抬升 ≥ ' + (al.lift_floor === undefined ? '?' : al.lift_floor) + ' 计数）。' +
        '<br><span class="muted">用最坏窗口而不是中位窗口，因为一个窗口可能只是采到某个慢方波的相位；' +
        '未解码尾部的整体活动量在静止步与运动步上同样高，因此本帧既没有轴，也没有干净的"手在动"闸门。' +
        '证据等级：仅证据，未接入任何特征。</span></div>';
    }
    html += '<div class="probe-row"><b>未发现运动锁定字节</b> · 静止漂移 中位/最大 ' +
      (dr.median === undefined ? '?' : dr.median) + '/' + (dr.max === undefined ? '?' : dr.max) +
      ' 计数 · 最强候选 ' +
      (top ? 'b' + top.byte + '（drift_score ' + top.drift_score + '，自身静止漂移 ' + top.rest_drift + '）'
           : '无') +
      '<br><span class="muted">判据：某字节在运动步的中位数偏移必须明显超过它自己在相邻静止步之间的漂移；' +
      '未解码尾部（466–547）不是稳定偏置区，因此本帧内不存在可标定的运动轴。原始帧已保存，结论可复算。</span></div>';
  }
  box.innerHTML = html;
}

function mcalRender(st) {
  const box = $('mcalStatus');
  if (!st || (!st.running && !(st.results || []).length && !st.result)) {
    box.innerHTML = '<span class="muted">尚未运行。9 步：静止参考 → 前臂旋转 → 腕上下摆 → 腕左右摆 → 整臂平移，各步之间回到静止。每步 4 秒采集 + 1 秒准备。</span>';
    $('mcalTag').textContent = '未运行';
    $('mcalStart').disabled = false; $('mcalStop').disabled = true;
    mcalRenderResult(st);
    return;
  }
  let html = '';
  const cur = st.current;
  if (st.running && cur) {
    const remain = Math.max(0, cur.step_end_epoch - Date.now() / 1000);
    const frac = Math.max(0, Math.min(1, 1 - remain / (cur.seconds + (cur.gap || 0))));
    html += '<div class="seq-cue"><b>第 ' + (cur.index + 1) + '/' + st.total + ' 步</b> ' + cur.instruction + '</div>' +
      '<div class="seq-timer">' + remain.toFixed(1) + ' <small>s</small></div>' +
      '<div class="seq-bar"><div style="width:' + (frac * 100).toFixed(1) + '%"></div></div>' +
      '<div class="muted">' + (cur.status === 'preparing' ? '准备中…' : '采集中…') + '</div>';
  } else if (st.running) {
    html += '<div class="muted">标定启动中…</div>';
  } else {
    const oks = (st.results || []).filter(r => r.ok).length;
    html += '<div><b>标定' + (st.stopped ? '已手动停止' : '结束') + '</b> · 成功 ' + oks +
      ' / 失败 ' + ((st.results || []).length - oks) +
      (st.error ? ' · <strong>✗ ' + st.error + '</strong>' : '') + '</div>';
  }
  const rows = (st.results || []).map(r =>
    '<div class="probe-row">' + (r.ok ? '✓ ' + r.frames + '帧' : '<strong>✗ ' + (r.error || '失败') + '</strong>') +
    ' · 第' + (r.index + 1) + '步 · ' + r.instruction + '</div>').join('');
  $('mcalResults').innerHTML = rows || '<span class="muted">尚无完成步骤。</span>';
  $('mcalStart').disabled = !!st.running;
  $('mcalStop').disabled = !st.running;
  $('mcalTag').textContent = st.running ? '运行中 · 第 ' + ((st.index ?? -1) + 1) + '/' + st.total + ' 步'
    : (st.stopped ? '已停止' : '已结束');
  box.innerHTML = html;
  mcalRenderResult(st);
}

function mcalLoop() {
  if (mcalPollTimer) return; // already polling
  const tick = async () => {
    let st = null;
    try { st = await api('/api/motion/calibration'); } catch (e) { /* retry next tick */ }
    mcalRender(st);
    if (st && st.running) mcalPollTimer = setTimeout(tick, 250);
    else mcalPollTimer = null;
  };
  mcalPollTimer = setTimeout(tick, 0);
}

$('mcalStart').addEventListener('click', async () => {
  try {
    await post('/api/motion/calibration/start', {});
    toast('运动标定已开始：跟随屏幕提示做动作');
    mcalLoop();
  } catch (e) { toast(e.message); }
});
$('mcalStop').addEventListener('click', async () => {
  try { await post('/api/motion/calibration/stop', {}); toast('将在当前步采集结束后停止'); }
  catch (e) { toast(e.message); }
});
mcalLoop(); // resume the countdown if the page was reloaded mid-run
