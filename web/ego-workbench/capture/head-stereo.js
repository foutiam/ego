/* Headset stereo calibration setup, live capture and versioned profiles. */
(() => {
  'use strict';

  const panel = $('headStereoCalibration');
  if (!panel) return;

  const feedback = $('headStereoStatus');
  const computeButton = $('headStereoCompute');
  const stopButton = $('headStereoStop');
  const saveButton = $('headStereoSave');
  const square = $('headStereoSquareMm');
  const refine = $('headStereoRefineIntrinsics');
  const live = $('headStereoLive');
  const preview = $('headStereoPreview');
  const result = $('headStereoResult');
  const confirm = $('headStereoConfirm');

  let pendingToken = null;
  let deviceReady = false;
  let busy = false;
  let boardOnly = false;
  let squareEdited = false;
  let liveController = null;
  let liveTimer = null;

  const format = (value, digits, unit = '') => Number.isFinite(value) ? value.toFixed(digits) + unit : null;
  const baseline = value => format(value, 2, ' mm');
  const pixels = value => format(value, 3, ' px');

  function showStatus(message = '') {
    feedback.textContent = message;
    feedback.hidden = !message;
  }

  function measurementList(rows, kind) {
    const list = document.createElement('dl');
    list.className = 'head-stereo-metrics ' + kind;
    for (const [label, value] of rows) {
      if (value == null || value === '') continue;
      const row = document.createElement('div');
      const name = document.createElement('dt');
      const reading = document.createElement('dd');
      name.textContent = label;
      reading.textContent = value;
      row.append(name, reading);
      list.append(row);
    }
    return list;
  }

  function overview(profile) {
    return [['基线', baseline(profile.baselineMm)], ['极线误差', pixels(profile.epipolarPx)]];
  }

  function coverageText(coverage = {}) {
    const parts = [];
    const { cam0, cam1 } = coverage.imageCells || {};
    if (Number.isFinite(cam0) && Number.isFinite(cam1)) {
      parts.push(`画面 ${Math.round(100 * cam0)}% / ${Math.round(100 * cam1)}%`);
    }
    const depth = coverage.depthM;
    if (Number.isFinite(depth?.min) && Number.isFinite(depth?.max)) {
      parts.push(`板距 ${depth.min.toFixed(2)}–${depth.max.toFixed(2)} m`);
    }
    if (Number.isFinite(coverage.tiltDeg?.max)) {
      parts.push(`最大倾斜 ${coverage.tiltDeg.max.toFixed(0)}°`);
    }
    return parts.join(' · ');
  }

  function diagnostics(profile) {
    const mono = Object.entries(profile.monoReprojPx || {}).flatMap(([eye, value]) =>
      Number.isFinite(value) ? [`${eye.toUpperCase()} ${pixels(value)}`] : []);
    const holdout = Object.entries(profile.holdout || {}).flatMap(([name, value]) =>
      Number.isFinite(value?.epipolarPx) ? [`${name} ${pixels(value.epipolarPx)}`] : []);
    const methods = {
      device_reported: '出厂内参',
      refined_charuco: '标定板精修',
      refined_K_factory_D: '焦距和主点精修'
    };
    const sources = { station_calibration: '工位实时标定', derived_from_recordings: '从录制计算' };
    const method = profile.intrinsics?.cam0;
    const source = [sources[profile.source] || profile.source, profile.sourceDetail].filter(Boolean).join(' · ');
    const date = profile.createdAt ? new Date(profile.createdAt) : null;
    const saved = date && !Number.isNaN(date.getTime()) ? date.toLocaleString('zh-CN', { hour12: false }) : null;
    const frameCount = Number.isFinite(profile.frames) ? profile.frames : null;
    const detected = Number.isFinite(profile.framesDetected) ? profile.framesDetected : null;
    const difference = profile.vsDevice;
    let relative = null;
    if (difference) {
      relative = [
        `俯仰 ${format(difference.pitchDeg, 3, '°')}`,
        `横滚 ${format(difference.rollDeg, 3, '°')}`,
        `偏航 ${format(difference.yawDeg, 3, '°')}`,
        `基线 ${difference.baselineMm >= 0 ? '+' : ''}${baseline(difference.baselineMm)}`
      ].join(' · ');
    }
    return [
      ['单目重投影误差', mono.join(' · ')],
      ['三角化格长误差', format(Number.isFinite(profile.squareRelError) ? 100 * profile.squareRelError : null, 2, '%')],
      ['格长', baseline(profile.squareMm)],
      ['内参', methods[method] || method],
      ['使用帧数', frameCount],
      ['检出帧数', detected],
      ['覆盖', coverageText(profile.coverage || {})],
      ['留出极线误差', holdout.join(' · ')],
      ['相对出厂', relative],
      ['设备序列号', profile.serial],
      ['保存时间', saved],
      ['来源', source],
      ['角点记录', profile.captureDir]
    ];
  }

  function profileRow(profile, isCurrent) {
    const row = document.createElement('li');
    const heading = document.createElement('div');
    heading.className = 'head-stereo-heading';
    const label = document.createElement('strong');
    label.className = 'head-stereo-profile-name';
    label.textContent = profile.version ? `v${profile.version}` : '出厂参数';
    const title = document.createElement('span');
    title.append(label);
    heading.append(title);

    if (isCurrent) {
      const tag = document.createElement('span');
      tag.className = 'tag head-stereo-profile-current';
      tag.textContent = '当前';
      title.append(tag);
    } else if (profile.version && !profile.error) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'small';
      button.textContent = '设为当前';
      button.addEventListener('click', () => confirmCurrent(profile, button));
      heading.append(button);
    }
    row.append(heading);

    const readings = measurementList(overview(profile), 'overview');
    if (readings.childElementCount && !profile.error) row.append(readings);
    else {
      const note = document.createElement('p');
      note.className = 'muted head-stereo-profile-message';
      note.textContent = profile.error || (profile.version ? '暂无指标' : '连接头戴后可读取出厂参数。');
      row.append(note);
    }

    if (profile.version && !profile.error) {
      const values = measurementList([
        ['双目重投影误差', pixels(profile.jointReprojPx)], ...diagnostics(profile)
      ], 'detail');
      if (values.childElementCount) {
        const detail = document.createElement('details');
        detail.className = 'head-stereo-disclosure';
        const summary = document.createElement('summary');
        summary.textContent = '详细指标';
        detail.append(summary, values);
        row.append(detail);
      }
    }
    return row;
  }

  function renderProfiles(state) {
    const latest = state.latest ? { ...state.latest, vsDevice: state.latestVsDevice } : null;
    if (state.boardOnly && !latest) {
      $('headStereoProfiles').textContent = '相机未提供出厂内参。采集标定板后会同时求解两目的内参和相对位姿。';
      $('headStereoPreviousProfiles').replaceChildren();
      $('headStereoHistory').hidden = true;
      $('headStereoSummary').textContent = '待标定';
      return;
    }
    const factory = { baselineMm: state.deviceBaselineMm };
    const archived = (state.versions || []).filter(v => v.version !== latest?.version);
    if (latest && !state.boardOnly) archived.push(factory);
    $('headStereoProfiles').replaceChildren(profileRow(latest || factory, Boolean(latest || !state.error)));
    $('headStereoPreviousProfiles').replaceChildren(...archived.map(v => profileRow(v, false)));
    $('headStereoHistory').hidden = !archived.length;
    const shortBaseline = baseline((latest || factory).baselineMm);
    $('headStereoSummary').textContent = [latest ? `v${latest.version}` : '出厂参数', shortBaseline].filter(Boolean).join(' · ');
  }

  function render(state) {
    deviceReady = Boolean(state.serial);
    boardOnly = Boolean(state.boardOnly);
    if (boardOnly) refine.checked = true;
    refine.closest('label').hidden = boardOnly;
    const serial = $('headStereoSerial');
    serial.textContent = deviceReady ? '头戴已连接' : '头戴未连接';
    serial.title = state.serial || '';
    serial.toggleAttribute('data-connected', deviceReady);
    if (!squareEdited && Number.isFinite(state.squareMm)) square.value = state.squareMm;
    renderProfiles(state);

    const pending = state.pending;
    pendingToken = pending?.token || null;
    if (pending) {
      $('headStereoPendingMetrics').replaceChildren(measurementList([
        ...overview(pending), ['双目重投影误差', pixels(pending.jointReprojPx)]
      ], 'overview'));
      const details = measurementList(diagnostics(pending), 'detail');
      $('headStereoPending').replaceChildren(details);
      $('headStereoResultDetails').hidden = !details.childElementCount;
    }
    $('headStereoResultDetails').open = false;
    const guidance = $('headStereoGuidance');
    const notes = pending?.coverage?.guidance || [];
    guidance.replaceChildren(...notes.map(text => {
      const entry = document.createElement('li');
      entry.textContent = text;
      return entry;
    }));
    guidance.hidden = !notes.length;
    if (state.error) showStatus(state.error);
    updateControls();
  }

  function confirmCurrent(profile, trigger) {
    if (busy) return;
    const question = document.createElement('p');
    question.textContent = `将 v${profile.version} 用于之后新开始的录制？`;
    const yes = document.createElement('button');
    const no = document.createElement('button');
    yes.type = no.type = 'button';
    yes.className = 'primary small';
    no.className = 'small';
    yes.textContent = '确认';
    no.textContent = '取消';
    no.onclick = () => {
      confirm.hidden = true;
      trigger.focus();
    };
    yes.onclick = async () => {
      if (busy) return;
      confirm.hidden = true;
      busy = true;
      updateControls();
      try {
        const state = await post('/api/calibration/head-stereo/set-current', { version: profile.version, serial: profile.serial });
        showStatus(`v${profile.version} 已设为当前。`);
        render(state);
        window.dispatchEvent(new CustomEvent('head-stereo-updated', { detail: state }));
      } catch (error) {
        showStatus('设为当前失败：' + error.message);
      } finally {
        busy = false;
        updateControls();
      }
    };
    confirm.replaceChildren(question, yes, no);
    confirm.hidden = false;
    yes.focus();
  }

  function updateControls() {
    computeButton.disabled = busy || !deviceReady;
    square.disabled = busy;
    refine.disabled = busy || boardOnly;
    saveButton.disabled = busy || !pendingToken;
    result.hidden = !pendingToken || liveController !== null;
    computeButton.classList.toggle('primary', result.hidden);
    if (!liveController) computeButton.textContent = pendingToken ? '重新采集' : '开始采集';
  }

  async function load() {
    try {
      const state = await api('/api/calibration/head-stereo');
      if (!busy) render(state);
    } catch (error) {
      if (!busy) showStatus('读取头戴双目标定失败：' + error.message);
    }
  }

  // Render the live camera pair and coverage reported by the existing calibration collector.
  const GRID = [4, 3];
  const BAND = { near: '近', mid: '中', far: '远' };
  const TILT = { left: '左侧', right: '右侧', up: '对面', down: '这侧' };

  async function drawEye(eye, progress, signal) {
    const canvas = $('headStereoEye' + eye);
    const ctx = canvas.getContext('2d');
    try {
      const response = await fetch(capturePath('/frame/' + eye + '.jpg'), {
        headers: { 'X-Capture-Token': TOKEN }, cache: 'no-store', signal
      });
      if (!response.ok) return;
      const bitmap = await createImageBitmap(await response.blob());
      try {
        if (signal.aborted) return;
        canvas.height = Math.round(canvas.width * bitmap.height / bitmap.width);
        ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      } finally {
        bitmap.close();
      }
    } catch {
      return; // Keep the last usable preview when a frame is unavailable.
    }

    const key = 'cam' + eye;
    const covered = new Set((progress.cells?.[key] || []).map(cell => cell.join(',')));
    const cw = canvas.width / GRID[0], ch = canvas.height / GRID[1];
    for (let x = 0; x < GRID[0]; x++) {
      for (let y = 0; y < GRID[1]; y++) {
        const done = covered.has(x + ',' + y);
        ctx.fillStyle = done ? 'rgba(70,220,165,.2)' : 'rgba(0,0,0,.12)';
        ctx.fillRect(x * cw, y * ch, cw, ch);
        ctx.strokeStyle = done ? 'rgba(120,226,195,.65)' : 'rgba(255,255,255,.3)';
        ctx.strokeRect(x * cw + .5, y * ch + .5, cw - 1, ch - 1);
      }
    }
    const latest = progress.latest;
    const corners = latest?.[key] || [];
    if (latest) {
      const sx = canvas.width / latest.size[0], sy = canvas.height / latest.size[1];
      ctx.fillStyle = '#88f8c1';
      for (const [u, v] of corners) {
        ctx.beginPath();
        ctx.arc(u * sx, v * sy, 2.5, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
    const board = latest ? (corners.length >= 8 ? ` · ${corners.length} 个角点` : ' · 未检出标定板') : '';
    $('headStereoEye' + eye + 'Label').textContent = `CAM${eye} · ${covered.size}/12 格${board}`;
  }

  function goalBadges(host, names, counts, required) {
    const labels = Object.entries(names).map(([key, name]) => {
      const count = (counts || {})[key] || 0;
      const badge = document.createElement('span');
      badge.textContent = count >= required ? name + ' ✓' : `${name} ${count}/${required}`;
      badge.toggleAttribute('data-met', count >= required);
      return badge;
    });
    host.replaceChildren(...labels);
  }

  function updateProgress(progress) {
    if (progress.state !== 'capturing' && progress.state !== 'computing') return;
    const capturing = progress.state === 'capturing';
    const coverage = Math.min(1, progress.completion || 0);
    const bar = $('headStereoProgressBar');
    if (capturing) bar.value = coverage;
    else bar.removeAttribute('value');
    $('headStereoProgressText').textContent = capturing ? `覆盖 ${Math.round(100 * coverage)}%` : '正在计算标定…';
    $('headStereoElapsed').textContent = capturing ? `${Math.round(progress.elapsedS || 0)} s` : '';
    computeButton.hidden = capturing;
    computeButton.textContent = '计算中…';
    stopButton.hidden = !capturing;
    preview.hidden = !capturing;
    if (!capturing) return;
    $('headStereoHint').textContent = progress.hint || '';
    goalBadges($('headStereoDistance'), BAND, progress.distance, 3);
    goalBadges($('headStereoTilt'), TILT, progress.tilt, 2);
  }

  function startLive() {
    liveController = new AbortController();
    const { signal } = liveController;
    live.hidden = false;
    preview.hidden = true;
    computeButton.textContent = '正在准备…';
    $('headStereoProgressBar').removeAttribute('value');
    $('headStereoProgressText').textContent = '正在准备双目画面…';
    $('headStereoElapsed').textContent = '';
    for (const eye of [0, 1]) {
      const canvas = $('headStereoEye' + eye);
      canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
      $('headStereoEye' + eye + 'Label').textContent = 'CAM' + eye;
    }
    const tick = async () => {
      try {
        const progress = await api('/api/calibration/head-stereo/progress', { signal });
        if (signal.aborted) return;
        updateProgress(progress);
        if (panel.open && progress.state === 'capturing') {
          await Promise.all([drawEye(0, progress, signal), drawEye(1, progress, signal)]);
        }
      } catch {
        // The capture request reports calibration errors. Retry a temporary progress failure on the next tick.
      }
      if (!signal.aborted) liveTimer = setTimeout(tick, 200);
    };
    liveTimer = setTimeout(tick, 0);
  }

  function stopLive() {
    liveController?.abort();
    liveController = null;
    clearTimeout(liveTimer);
    live.hidden = true;
    stopButton.hidden = true;
    computeButton.hidden = false;
    computeButton.textContent = '开始采集';
  }

  $('headStereoOpenBoard').addEventListener('click', () => {
    const board = $('headStereoBoard');
    board.hidden = false;
    board.open = true;
  });
  square.addEventListener('input', () => { squareEdited = true; });

  stopButton.addEventListener('click', async () => {
    stopButton.disabled = true;
    try {
      await post('/api/calibration/head-stereo/stop', {});
    } catch (error) {
      showStatus('结束失败：' + error.message);
    } finally {
      stopButton.disabled = false;
    }
  });

  computeButton.addEventListener('click', async () => {
    if (!square.checkValidity()) {
      $('headStereoSettings').open = true;
      square.reportValidity();
      return;
    }
    busy = true;
    confirm.hidden = true;
    showStatus();
    startLive();
    updateControls();
    try {
      const state = await post('/api/calibration/head-stereo/capture', {
        keep_device_intrinsics: !refine.checked,
        square_mm: Number(square.value)
      });
      render(state);
    } catch (error) {
      showStatus('计算失败：' + error.message);
    } finally {
      busy = false;
      stopLive();
      updateControls();
    }
  });

  saveButton.addEventListener('click', async () => {
    if (!pendingToken || busy) return;
    busy = true;
    updateControls();
    try {
      const state = await post('/api/calibration/head-stereo/save', { token: pendingToken });
      showStatus(`已保存 v${state.saved.version}，后续录制将默认使用此档案。`);
      render(state);
      window.dispatchEvent(new CustomEvent('head-stereo-updated', { detail: state }));
    } catch (error) {
      showStatus('保存失败：' + error.message);
    } finally {
      busy = false;
      updateControls();
    }
  });

  panel.addEventListener('toggle', () => { if (panel.open && !busy) load(); });
  load();
})();
