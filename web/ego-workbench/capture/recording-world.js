/* Recording workspace. Camera, glove and world services keep their independent clocks. */
(() => {
  'use strict';

  const canvas = $('recordingWorldCanvas');
  const ctx = canvas.getContext('2d');
  const overview = $('recordingWorldFit');
  const backdrop = $('recordingCameraBackdrop');
  const cameraFeeds = [$('recordingCam0Feed'), $('recordingCam1Feed')];
  const primary = $('recordingPrimaryCamera');
  const cameraOverlay = $('recordingCameraOverlay');
  const stereoPreviews = $('recordingStereoPreviews');
  const square = $('recordingWorldSquare');
  const saveSquare = $('recordingWorldSaveSquare');
  const devicesPanel = $('recordingDevices');
  const detectionButton = $('recordingWorldDetection');
  const monoList = $('recordingMonoList'), monoStatus = $('recordingMonoStatus');
  const fixedStereo = $('recordingFixedStereo');
  const diagnostics = $('recordingWorldDiagnostics');
  const updateRates = $('recordingUpdateRatesText');
  const delivered = new Map();
  let egoPreviewHz = [], lastRateDraw = -Infinity, lastRateText = '', lastEgoRig = null;
  let stationProfiles = null, monoBinding = {}, monoPending = false, monoError = '', monoKey = '';
  const exoPair = $('recordingWorldExoPair');
  const fixedFields = $('recordingFixedFields');
  const fixedForm = $('recordingFixedConfig');
  const fixedButtons = [...$('recordingFixedActions').querySelectorAll('button')];
  const fixed = Object.fromEntries([
    'Camera', 'Profile', 'Square', 'Confirmed', 'Ego', 'Imu', 'Hand', 'Mount', 'Marker',
    'X', 'Y', 'Z', 'Rx', 'Ry', 'Rz', 'Offset', 'MountNote', 'Json', 'Transform'
  ].map(name => [name, $('recordingFixed' + name)]));
  const mountInputs = ['X', 'Y', 'Z', 'Rx', 'Ry', 'Rz'].map(name => fixed[name]);
  const worldDisplay = new WorldDisplay(), headDisplay = new WorldDisplay.EgoDisplay();
  const worldWrists = new WorldDisplay.WristDisplay(), cameraWrists = new WorldDisplay.WristDisplay();
  const fingerNames = ['thumb', 'index', 'middle', 'ring', 'little'];
  const fingerColors = ['#ffbc6b', '#77cdeb', '#80d3b1', '#a8a4f8', '#eb8fbc'];
  const settingsStatus = $('recordingWorldSettingsStatus');
  const defaultView = {yaw: -1.05, pitch: .83, distance: 1.25};
  const axes = ['#f18f83', '#8ee1b5', '#84b7fc'];
  const handColors = {left: '#a799ff', right: '#f6bd60'};
  const chains = [[0,1,2,3,4],[0,5,6,7,8,9],[0,10,11,12,13,14],[0,15,16,17,18,19],[0,20,21,22,23,24]];
  let config = null, scene = null, changing = null, reading = null, busy = false, recording = false, revision = 0;
  let lastAnchor = '', fittedRig = false, lookAt = [0, 0, 0], camera = {...defaultView}, dragging = null;
  let cameraView = false, waitingForWorld = false, lastWorldFix = -Infinity;
  let eyeLabels = [];
  let wristExpiryTimer = 0;
  let gridCache = null, lastDiagnostics = -Infinity;
  let legacy = null, savedFixed = null, fixedDraft = null, fixedBusy = false;
  let fixedDirty = false, poseEdited = false, fixedPoll = null, stream = null, lastLegacy = 0, lastRender = 0;
  let exoSources = {}, previewRole = '', previewTime = -Infinity, previewEpoch = 0;
  let detecting = false, detectionTime = -Infinity, detectionEpoch = 0, drawPending = false;

  const add = (a, b) => a.map((x, i) => x + b[i]);
  const sub = (a, b) => a.map((x, i) => x - b[i]);
  const scale = (v, k) => v.map(x => x * k);
  const dot = (a, b) => a.reduce((v, x, i) => v + x * b[i], 0);
  const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const unit = v => scale(v, 1 / Math.hypot(...v));
  const show = () => !document.hidden && ((!$('live').hidden && !$('directory').hidden) ||
    (devicesPanel.open && !$('calib').hidden && !$('calibDevices').hidden));
  const needsLegacy = () => show() && (fixedStereo.open || diagnostics.open || fixedBusy ||
    (config?.mode === 'ego_exo' && scene?.exo?.split));
  const transform = (t, p) => t.slice(0, 3).map(row => dot(row.slice(0, 3), p) + row[3]);
  const report = (id, text) => {
    const element = $(id);
    if (element.textContent !== text) element.textContent = text;
  };

  function noteUpdate(label, sample, now) {
    if (sample == null) return;
    let stream = delivered.get(label);
    if (!stream) {
      stream = {sample:null, times:[]};
      delivered.set(label, stream);
    }
    if (stream.sample === sample) return;
    stream.sample = sample;
    stream.times.push(now);
    while (stream.times[0] < now - 2400) stream.times.shift();
  }

  function renderRates(now) {
    if (!show() || now - lastRateDraw < 300) return;
    lastRateDraw = now;
    const summary = (label, hz) => [label,
      Number.isFinite(hz) && hz > 0 ? (1000 / hz).toFixed(0) + ' ms · ' + hz.toFixed(1) + ' Hz' : '等待更新'];
    const rows = [0, 1].map(index => summary('CAM' + index + ' 视频', egoPreviewHz?.[index]));
    for (const [role, feed] of Object.entries(exoSources))
      rows.push(summary(roleLabel(role) + ' 视频', feed.preview_hz));
    for (const label of ['Ego 全景位姿', '左腕 · Ego', '右腕 · Ego', '左腕 · EXO', '右腕 · EXO',
      '左手套骨架', '右手套骨架', ...Object.keys(exoSources).map(role => roleLabel(role) + ' 桌面复核'), '视图绘制']) {
      if ((label.startsWith('右') || label.includes('· EXO')) && !delivered.has(label)) continue;
      const times = delivered.get(label)?.times.filter(t => t >= now - 2400) || [];
      const last = times.at(-1);
      const recent = Number.isFinite(last) && now - last <= (label.endsWith('桌面复核') ? 1500 : 900);
      const span = last - times[0];
      rows.push(summary(label, recent && times.length > 1 && span > 0 ? (times.length - 1) * 1000 / span : null));
    }
    const rateText = JSON.stringify(rows);
    if (rateText === lastRateText) return;
    lastRateText = rateText;
    updateRates.replaceChildren(...rows.map(([label, value]) => {
      const row = document.createElement('span');
      const name = document.createElement('span');
      const period = document.createElement('span');
      row.className = 'recording-rate';
      row.setAttribute('role', 'listitem');
      name.className = 'recording-rate-label';
      period.className = 'recording-rate-value';
      name.textContent = label;
      period.textContent = value;
      row.append(name, period);
      return row;
    }));
  }

  function updateControls() {
    square.disabled = !config || recording || busy || fixedBusy || Boolean(changing);
    saveSquare.disabled = square.disabled || !square.validity.valid || square.valueAsNumber === config?.square_mm;
    detectionButton.hidden = config?.origin !== 'table';
    updateFixedControls();
    renderMonoProfiles();
  }

  function setCameraView(open) {
    cameraView = open;
    backdrop.hidden = primary.hidden = $('recordingCameraOverlayControl').hidden = !open;
    if (config?.origin === 'camera') { primary.value = '0'; primary.hidden = true; }
    const selected = Number(primary.value);
    for (const [index, feed] of cameraFeeds.entries()) {
      const host = open && index === selected ? backdrop : stereoPreviews;
      if (feed.parentElement !== host) {
        if (host === stereoPreviews && index === 0) host.prepend(feed);
        else host.append(feed);
      }
    }
    canvas.parentElement.dataset.view = open ? 'cam0' : 'overview';
    canvas.hidden = open && !cameraOverlay.checked;
    canvas.setAttribute('aria-label', open ? '相机画面的实时腕部与手指骨架' : 'Ego、EXO 与手部的实时坐标系');
    $('recordingWorldBadge').hidden = open;
    if (canvas.hidden) {
      $('recordingWristTracking').hidden = true;
      $('recordingWorldAssist').hidden = true;
    }
    overview.textContent = open ? '全景视图' : '相机视角';
    queueDraw();
  }

  function applyConfig(value) {
    const squareChanged = config?.square_mm !== value.square_mm;
    const originChanged = config?.origin !== value.origin;
    config = value;
    if (squareChanged) {
      square.value = value.square_mm;
      fixed.Square.value = value.square_mm;
    }
    if (originChanged) {
      waitingForWorld = value.origin === 'table';
      lastWorldFix = -Infinity;
      setCameraView(value.origin !== 'cam0');
    }
    updateControls();
    connectLegacy();
  }

  function settingsMessage(text, error = false) {
    settingsStatus.textContent = text;
    settingsStatus.dataset.error = String(error);
  }

  let locationTimeout;
  let measurementExpiry = 0;
  function reportWristLocations(state) {
    clearTimeout(locationTimeout);
    const age = state?.frame_age_ms;
    const fresh = Number.isFinite(age) && age < 700;
    measurementExpiry = fresh ? performance.now() + 700 - age : 0;
    for (const side of ['left','right']) {
      const hand = fresh && state.cameraHands?.[side];
      const origin = hand?.wrist?.origin;
      const valid = origin?.length === 3 && origin.every(Number.isFinite);
      const el = $(side+'CameraWrist');
      const text = valid ? origin.map((n,i) => 'XYZ'[i]+' '+Math.round(n*1000)).join('  ·  ')
        : hand?.status === 'stereo_fit_rejected' ? '双目拟合未通过'
        : hand?.status === 'disagree' ? '标定块各面的位置估计不一致'
        : hand?.observedIdsByEye?.some(ids => ids.length) ? '已看到标定块，等待有效位姿'
        : state?.cameraViews && fresh ? (hand ? '未定位 · 请露出手背标定块' : '等待该手标定档')
        : state?.cameraViews ? '等待新的相机测量'
        : (state?.reason || '等待定位');
      if (el.textContent !== text) el.textContent = text;
      el.dataset.located = String(!!valid);
    }
    if (fresh) locationTimeout = setTimeout(() => {
      reportWristLocations(null);
      queueDraw();
    }, 700-age);
  }

  function refresh() {
    connectLegacy();
    if (reading) return reading;
    if (!show() || changing) return;
    const current = revision;
    const view = !config ? 'raw' : config.origin === 'table' || !cameraView ? 'world'
      : 'camera';
    reading = api('/api/recording-world/state?view=' + view).then(value => {
      if (!changing && current === revision) accept(value);
    }).catch(error => {
      if (current !== revision) return;
      scene = null;
      reportWristLocations(null);
      worldWrists.update(null);
      cameraWrists.update(null);
      $('recordingWorldBadge').textContent = '等待定位';
      $('recordingWorldBadge').dataset.state = 'waiting';
      $('recordingWorldStatus').textContent = error.message === 'Not found'
        ? '实时坐标系服务尚未载入' : '定位服务暂不可用';
      $('recordingWorldSource').textContent = '';
      $('recordingWorldBoardCounts').hidden = true;
      $('recordingWorldDetails').textContent = error.message;
      renderPreviews();
      queueDraw();
    }).finally(() => { reading = null; });
    return reading;
  }

  function accept(value) {
    if (!value.config) return;
    if (!config || JSON.stringify(config) !== JSON.stringify(value.config)) applyConfig(value.config);
    const previous = scene;
    scene = value;
    reportWristLocations(value);
    const activeAnchor = scene.anchor?.device_ns || scene.anchor?.exo_anchor_id || '';
    const now = performance.now();
    const located = scene.status === 'located' && Boolean(scene.cameraFromWorld);
    const exo = scene.exo;
    const mono = Object.values(scene.exoMono || {});
    const aligned = mono.filter(view => view.calibrated).map(view => roleLabel(view.role));
    const unbound = mono.filter(view => view.online && ['choose_profile','profile_unavailable'].includes(view.state))
      .map(view => roleLabel(view.role));
    if (config.origin === 'table') {
      if (activeAnchor !== lastAnchor) lastWorldFix = -Infinity;
      if (located || exo?.calibrated || aligned.length) lastWorldFix = now;
      const waiting = !activeAnchor || now - lastWorldFix > 700;
      if (waiting !== waitingForWorld) {
        waitingForWorld = waiting;
        setCameraView(waiting);
      }
    }
    overview.hidden = !activeAnchor || config.origin === 'camera';
    if (located) noteUpdate('Ego 全景位姿', scene.camera_mono_ns, now);
    for (const side of ['left', 'right']) {
      const name = side === 'left' ? '左腕' : '右腕';
      if (scene.cameraHands?.[side]?.wrist) noteUpdate(name + ' · Ego', scene.camera_mono_ns, now);
      const hand = scene.exoHands?.[side];
      if (hand?.wrist) noteUpdate(name + ' · EXO', hand.role + ':' + hand.mono_ns, now);
    }
    for (const view of mono) noteUpdate(roleLabel(view.role) + ' 桌面复核', view.boardCheckNs, now);
    renderRates(now);
    const rigKey = [activeAnchor, scene.camera_generation, scene.camera_boot].join(':');
    if (lastEgoRig?.key !== rigKey) lastEgoRig = null;
    if (located && scene.geometry && scene.camera_mono_ns !== lastEgoRig?.sample) {
      lastEgoRig = {key:rigKey, sample:scene.camera_mono_ns, frusta:scene.geometry.frusta_world_m,
                    measured:now - (scene.frame_age_ms || 0)};
    }
    const handContext = [scene.camera_generation, scene.camera_boot, scene.wrist_revision, config.origin];
    cameraWrists.update(JSON.stringify([...handContext, scene.cameraViews]), scene.cameraHands,
      scene.device_ns, scene.frame_age_ms, now);
    worldWrists.update(JSON.stringify([...handContext, activeAnchor]), scene.previewHands || scene.hands,
      scene.device_ns, scene.frame_age_ms, now);
    if (activeAnchor !== lastAnchor) {
      lastAnchor = activeAnchor;
      fittedRig = false;
      fit();
    }
    if (scene.geometry && !fittedRig) {
      fittedRig = true;
      fit();
    }
    const monoStamp = data => Object.values(data || {}).map(hand => hand.role + ':' + hand.mono_ns).join('|');
    const previousAnchor = previous?.anchor?.device_ns || previous?.anchor?.exo_anchor_id || '';
    if (!previous || previous.camera_mono_ns !== scene.camera_mono_ns || previous.status !== scene.status ||
        previous.reason !== scene.reason || previousAnchor !== activeAnchor ||
        previous.wrist_revision !== scene.wrist_revision || previous.camera_generation !== scene.camera_generation ||
        previous.camera_boot !== scene.camera_boot ||
        previous.exo?.calibrated !== scene.exo?.calibrated || previous.exo?.hand?.host_ns !== scene.exo?.hand?.host_ns ||
        monoStamp(previous.exoHands) !== monoStamp(scene.exoHands) ||
        Object.keys(previous.exoMono || {}).some(role =>
          previous.exoMono[role].anchor_id !== scene.exoMono?.[role]?.anchor_id) ||
        Object.keys(scene.exoMono || {}).some(role => !(role in (previous.exoMono || {})))) queueDraw();
    if (now - lastDiagnostics < 180 && previous?.status === scene.status && previous?.reason === scene.reason &&
        previous?.exo?.calibrated === scene.exo?.calibrated && previous?.exo?.online === scene.exo?.online &&
        Boolean(previous?.anchor) === Boolean(scene.anchor)) return;
    lastDiagnostics = now;
    const badge = $('recordingWorldBadge');
    badge.dataset.state = located ? 'located' : scene.anchor ? 'unknown' : 'waiting';
    report('recordingWorldBadge', located ? (config.origin === 'table' ? '桌面系已定位' : 'CAM0 锚点已定位')
      : scene.anchor ? 'Ego 位姿未知' : '等待原点');
    report('recordingWorldStatus', cameraView ? (activeAnchor && waitingForWorld ? '相机视角 · 等待桌面重新定位' : '相机视角') : located
      ? 'Ego 双目 · ' + (scene.cameraFromWorld.source === 'ego_stereo_charuco' ? '桌面板定位'
        : scene.cameraFromWorld.source === 'stereo_reference_exposure' ? '已锁定参考帧' : '静态背景定位')
      : scene.reason || '等待双目画面');
    report('recordingWorldSource', aligned.length ? aligned.join('、') + ' · 已对齐桌面'
      : unbound.length ? unbound.join('、') + ' · 请在「设备与标定」选择内参'
      : mono.some(view => view.online && view.profile) ? '单目 EXO · 等待锁定桌面'
      : exo?.calibrated ? '双目 EXO · 已对齐桌面'
      : exo?.available_views?.length ? 'EXO 画面可用'
      : scene.anchor?.exo_anchor_id ? 'EXO 不在线 · 原点保留' : '');
    const details = [];
    if (scene.anchor?.device_ns) details.push('参考曝光 ' + scene.anchor.device_ns);
    else if (scene.anchor?.exo_anchor_id) details.push('参考系来自已锁定的固定 EXO 桌面');
    if (!located && scene.reason) details.push(scene.reason);
    if (located && Number.isFinite(scene.cameraFromWorld.medianReprojectionPx)) {
      details.push('背景重投影中位 ' + scene.cameraFromWorld.medianReprojectionPx.toFixed(2) + ' px');
    }
    const board = config.origin === 'table' && scene.board;
    $('recordingWorldBoardCounts').hidden = !board;
    if (board) {
      const [left, right] = board.corners_by_eye;
      report('recordingWorldBoardCounts', '角点 · CAM0 ' + left + ' · CAM1 ' + right + ' · 共同 ' + board.common_corners);
      if (located && board.reason) details.push(board.reason);
    }
    if (exo?.available_views?.length) {
      details.push('在线外部视角 ' + exo.available_views.map(role => role.toUpperCase()).join('、'));
      if (!exo.calibrated && !aligned.length) details.push('尚无匹配的实时桌面外参。');
    }
    for (const view of mono) {
      if (view.reason) details.push(roleLabel(view.role) + ' · ' + view.reason);
      else if (Number.isFinite(view.boardRmsPx))
        details.push(roleLabel(view.role) + ' 桌面板留出 RMS ' + view.boardRmsPx.toFixed(2) + ' px');
    }
    if (exo?.hand && exo.hand.mount_quality === 'rough_preview') details.push('外部手套 · 粗量安装');
    if (scene.hand_error) details.push(scene.hand_error);
    if (scene.recording_error) details.push('坐标记录写入失败 · ' + scene.recording_error);
    report('recordingWorldDetails', details.join('\n') || '尚无定位测量');
    if (scene.anchor && settingsStatus.textContent === '等待下一帧可靠的双目画面') settingsMessage('');
    renderPreviews();
    renderMonoProfiles();
  }

  const roleLabel = role => 'EXO ' + role.slice(3);
  const monoLabels = {
    choose_profile:'请选择对应内参', profile_unavailable:'内参已变更，重新选择',
    waiting_video:'等待视频', waiting_board:'等待固定桌面板', relocking_board:'标定板变化，正在重新对齐', aligned:'桌面已对齐',
    observation_failed:'当前画面无法定位'
  };

  function acceptStation(result) {
    stationProfiles = result.profiles;
    monoBinding = result.live_profiles || {};
    renderMonoProfiles();
    acceptBoardHeight(result.board_above_table_mm);
  }

  // 2026-11-30: board carrier height (station setting; recorded into each new recording at capture start).
  const boardHeight = $('recordingBoardHeight'), boardHeightSave = $('recordingBoardHeightSave');
  let savedBoardHeight = null;
  function acceptBoardHeight(value) {
    if (!Number.isFinite(value)) return;
    savedBoardHeight = value;
    if (document.activeElement !== boardHeight) boardHeight.value = value;
    boardHeightSave.disabled = true;
  }
  boardHeight.addEventListener('input', () => {
    boardHeightSave.disabled = !boardHeight.validity.valid || boardHeight.valueAsNumber === savedBoardHeight;
  });
  document.querySelectorAll('[data-board-height]').forEach(button => button.addEventListener('click', () => {
    boardHeight.value = button.dataset.boardHeight;
    boardHeight.dispatchEvent(new Event('input'));
  }));
  $('recordingBoardHeightControl').onsubmit = async event => {
    event.preventDefault();
    if (boardHeightSave.disabled) return;
    boardHeightSave.disabled = true;
    try {
      const result = await post('/api/exo/station', {board_above_table_mm: boardHeight.valueAsNumber});
      acceptBoardHeight(result.board_above_table_mm);
      settingsMessage('已保存标定板高度 ' + result.board_above_table_mm + ' mm（之后的新录制使用）');
    } catch (error) {
      settingsMessage(error.message, true);
      boardHeightSave.disabled = false;
    }
  };
  api('/api/exo/station').then(result => acceptBoardHeight(result.board_above_table_mm)).catch(() => {});

  async function openExoCalibration() {
    await showCaptureTab('calib');
    document.querySelector('[data-calib-view="calibDevices"]')?.click();
    const panel = $('exoStationCalibration');
    panel.open = true;
    panel.scrollIntoView({block:'nearest'});
  }

  async function bindMono(role, profileId) {
    monoPending = true;
    monoError = '';
    renderMonoProfiles();
    try {
      const result = await post('/api/recording-world/exo-profile', {role, profile_id:profileId});
      monoBinding = result.live_profiles;
      refresh();
    } catch (error) {
      monoError = error.message;
    } finally {
      monoPending = false;
      renderMonoProfiles();
    }
  }

  function renderMonoProfiles() {
    if (!devicesPanel.open) return;
    const roles = Object.keys(exoSources).sort();
    const rows = roles.map(role => {
      const feed = exoSources[role], binding = monoBinding[role];
      const view = scene?.exoMono?.[role];
      const selected = binding?.source_id === feed.id ? binding.profile_id : '';
      const profiles = (stationProfiles || []).filter(item => item.id === selected ||
        !feed.shape || item.image_size.join() === feed.shape.join());
      const status = view?.reason || monoLabels[view?.state] ||
        (selected ? (config?.origin === 'table' && config?.mode === 'ego_exo' ? '等待读取画面' : '切换到桌面全景后启用')
          : '请选择对应内参');
      return {role, selected, profiles, status, disabled:recording || busy || monoPending || !stationProfiles};
    });
    const key = JSON.stringify(rows);
    if (monoKey !== key) {
      monoKey = key;
      monoList.replaceChildren(...rows.map(row => {
        const label = document.createElement('label');
        const select = document.createElement('select');
        const hint = document.createElement('span');
        hint.className = 'muted';
        hint.textContent = row.status;
        select.setAttribute('aria-label', roleLabel(row.role) + ' 内参');
        select.append(new Option('不用于定位', ''), ...row.profiles.map(item =>
          new Option(item.label + ' · ' + item.image_size.join(' × '), item.id)));
        if (row.selected && !row.profiles.some(item => item.id === row.selected))
          select.add(new Option('档案不可用', row.selected));
        select.value = row.selected;
        select.disabled = row.disabled;
        select.onchange = () => bindMono(row.role, select.value);
        label.append(roleLabel(row.role), select, hint);
        return label;
      }));
    }
    const message = monoError || (rows.length ? '' : '在上方连接一台 EXO 后选择内参。');
    monoStatus.hidden = !message;
    report('recordingMonoStatus', message);
  }

  $('recordingOpenExoCalibration').onclick = openExoCalibration;
  window.addEventListener('exo-station-updated', event => acceptStation(event.detail));
  fixedStereo.addEventListener('toggle', connectLegacy);
  diagnostics.addEventListener('toggle', connectLegacy);

  function renderRawExo() {
    let visible = false;
    for (let i = 1; i <= 3; i++) {
      const role = 'exo' + i;
      const feed = $('recordingExoFeed' + i);
      feed.hidden = !exoSources[role] || (!exoPair.hidden && previewRole === role);
      visible ||= !feed.hidden;
    }
    $('recordingWorldExoViews').hidden = !visible;
  }

  function renderPreviews() {
    const selected = legacy?.config?.camera || scene?.exo?.role;
    const raw = exoSources[selected];
    const monoAssigned = !!raw && monoBinding[selected]?.source_id === raw.id;
    const packed = !monoAssigned && raw?.ready && raw.shape?.join() === legacy?.config?.exo_layout?.frame_size?.join();
    const role = !monoAssigned && needsLegacy() && (packed || (raw?.ready && scene?.exo?.split && scene.exo.role === selected))
      ? selected : '';
    if (previewRole !== role) {
      previewRole = role;
      previewTime = -Infinity;
      previewEpoch++;
      exoPair.hidden = true;
      for (const eye of ['A', 'B']) $('recordingWorldExo' + eye).removeAttribute('src');
    }
    renderRawExo();
    const now = performance.now();
    if (role && now - previewTime >= 340) {
      previewTime = now;
      const epoch = ++previewEpoch;
      let loaded = 0;
      for (const eye of ['A', 'B']) {
        const target = $('recordingWorldExo' + eye);
        const image = new Image();
        image.onload = () => {
          if (epoch !== previewEpoch) return;
          target.src = image.src;
          if (++loaded === 2) {
            exoPair.hidden = false;
            renderRawExo();
          }
        };
        image.onerror = () => {
          if (epoch !== previewEpoch) return;
          exoPair.hidden = true;
          renderRawExo();
        };
        image.src = capturePath('/api/world/preview/' + eye.toLowerCase() + '.jpg?t=' + Date.now());
      }
    }

    const enabled = detecting && show() && !detectionButton.hidden;
    if (!enabled) {
      detectionTime = -Infinity;
      detectionEpoch++;
      for (const i of [0, 1]) {
        $('recordingWorldEgo' + i).hidden = true;
        $('cam' + i).closest('figure').classList.remove('showing-detection');
      }
    } else if (now - detectionTime >= 340) {
      detectionTime = now;
      const epoch = ++detectionEpoch;
      for (const i of [0, 1]) {
        const target = $('recordingWorldEgo' + i);
        const image = new Image();
        const showDetection = visible => {
          if (epoch !== detectionEpoch) return;
          if (visible) target.src = image.src;
          target.hidden = !visible;
          target.closest('figure').classList.toggle('showing-detection', visible);
        };
        image.onload = () => showDetection(true);
        image.onerror = () => showDetection(false);
        image.src = capturePath('/api/recording-world/board/' + i + '.jpg?t=' + Date.now());
      }
    }
  }

  function sharedTable() {
    const anchor = legacy?.table_anchor;
    const id = scene?.anchor?.exo_anchor_id;
    return config?.mode === 'ego_exo' && config.origin === 'table' && scene?.anchor &&
      scene.exo?.calibrated && anchor && Math.abs(config.square_mm - anchor.table_square_mm) < 1e-6 &&
      (!id || String(anchor.locked_host_ns) === id);
  }

  function queueDraw() {
    if (drawPending || !show()) return;
    drawPending = true;
    requestAnimationFrame(() => {
      drawPending = false;
      if (show()) draw();
    });
  }

  function fixedMetrics(world) {
    const rows = [];
    if (world.reason) rows.push(world.reason);
    if (world.board_corners_by_eye) rows.push('EXO 板角点 A / B · ' + world.board_corners_by_eye.join(' / '));
    else if (Number.isFinite(world.board_corner_count)) rows.push('EXO 板角点 · ' + world.board_corner_count);
    if (world.detected_marker_ids?.length) rows.push('手背标签 · ' + world.detected_marker_ids.join('、'));
    const values = [
      ['桌面重投影', world.table_quality?.reprojection_rms_px, 'px'],
      ['标定块重投影', world.hand_quality?.reprojection_rms_px, 'px'],
      ['视触接收配对差', world.pairing_delta_ms, 'ms'],
      ['定位处理', world.processing_ms, 'ms'],
      ['EXO 接收到位姿', world.latency_ms?.receipt_to_pose_ms, 'ms'],
      ['位姿年龄', world.frame_age_ms, 'ms'],
      ['最新手指输入年龄', world.glove_input_age_ms ?? world.glove_age_ms, 'ms']
    ];
    const head = world.ego_head;
    if (head?.enabled) {
      if (head.board_corners_by_eye) rows.push('Ego 板角点 CAM0 / CAM1 · ' + head.board_corners_by_eye.join(' / '));
      if (head.camera_centers_world_m?.[0]) {
        const pos = head.camera_centers_world_m[0].map((value, i) => 'XYZ'[i] + ' ' + (value * 1000).toFixed(0));
        rows.push('CAM0 位置' + (head.position_valid === false ? '（保持）' : '') + ' · ' + pos.join(' / ') + ' mm');
      }
      values.push(['Ego 桌面板重投影', head.quality?.reprojection_rms_px, 'px'],
        ['Ego 两目设备时间差', head.pair_delta_ms, 'ms'], ['最近视觉定位', head.visual_age_ms, 'ms']);
      if (head.imu_enabled) {
        const imu = head.imu_status;
        const imuStatus = imu?.connected
          ? (Number(imu.rate_hz || 0).toFixed(0) + ' Hz · ' +
             (head.imu_assisted ? '辅助中' : imu.direction_check?.reason || imu.reason || '等待视觉对齐'))
          : '等待新鲜数据';
        rows.push('IMU · ' + imuStatus);
      }
    }
    for (const [name, value, unit] of values) {
      if (Number.isFinite(value)) rows.push(name + ' · ' + value.toFixed(2) + ' ' + unit);
    }
    if (world.display_sample_ns) rows.push('实时手指与最近一次实测腕位姿组合显示');
    if (world.mount_quality === 'rough_preview') rows.push('粗量安装 · ' + world.mount_note);
    if (head?.enabled && head.reason) rows.push(head.reason);
    return rows.join('\n');
  }

  function updateFixedControls() {
    const feed = exoSources[fixed.Camera.value];
    const expected = legacy?.config?.exo_layout?.frame_size;
    const shape = feed?.shape;
    const info = expected && shape && feed.ready && shape.join() !== expected.join()
      ? roleLabel(fixed.Camera.value) + ' 当前 ' + shape.join(' × ') + '，配置的双目合帧为 ' + expected.join(' × ')
      : '';
    report('recordingFixedInputInfo', info);
    $('recordingFixedInputInfo').hidden = !info;
    const cal = legacy?.stereo_calibration;
    const locked = recording || busy || !legacy || fixedBusy || Boolean(changing);
    fixedFields.disabled = locked || Boolean(cal?.collecting || cal?.computing);
    const allowed = {
      collect: legacy?.config?.table_confirmed,
      stop: cal?.collecting,
      fit: cal?.samples >= 16,
      anchor: legacy?.config?.table_confirmed && legacy?.config?.exo_profile && !cal?.collecting && !legacy?.anchor_requested,
      clear_anchor: legacy?.table_anchor || legacy?.anchor_requested
    };
    for (const button of fixedButtons) {
      button.disabled = locked || fixedDirty || cal?.computing || !allowed[button.dataset.fixedAction];
    }
    fixed.Transform.hidden = fixed.Marker.value !== 'block_local' || fixed.Mount.value === 'disabled';
    report('recordingFixedImuStatus', imuStatus());
  }

  function imuStatus() {
    if (!fixed.Imu.checked) return '';
    if (fixedDirty) return '保存后启用头戴定位和 IMU 朝向辅助';
    if (config?.mode !== 'ego_exo' || config.origin !== 'table') return '固定 EXO 对齐到桌面后可用';
    if (state?.camera?.connected === false) return '已启用 · 等待连接头戴双目';
    if (!legacy?.table_anchor) return '已启用 · 等待固定 EXO 锁定桌面';
    const head = legacy.ego_head;
    const imu = head?.imu_status;
    if (head?.imu_assisted) return head.position_valid ? '视觉 + IMU 朝向辅助' : 'IMU 朝向辅助 · 位置保持';
    if (imu?.reason) return imu.reason;
    if (imu?.direction_check?.ready) return '方向已核对 · 等待头戴双目看到桌面板';
    if (imu?.connected) return imu.direction_check?.reason || '缓慢转头并点头，核对 IMU 旋转方向';
    return '已启用 · 等待头戴相机的 IMU 数据';
  }

  function fillFixed(value) {
    fixedDraft = structuredClone(value);
    fixed.Json.value = JSON.stringify(value, null, 2);
    for (const [field, key] of [['Camera','camera'], ['Profile','exo_profile'], ['Square','table_square_mm'],
      ['Hand','hand_side'], ['Marker','marker_frame'], ['Offset','glove_time_offset_ms'], ['MountNote','mount_note']]) {
      fixed[field].value = value[key];
    }
    fixed.Confirmed.checked = value.table_confirmed;
    fixed.Ego.checked = value.ego_enabled || value.ego_imu_enabled;
    fixed.Imu.checked = value.ego_imu_enabled;
    fixed.Mount.value = value.mount_confirmed ? 'confirmed' : value.mount_preview ? 'rough_preview' : 'disabled';
    const t = value.T_wrist_from_block;
    let pose = [];
    if (t) {
      const y = Math.asin(Math.max(-1, Math.min(1, -t[2][0])));
      const singular = Math.abs(Math.cos(y)) < 1e-8;
      const x = singular ? Math.atan2(-t[1][2], t[1][1]) : Math.atan2(t[2][1], t[2][2]);
      const z = singular ? 0 : Math.atan2(t[1][0], t[0][0]);
      pose = [...t.slice(0, 3).map(row => row[3] * 1000), ...[x, y, z].map(v => v * 180 / Math.PI)];
    }
    mountInputs.forEach((input, i) => { input.value = pose[i] ?? ''; });
    poseEdited = false;
    updateFixedControls();
  }

  function configFromForm() {
    const value = {...fixedDraft, camera: fixed.Camera.value, exo_profile: fixed.Profile.value,
      table_square_mm: config?.square_mm ?? fixed.Square.valueAsNumber, table_confirmed: fixed.Confirmed.checked,
      ego_enabled: fixed.Ego.checked, ego_imu_enabled: fixed.Imu.checked,
      hand_side: fixed.Hand.value, marker_frame: fixed.Marker.value,
      mount_confirmed: fixed.Mount.value === 'confirmed', mount_preview: fixed.Mount.value === 'rough_preview',
      mount_note: fixed.MountNote.value.trim(), glove_time_offset_ms: fixed.Offset.valueAsNumber};
    if (!fixed.Transform.hidden && (poseEdited || !value.T_wrist_from_block)) {
      const pose = mountInputs.map(input => input.valueAsNumber);
      if (!pose.every(Number.isFinite)) throw new Error('请输入安装位置和旋转角度');
      const [x, y, z] = pose.slice(3).map(v => v * Math.PI / 180);
      const [cx, cy, cz] = [x, y, z].map(Math.cos), [sx, sy, sz] = [x, y, z].map(Math.sin);
      const rotation = [
        [cz*cy, cz*sy*sx-sz*cx, cz*sy*cx+sz*sx],
        [sz*cy, sz*sy*sx+cz*cx, sz*sy*cx-cz*sx],
        [-sy, cy*sx, cy*cx]
      ];
      value.T_wrist_from_block = [...rotation.map((row, i) => [...row, pose[i]/1000]), [0,0,0,1]];
    }
    return value;
  }

  function addProfiles(profiles, additional) {
    const labels = [...new Set([...(profiles || []), additional].filter(Boolean))];
    if (labels.join() === Array.from(fixed.Profile.options).slice(1).map(item => item.value).join()) return;
    const selected = fixed.Profile.value;
    const placeholder = labels.length ? '选择固定 EXO 双目档案' : '暂无固定 EXO 双目档案';
    fixed.Profile.replaceChildren(new Option(placeholder, ''), ...labels.map(name => new Option(name, name)));
    fixed.Profile.value = labels.includes(selected) ? selected : '';
  }

  function acceptLegacy(value, immediate = false) {
    if (!value?.config || (legacy?.server_mono_ns && value.server_mono_ns < legacy.server_mono_ns)) return;
    const now = performance.now();
    legacy = value;
    lastLegacy = now;
    worldDisplay.update(value, now);
    headDisplay.update(value, now);
    if (immediate || now - lastRender > 180 || !savedFixed) {
      lastRender = now;
      const changed = JSON.stringify(value.config) !== JSON.stringify(savedFixed);
      savedFixed = value.config;
      addProfiles(value.profiles, fixedDirty ? fixedDraft?.exo_profile || fixed.Profile.value : value.config.exo_profile);
      if (!fixedDirty && (changed || !fixedDraft)) fillFixed(savedFixed);
      const cal = value.stereo_calibration;
      if (cal) {
        const counts = cal.samples ? ' · ' + cal.samples + ' 组' : '';
        const quality = cal.saved_quality?.held_out_max_rms_px;
        const validation = Number.isFinite(quality) ? ' · 留出误差 ' + quality.toFixed(2) + ' px' : '';
        const table = value.table_anchor ? '桌面已锁定' : value.anchor_requested ? '等待稳定板画面' : '桌面未锁定';
        report('recordingFixedStatus', [table + counts + validation, cal.message].filter(Boolean).join('\n'));
      }
      if (devicesPanel.open && $('recordingWorldDiagnostics').open) report('recordingFixedMetrics', fixedMetrics(value));
      updateControls();
      renderPreviews();
    }
    queueDraw();
  }

  function connectLegacy() {
    if (!needsLegacy()) {
      stream?.close();
      stream = null;
      return;
    }
    // Five video streams already need five HTTP/1.1 connections. Leave one
    // available for controls, glove data and pose requests.
    const streamAllowed = Object.values(exoSources).filter(source => source.ready && source.preview_id).length < 3;
    if (!streamAllowed && stream) {
      stream.close();
      stream = null;
    }
    if (streamAllowed && !stream && typeof EventSource !== 'undefined') {
      const source = new EventSource(capturePath('/api/world/stream?rate=30'));
      stream = source;
      source.onmessage = event => {
        if (stream !== source) return;
        try { acceptLegacy(JSON.parse(event.data)); }
        catch (error) { report('recordingFixedFeedback', error.message); }
      };
    }
    const fallbackInterval = stream ? 500 : 100;
    if (!fixedPoll && (!lastLegacy || performance.now() - lastLegacy > fallbackInterval)) {
      fixedPoll = api('/api/world/state')
        .then(value => { if (needsLegacy()) acceptLegacy(value, true); })
        .catch(error => {
          if (!needsLegacy() || performance.now() - lastLegacy <= 500) return;
          worldDisplay.update(null, performance.now());
          headDisplay.update(null, performance.now());
          report('recordingFixedStatus', '定位服务暂不可用 · ' + error.message);
        }).finally(() => { fixedPoll = null; });
    }
  }

  $('recordingWorldCalibration').onclick = () => {
    showCaptureTab('calib');
    document.querySelector('[data-calib-view="calibDevices"]').click();
    devicesPanel.open = true;
    devicesPanel.scrollIntoView({block: 'nearest'});
  };
  async function showEgoCalibrationStatus() {
    if (!devicesPanel.open) return;
    try {
      const cal = await api('/api/calibration');
      const streams = Object.values(cal.streams || {});
      const complete = ['cam0', 'cam1'].every(id => streams.some(eye => eye.frame_id === id && eye.K_complete));
      const status = complete && Number.isFinite(cal.stereo_extrinsics?.baseline_m)
        ? '头戴双目 · 已读取设备上报的内外参'
        : '头戴双目 · 等待两目内参和相对外参';
      report('recordingEgoCalibrationStatus', status);
    } catch {
      report('recordingEgoCalibrationStatus', '头戴双目 · 暂时无法读取标定状态');
    }
  }

  $('liveRefreshSources').addEventListener('click', showEgoCalibrationStatus);
  devicesPanel.addEventListener('toggle', () => {
    $('recordingWorldCalibration').setAttribute('aria-expanded', String(devicesPanel.open));
    if (devicesPanel.open) {
      showEgoCalibrationStatus();
      api('/api/exo/station').then(result => {
        monoError = '';
        acceptStation(result);
      }).catch(error => {
        monoError = error.message;
        renderMonoProfiles();
      });
    }
    connectLegacy();
    renderPreviews();
  });
  $('recordingWorldDiagnostics').addEventListener('toggle', () => {
    if (legacy && $('recordingWorldDiagnostics').open) report('recordingFixedMetrics', fixedMetrics(legacy));
  });
  detectionButton.onclick = () => {
    detecting = !detecting;
    detectionButton.setAttribute('aria-pressed', String(detecting));
    renderPreviews();
  };
  fixedForm.addEventListener('input', event => {
    if (fixedFields.disabled || event.target === fixed.Json) return;
    fixedDirty = true;
    if (event.target === fixed.Imu && fixed.Imu.checked) fixed.Ego.checked = true;
    if (event.target === fixed.Ego && !fixed.Ego.checked) fixed.Imu.checked = false;
    if (mountInputs.includes(event.target)) poseEdited = true;
    report('recordingFixedFeedback', '设置待保存');
    updateFixedControls();
  });
  $('recordingFixedLoadJson').onclick = () => {
    try {
      const value = JSON.parse(fixed.Json.value);
      if (!value || Array.isArray(value) || typeof value !== 'object') throw new Error('请填写 JSON 对象');
      if (value.T_wrist_from_block != null && (!Array.isArray(value.T_wrist_from_block) ||
          value.T_wrist_from_block.length !== 4 ||
          value.T_wrist_from_block.some(row => !Array.isArray(row) || row.length !== 4 || !row.every(Number.isFinite)))) {
        throw new Error('安装变换须为 4×4 数值矩阵');
      }
      fixedDirty = true;
      const draft = {...savedFixed, ...value};
      addProfiles(legacy?.profiles, draft.exo_profile);
      fillFixed(draft);
      report('recordingFixedFeedback', '已填入设置，保存后生效');
    } catch (error) { report('recordingFixedFeedback', error.message); }
  };
  fixedForm.onsubmit = async event => {
    event.preventDefault();
    if (fixedFields.disabled) return;
    fixedBusy = true;
    updateControls();
    try {
      const next = await post('/api/world/config', configFromForm());
      fixedDirty = false;
      fixedDraft = null;
      acceptLegacy(next, true);
      report('recordingFixedFeedback', '已保存');
    } catch (error) { report('recordingFixedFeedback', error.message); }
    finally { fixedBusy = false; updateControls(); }
  };
  for (const button of fixedButtons) {
    button.onclick = async () => {
      fixedBusy = true;
      updateControls();
      try {
        acceptLegacy(await post('/api/world/action', {action: button.dataset.fixedAction}), true);
        report('recordingFixedFeedback', '');
      } catch (error) { report('recordingFixedFeedback', error.message); }
      finally { fixedBusy = false; updateControls(); }
    };
  }

  function fit() {
    const now = performance.now();
    const shared = sharedTable();
    const rig = scene?.geometry?.frusta_world_m || (shared && headDisplay.sample(now)?.frusta_world_m);
    const points = [[0, 0, 0], ...(rig || []).flat()];
    if (scene?.exo?.T_world_from_camera) points.push(transform(scene.exo.T_world_from_camera, [0, 0, 0]));
    if (shared) points.push(...(worldDisplay.sample(now)?.positions_world_m || []));
    const table = config?.origin === 'table';
    if (table) points.push([8*config.square_mm/1000, -5*config.square_mm/1000, 0]);
    const view = points.map(p => table ? p : [p[0], p[2], -p[1]]);
    lookAt = scale(view.reduce(add), 1 / view.length);
    const radius = Math.max(.32, ...view.map(point => Math.hypot(...sub(point, lookAt))));
    const narrow = canvas.clientWidth < canvas.clientHeight;
    camera = {...defaultView, distance: Math.max(radius * (narrow ? 4.6 : 3.3), defaultView.distance)};
    queueDraw();
  }

  let wristEdit = null, gloveJoints = {};
  function liveHandPoints(side, wrist) {
    const local = gloveJoints[side]?.points;
    if (!local) return null;
    return local.map(p => wrist.origin.map((position, axis) =>
      position + p[0]*wrist.axes[0][axis] + p[1]*wrist.axes[1][axis] + p[2]*wrist.axes[2][axis]));
  }

  function draw() {
    if (canvas.hidden) return;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    // Bound the live overlay surface on high-DPI and large displays.
    const pixelRatio = Math.min(window.devicePixelRatio || 1, 1.5, Math.sqrt(1250000 / (width * height)));
    if (canvas.width !== Math.round(width * pixelRatio) || canvas.height !== Math.round(height * pixelRatio)) {
      canvas.width = Math.round(width * pixelRatio);
      canvas.height = Math.round(height * pixelRatio);
    }
    ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const table = config?.origin === 'table';
    const toView = p => table ? p : [p[0], p[2], -p[1]];
    const {yaw, pitch, distance} = camera;
    const from = add(lookAt, scale([Math.cos(yaw)*Math.cos(pitch), Math.sin(yaw)*Math.cos(pitch), Math.sin(pitch)], distance));
    const forward = unit(sub(lookAt, from));
    const right = unit(cross(forward, [0, 0, 1])), up = cross(right, forward);
    const activeCamera = Number(primary.value);
    const video = $('cam' + activeCamera);
    const project = cameraView ? WorldDisplay.cameraProjector(
      !video.hidden && video.naturalWidth ? scene?.cameraViews?.[activeCamera] : null, width, height) : p => {
      const offset = sub(toView(p), from);
      const depth = dot(offset, forward);
      return depth > .02 ? [width/2 + dot(offset,right)*height*.92/depth,
                            height*.53 - dot(offset,up)*height*.92/depth] : null;
    };
    const segment = (points, a, b) => {
      const p = points[a], q = points[b];
      if (p && q) {
        ctx.moveTo(...p);
        ctx.lineTo(...q);
      }
    };
    const stroke = (color, weight) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = weight;
      ctx.stroke();
    };
    const line = (a, b, color, weight = 1) => {
      ctx.beginPath();
      segment([project(a), project(b)], 0, 1);
      stroke(color, weight);
    };
    const label = (p, text, color, offset = [6, -5]) => {
      const point = project(p);
      if (!point) return;
      ctx.font = '12px system-ui';
      ctx.strokeStyle = '#101e2b';
      ctx.lineWidth = 3;
      ctx.strokeText(text, ...add(point, offset));
      ctx.fillStyle = color;
      ctx.fillText(text, ...add(point, offset));
    };
    const arrows = (p, directions, length) => directions.forEach((dir, i) => {
      const end = add(p, scale(dir, length));
      line(p, end, axes[i], 2.5);
      if (length > .07) label(end, ['X','Y','Z'][i], axes[i]);
    });
    const frustum = (v, text, color, offset) => {
      const points = v.map(project);
      ctx.beginPath();
      for (let i = 1; i < points.length; i++) {
        segment(points, 0, i);
        segment(points, i, i % 4 + 1);
      }
      stroke(color, 1.5);
      label(v[0], text, color, offset);
    };
    const now = performance.now();
    noteUpdate('视图绘制', now, now);
    const measured = scene?.cameraHands;
    const hands = (cameraView ? cameraWrists : worldWrists).sample(now);
    const monoFallbacks = cameraView ? {} : Object.fromEntries(Object.entries(scene?.exoHands || {}).filter(
      ([side]) => !(scene?.hands?.[side]?.wrist || scene?.previewHands?.[side]?.wrist)));
    const statusLines = Object.entries(monoFallbacks).map(([side, hand]) =>
      roleLabel(hand.role) + ' · ' + (side === 'left' ? '左腕' : '右腕') + '补位');
    for (const [side, current] of Object.entries(measured || {})) {
      if (monoFallbacks[side]) continue;
      const name = side === 'left' ? '左腕' : '右腕';
      if (hands[side]?.holding) statusLines.push(name + '短时保持');
      else if (!cameraView && scene?.previewHands?.[side]?.wrist) statusLines.push(name + '实测 · 相机静止短时保持');
      else if (!hands[side] && current.wrist && !cameraView) statusLines.push(name + '已识别 · 等待世界系定位');
      else if (!hands[side] && current.wrist) statusLines.push(name + '等待新帧');
      else if (!hands[side] && current.status === 'stereo_fit_rejected') statusLines.push(name + '双目拟合未通过');
      else if (!hands[side] && current.status !== 'no_marker') statusLines.push(name + '标签位姿未通过');
      else if (!hands[side]) statusLines.push(name + '等待标签');
    }
    if (cameraView && !Object.keys(measured || {}).length) statusLines.push(scene?.reason || '等待腕部数据');
    const tracking = $('recordingWristTracking');
    report('recordingWristTracking', statusLines.join(' · '));
    tracking.hidden = !statusLines.length;
    tracking.dataset.holding = String(Object.values(hands).some(hand => hand.holding) || Boolean(scene?.previewHands));
    clearTimeout(wristExpiryTimer);
    if (Object.keys(hands).length || !cameraView && lastEgoRig && now - lastEgoRig.measured < 750)
      wristExpiryTimer = setTimeout(queueDraw, 90);

    const drawHand = (points, color) => {
      const projected = points.map(point => point && project(point));
      ctx.beginPath();
      for (const chain of chains) {
        for (let i = 1; i < chain.length; i++) segment(projected, chain[i - 1], chain[i]);
      }
      stroke(color, 2.5);
    };
    const drawEgoHand = (side, hand) => {
      const color = handColors[side];
      const points = liveHandPoints(side, hand.wrist) || hand.skeleton?.points;
      if (hand.holding) ctx.globalAlpha = .48;
      if (points) drawHand(points, color);
      const centre = project(hand.wrist.origin);
      if (centre) {
        ctx.beginPath(); ctx.arc(centre[0], centre[1], 5, 0, Math.PI*2);
        ctx.fillStyle = color; ctx.fill(); stroke('#17131f', 1.5);
      }
      arrows(hand.wrist.origin, hand.wrist.axes, .045);
      label(hand.wrist.origin, (side === 'left' ? '左腕' : '右腕') + (hand.holding ? ' · 短时保持' : ''), color);
      if (!hand.holding) for (const tag of hand.tags || []) label(tag.origin, 'ID ' + tag.idx, '#d5e3e9');
      ctx.globalAlpha = 1;
    };
    const drawEdit = (saved, edited, dirty) => {
      if (dirty && saved) {
        ctx.globalAlpha = .45;
        if (saved.points) drawHand(saved.points, '#e7edf6');
        label(saved.wrist.origin, '已保存', '#dbe4ef');
        ctx.globalAlpha = 1;
      }
      if (edited.points) drawHand(edited.points, '#78e2cb');
      arrows(edited.wrist.origin, edited.wrist.axes, .045);
      label(edited.wrist.origin, dirty ? '正在调整' : '当前档案', '#78e2cb');
    };

    if (cameraView) {
      $('recordingWorldAssist').hidden = true;
      if (now < measurementExpiry && !video.hidden && video.naturalWidth) {
        const fit = Math.min(width / video.naturalWidth, height / video.naturalHeight);
        const w = fit * video.naturalWidth, h = fit * video.naturalHeight;
        for (const [side, hand] of Object.entries(measured || {})) {
          const outlines = hand.imageTagsByEye?.[activeCamera] || [];
          for (const corners of outlines) {
            const pixels = corners.map(([u,v]) => [(width-w)/2 + u*w, (height-h)/2 + v*h]);
            ctx.beginPath();
            ctx.moveTo(...pixels[0]);
            for (const p of pixels.slice(1)) ctx.lineTo(...p);
            ctx.closePath();
            stroke(handColors[side], 2);
            ctx.fillStyle = handColors[side];
            ctx.fillText(side === 'left' ? '左手标定块' : '右手标定块', pixels[0][0], pixels[0][1]-4);
          }
        }
      }
      for (const [side, hand] of Object.entries(hands)) drawEgoHand(side, hand);
      return;
    }
    const freshEdit = wristEdit && now - wristEdit.received < 620 ? wristEdit : null;
    const gridKey = [width, height, table, yaw, pitch, distance, ...lookAt].join('|');
    if (gridCache?.key !== gridKey) {
      const minor = new Path2D(), major = new Path2D();
      const grid = table ? (x, y) => [x, y, 0] : (x, y) => [x, 0, y];
      const segment = (path, a, b) => {
        const p = project(a), q = project(b);
        if (p && q) {
          path.moveTo(...p);
          path.lineTo(...q);
        }
      };
      for (let i = -11; i <= 11; i++) {
        const t = i * .05, path = i % 5 === 0 ? major : minor;
        segment(path, grid(t, -.55), grid(t, .55));
        segment(path, grid(-.55, t), grid(.55, t));
      }
      gridCache = {key: gridKey, minor, major};
    }
    ctx.lineWidth = 1;
    ctx.strokeStyle = '#253a4d';
    ctx.stroke(gridCache.minor);
    ctx.strokeStyle = '#344e63';
    ctx.stroke(gridCache.major);
    const shared = sharedTable();
    const head = shared ? headDisplay.sample(now) : null;
    const recordedRig = scene?.geometry?.frusta_world_m;
    const heldRig = !recordedRig && lastEgoRig && now - lastEgoRig.measured < 750 ? lastEgoRig.frusta : null;
    const displayedHead = head && ((!head.holding && !head.orientation_only) || !recordedRig) ? head : null;
    const assist = $('recordingWorldAssist');
    const assistText = displayedHead?.orientation_only ? 'IMU 朝向 · 位置保持'
      : displayedHead?.holding ? '保留上一目视位姿'
      : displayedHead?.imu_assisted ? '视觉 + IMU 朝向'
      : displayedHead && !recordedRig ? '头戴桌面板位姿预览' : heldRig ? '头戴位姿短时保持' : '';
    assist.hidden = !assistText;
    report('recordingWorldAssist', assistText);
    const tableAvailable = table && (scene?.exo?.calibrated ||
      Object.values(scene?.exoMono || {}).some(view => view.calibrated));
    if (!scene?.anchor && !tableAvailable) return;
    arrows([0,0,0], [[1,0,0],[0,1,0],[0,0,1]], .11);
    label([0,0,0], table ? '桌面原点' : 'CAM0 锚点', '#d0e2ed', [-65, 20]);
    if (table) {
      const s = config.square_mm/1000;
      const board = [[0,0,0],[8*s,0,0],[8*s,-5*s,0],[0,-5*s,0]];
      const points = board.map(project);
      ctx.beginPath();
      for (let i = 0; i < points.length; i++) segment(points, i, (i + 1) % points.length);
      stroke('#82d4c6', 2);
    }
    const rig = displayedHead?.frusta_world_m || recordedRig || heldRig;
    if (rig) {
      ctx.globalAlpha = displayedHead?.opacity ?? (heldRig ? .55 : 1);
      rig.forEach((v,i) => {
        const color = displayedHead?.orientation_only ? '#f6c47e' : i ? '#bda9fc' : '#69d9ef';
        frustum(v, 'CAM' + i, color, i ? [12, 12] : [6,-12]);
      });
      line(rig[0][0], rig[1][0], displayedHead?.orientation_only ? '#f6c47e' : '#a8d4de', 2);
      ctx.globalAlpha = 1;
    }
    const exo = scene.exo;
    if (exo?.T_world_from_camera && table) {
      const t = exo.T_world_from_camera;
      const points = [[0,0,0],[-.05,-.035,.075],[.05,-.035,.075],[.05,.035,.075],[-.05,.035,.075]];
      frustum(points.map(v => transform(t, v)), exo.role.toUpperCase(), '#f7b870');
    }
    for (const view of Object.values(scene.exoMono || {})) {
      if (!view.calibrated || !view.T_world_from_camera || !table) continue;
      const points = [[0,0,0],[-.05,-.035,.075],[.05,-.035,.075],[.05,.035,.075],[-.05,.035,.075]];
      frustum(points.map(v => transform(view.T_world_from_camera, v)), roleLabel(view.role), '#f7b870');
    }
    const liveHand = shared ? worldDisplay.sample(now) : null;
    const anchor = scene.anchor?.device_ns || scene.anchor?.exo_anchor_id;
    const edit = freshEdit?.edited && freshEdit.origin === config.origin && freshEdit.anchor === anchor &&
      scene.status === 'located' ? freshEdit : null;
    const monoShown = new Set();
    for (const [side, hand] of Object.entries(monoFallbacks)) {
      if (!table || side === edit?.side || scene.hands?.[side]?.wrist ||
          (liveHand && !liveHand.holding && side === legacy?.config?.hand_side)) continue;
      monoShown.add(side);
      const points = liveHandPoints(side, hand.wrist) || hand.skeleton?.points;
      if (points) drawHand(points, '#f7b870');
      arrows(hand.wrist.origin, hand.wrist.axes, .045);
      label(hand.wrist.origin, roleLabel(hand.role) + (side === 'left' ? ' · 左腕' : ' · 右腕'), '#f7b870');
    }
    for (const [side, hand] of Object.entries(hands)) {
      if (side === edit?.side || monoShown.has(side) ||
          (liveHand && (!liveHand.holding || !hand.skeleton) && side === legacy.config.hand_side)) continue;
      drawEgoHand(side, hand);
    }
    const measuredEgoHand = scene.hands?.[legacy?.config?.hand_side]?.skeleton;
    const showExoHand = !monoShown.has(legacy?.config?.hand_side) && (!edit || legacy?.config?.hand_side !== edit.side);
    const shown = showExoHand && liveHand && (!liveHand.holding || !measuredEgoHand) ? liveHand : null;
    if (shown) {
      const points = new Map(shown.names.map((name, i) => [name, shown.positions_world_m[i]]));
      ctx.globalAlpha = shown.opacity;
      fingerNames.forEach((name, i) => {
        const joints = ['metacarpal', 'proximal', ...(i ? ['intermediate'] : []), 'distal', 'tip'];
        const finger = ['wrist', ...joints.map(j => name + '_' + j)];
        finger.slice(1).forEach((joint, j) => {
          const a = points.get(finger[j]), b = points.get(joint);
          if (a && b) line(a, b, fingerColors[i], 3.5);
        });
      });
      for (const p of points.values()) {
        const point = project(p);
        if (!point) continue;
        ctx.beginPath();
        ctx.arc(...point, 2, 0, Math.PI*2);
        ctx.fillStyle = '#f4f7fa';
        ctx.fill();
      }
      if (points.has('wrist')) {
        const side = legacy.config.hand_side === 'left' ? '左腕' : '右腕';
        const marker = shown.holding ? ' · 短时保持' : shown.mount_quality === 'rough_preview' ? ' · 粗量安装' : '';
        label(points.get('wrist'), side + marker, '#f6cc88');
      }
    } else if (exo?.hand && exo.hand.side !== edit?.side && !monoShown.has(exo.hand.side) &&
               !scene.hands?.[exo.hand.side]?.skeleton && table) {
      const points = exo.hand.skeleton.positions_world_m;
      drawHand(points, '#f7b870');
      label(points[0], exo.hand.mount_quality === 'rough_preview' ? 'EXO 腕部 · 粗量' : 'EXO 腕部', '#f7b870');
    }
    let block = shown?.block_vertices;
    if (!block && shared && legacy.tracking_fresh && now - lastLegacy + legacy.frame_age_ms < legacy.config.max_frame_age_ms) {
      const t = legacy.T_world_from_block;
      if (t && legacy.config.marker_frame === 'block_local') {
        block = [];
        for (const x of [0, .045]) for (const y of [-.03, .03]) for (const z of [-.03, .03]) {
          block.push(transform(t, [x, y, z]));
        }
        ctx.globalAlpha = 1;
      }
    }
    if (block) {
      block.forEach((a, i) => block.slice(i+1).forEach((b, j) => {
        if ([1, 2, 4].includes(i ^ (i+j+1))) line(a, b, '#e6bb70', 2);
      }));
      label(block[7], '手背标定块', '#e6bb70');
    }
    ctx.globalAlpha = 1;
    if (edit) drawEdit(edit.saved, edit.edited, edit.dirty);
  }

  square.addEventListener('input', updateControls);
  $('recordingWorldSquareControl').onsubmit = async event => {
    event.preventDefault();
    if (saveSquare.disabled) return;
    revision++;
    const millimeters = square.valueAsNumber;
    changing = post('/api/exo/station', {square_mm: millimeters})
      .then(() => api('/api/recording-world/state'));
    updateControls();
    try {
      accept(await changing);
      settingsMessage('已保存格长 ' + config.square_mm + ' mm');
      window.refreshIntakeExo?.();
    } catch (error) {
      settingsMessage(error.message, true);
    } finally {
      changing = null;
      updateControls();
    }
  };
  primary.onchange = () => setCameraView(cameraView);
  cameraOverlay.onchange = () => {
    setCameraView(cameraView);
    refresh();
  };
  overview.onclick = () => {
    setCameraView(!cameraView);
    if (!cameraView) fit();
    refresh();
  };
  document.addEventListener('visibilitychange', refresh);
  canvas.addEventListener('pointerdown', event => {
    if (cameraView) return;
    dragging = [event.clientX, event.clientY];
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove', event => {
    if (!dragging) return;
    camera.yaw += (event.clientX - dragging[0]) * .008;
    camera.pitch = Math.min(1.48, Math.max(-1.48, camera.pitch + (event.clientY - dragging[1]) * .008));
    dragging = [event.clientX, event.clientY];
    queueDraw();
  });
  for (const event of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    canvas.addEventListener(event, () => { dragging = null; });
  }
  canvas.addEventListener('wheel', event => {
    if (cameraView) return;
    event.preventDefault();
    camera.distance = Math.min(8, Math.max(.23, camera.distance * (event.deltaY > 0 ? 1.12 : .89)));
    queueDraw();
  }, {passive:false});
  canvas.addEventListener('dblclick', () => { if (!cameraView) fit(); });
  let layoutWidth = 0;
  new ResizeObserver(([entry]) => {
    if (entry.contentRect.width !== layoutWidth) {
      layoutWidth = entry.contentRect.width;
      fit();
    } else queueDraw();
  }).observe(canvas);

  window.recordingWorld = {
    refresh,
    setWristEdit(value) {
      wristEdit = value && {...value, received:performance.now()};
      queueDraw();
    },
    updateGloveJoints(joints) {
      const changed = ['left', 'right'].some(side => joints[side]?.sample !== gloveJoints[side]?.sample);
      if (!changed) return;
      gloveJoints = joints;
      const now = performance.now();
      noteUpdate('左手套骨架', joints.left?.sample, now);
      noteUpdate('右手套骨架', joints.right?.sample, now);
      const wrists = cameraView ? cameraWrists : worldWrists;
      if (!canvas.hidden && (Object.keys(wrists.last).length || !cameraView && Object.keys(scene?.exoHands || {}).length))
        queueDraw();
    },
    updateEyeLabels(eyes) {
      const next = [0, 1].map(index => 'CAM' + index + (eyes?.[index] === 'left' ? ' · 左目' :
        eyes?.[index] === 'right' ? ' · 右目' : ''));
      if (next.every((label, index) => label === eyeLabels[index])) return;
      eyeLabels = next;
      next.forEach((label, index) => {
        primary.options[index].textContent = label;
        report('recordingEye' + index, label);
      });
    },
    showOverview() {
      setCameraView(!scene?.anchor || waitingForWorld);
      if (!cameraView) fit();
      canvas.scrollIntoView({block:'start', behavior:'smooth'});
    },
    updateExoSources(sources, previewHz) {
      exoSources = sources;
      egoPreviewHz = previewHz || [];
      renderRates(performance.now());
      renderPreviews();
      renderMonoProfiles();
    },
    setRecording(active, starting) {
      recording = active; busy = starting;
      updateControls();
    },
    async startSettings() {
      if (changing) await changing;
      return {};
    }
  };
  async function refreshLoop() {
    const active = show();
    const interval = !active ? 250 : !cameraView ? 1000 / 30 : cameraOverlay.checked ? 50 : 200;
    const started = performance.now();
    try {
      await refresh();
    } finally {
      setTimeout(refreshLoop, Math.max(0, interval - (performance.now() - started)));
    }
  }
  refreshLoop();
})();
