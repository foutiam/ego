/* Verify tag visibility and edit a versioned wrist profile on live Ego exposures. */
(() => {
  'use strict';
  const panel = $('liveWristPanel');
  const profile = $('liveWristProfile'), marker = $('liveWristMarker');
  const fields = $('liveWristFields'), inputs = [...fields.querySelectorAll('input')];
  const save = $('liveWristSave'), reset = $('liveWristReset');
  const status = $('liveWristStatus'), previewStatus = $('liveWristPreviewStatus');
  const canvas = $('liveWristOverlay'), ctx = canvas.getContext('2d');
  const mountStart = $('liveWristMountStart'), mountHint = $('liveWristMountHint');
  const manualStart = $('liveWristManualStart'), manualStatus = $('liveWristManualStatus');
  const manualCanvas = $('liveWristManualPreview'), manualFields = $('liveWristManualFields');
  const offsets = [...manualFields.querySelectorAll('input')], flip = $('liveWristManualFlip');
  const hand = $('liveWristHand'), standardSave = $('liveWristStandardSave');
  const advanced = $('liveWristAdvanced'), standardDrafts = new Map();
  let manualRun = null;
  const tagRows = $('liveWristTagRows'), pairRows = $('liveWristPairRows');
  const add = $('liveWristAdd'), addForm = $('liveWristAddForm');
  const addId = $('liveWristAddId'), addSize = $('liveWristAddSize');
  const alignFrame = $('liveWristAlignFrame'), alignStatus = $('liveWristAlignStatus');
  const alignBlocker = $('liveWristAlignBlocker'), retryProfile = $('liveWristRetryProfile');
  const graphPanel = $('liveWristGraph'), graphRows = $('liveWristGraphRows');
  const chains = [[0,1,2,3,4],[0,5,6,7,8,9],[0,10,11,12,13,14],[0,15,16,17,18,19],[0,20,21,22,23,24]];
  const drafts = new Map(), seen = new Set(), compared = new Map();
  const fitExposures = new Set();
  const states = {
    stereo:['双目','ok'], monocular:['单目','warn'], stereo_rejected:['双目拟合失败','bad'],
    duplicate:['重复 ID','bad'], no_pose:['已读码，位姿未知','warn'], no_tag:['未见',''], undeclared:['未登记','warn']
  };
  let active = null, base = null, recording = false, busy = false, preferredProfile = null;
  let previewing = false, previewVersion = 0, previewTimer, latest = null, generation = null;
  let evidenceKey = '', alignmentRun = null, graphOptions = null, profileLoadFailed = false;
  let mountEdit = null, mountTimer, previewStarted = -Infinity, positionRun = null;
  let paintRequest = 0;
  const running = () => Boolean(positionRun || alignmentRun && !alignmentRun.ending);

  const request = (action, params = {}) => post('/api/handpose/wrist-assist', {action, ...params});
  const dirty = () => drafts.get(profile.value);
  const changes = () => [...(dirty()?.values() || [])];
  const savedRow = id => base?.markers.find(row => row.idx === id);
  const selected = () => marker.value === '' ? null : dirty()?.get(Number(marker.value)) || savedRow(Number(marker.value));
  const visible = () => panel.open && !$('calibWrist').hidden && !$('calib').hidden && !document.hidden;
  const numbers = value => [...value.offsetMm, ...value.rotationDeg, value.sizeMm];
  const rounded = value => Number(value.toFixed(3));
  const setStatus = (element, text) => { if (element.textContent !== text) element.textContent = text; };

  function rows() {
    const byId = new Map((base?.markers || []).map(row => [row.idx, row]));
    for (const row of changes()) byId.set(row.idx, row);
    return [...byId.values()].sort((a,b) => a.idx - b.idx);
  }

  function render() {
    const locked = recording || busy || !base || Boolean(alignmentRun || manualRun);
    const row = selected();
    profile.disabled = recording || busy || Boolean(alignmentRun || positionRun || mountEdit || manualRun);
    marker.disabled = locked || !row;
    fields.disabled = locked || !row;
    const valid = (!row || inputs.every(input => input.validity.valid)) && !mountEdit;
    save.disabled = locked || !valid || !dirty()?.size;
    reset.disabled = locked || Boolean(mountEdit) || !dirty()?.size;
    add.disabled = locked || Boolean(positionRun || mountEdit);
    for (const control of addForm.elements) control.disabled = add.disabled;
    let blocker = '';
    if (!alignmentRun && !positionRun && !manualRun) {
      if (recording) blocker = '停止录制后可开始校正。';
      else if (busy) blocker = '正在读取标定档案…';
      else if (profileLoadFailed) blocker = '标定档案未能载入。';
      else if (!base) blocker = '请选择标定档案。';
      else if (!graphOptions) blocker = '本地校正服务尚未加载新版，请在服务更新后刷新页面。';
      else if (!row) blocker = '添加标签后可开始校正。';
      else if (rows().length < 2) blocker = '校正标签关系至少需要两枚标签。';
      else if (mountEdit) blocker = '正在同步整组安装参数…';
      else if (!valid) blocker = '请检查当前标签的安装参数。';
    }
    alignFrame.disabled = Boolean(manualRun || positionRun || blocker || alignmentRun?.ending);
    hand.disabled = recording || busy || Boolean(positionRun || alignmentRun || mountEdit);
    manualStart.disabled = hand.disabled;
    manualFields.disabled = hand.disabled || !manualRun || !standardDrafts.has(hand.value);
    standardSave.disabled = hand.disabled || !standardDrafts.has(hand.value) ||
      offsets.some(input => !Number.isFinite(input.valueAsNumber) || Math.abs(input.valueAsNumber) > 500);
    setStatus(manualStart, manualRun ? '结束预览' : '开始手动标定');
    mountStart.disabled = Boolean(manualRun || alignmentRun || recording || busy || !row || !base || profileLoadFailed || !graphOptions ||
      !positionRun && !valid);
    mountHint.hidden = !positionRun;
    setStatus(mountStart, positionRun ? '结束校正安装位置' : '开始校正安装位置');
    setStatus(alignFrame, alignmentRun?.ending ? '完成核验中…' : alignmentRun ? '结束校正标签关系' : '开始校正标签关系');
    alignBlocker.hidden = !blocker;
    setStatus(alignBlocker, blocker);
    retryProfile.hidden = recording || busy || !profileLoadFailed;
    if (locked !== (tagRows.dataset.locked === 'true')) {
      tagRows.dataset.locked = String(locked);
      for (const button of tagRows.querySelectorAll('button')) button.disabled = locked;
    }
  }

  function invalidateFrame(erase = true) {
    previewVersion++;
    latest = null;
    if (erase) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      canvas.hidden = true;
    }
    $('liveWristPoseLegend').hidden = true;
    window.recordingWorld?.setWristEdit(null);
    renderEvidence();
  }

  function setSelectors(preferred = marker.value) {
    const list = rows();
    marker.replaceChildren(...list.map(row => new Option('ID ' + row.idx, row.idx)));
    if (list.some(row => String(row.idx) === preferred)) marker.value = preferred;

  }

  function fillInputs() {
    const row = selected();
    inputs.forEach((input, i) => { input.value = row ? rounded(numbers(row)[i]) : ''; });
    if (positionRun) positionRun.after = null;
    invalidateFrame(!positionRun);
    render();
    schedulePreview(0);
  }

  function setAddForm(open, idx = '') {
    addForm.hidden = !open;
    add.setAttribute('aria-expanded', String(open));
    if (open) {
      addId.value = idx;
      addSize.value = '';
      (idx === '' ? addId : addSize).focus();
    }
  }

  async function readProfile(action, params) {
    try {
      const value = await request(action, params);
      profileLoadFailed = false;
      return value;
    } catch (error) {
      profileLoadFailed = true;
      throw error;
    }
  }

  async function loadMarkers(preferredMarker = '') {
    mountEdit = null;
    clearTimeout(mountTimer);
    const data = await readProfile('markers', {profile_id:profile.value});
    base = data;
    generation = null;
    seen.clear();
    compared.clear();
    fitExposures.clear();
    clearGraph();
    setAddForm(false);
    setSelectors(preferredMarker);
    fillInputs();
    setStatus(previewStatus, '点击开始校正后显示实时画面');
    setStatus(status, dirty()?.size ? '有未保存的调整' : '');
  }

  async function loadProfiles(preferredMarker) {
    const requested = preferredProfile;
    preferredProfile = null;
    const setup = await readProfile('setup');
    active = setup.active;
    graphOptions = setup.graph;
    addId.max = setup.maxTagId;
    profile.replaceChildren(...setup.profiles.map(row =>
      new Option(row.label + (row.id === active ? ' · 在用' : ''), row.id)),
      new Option('新建左手档案', '@left'), new Option('新建右手档案', '@right'));
    const wanted = preferredProfile ?? requested ?? active;
    preferredProfile = null;
    if (Array.from(profile.options).some(option => option.value === wanted)) profile.value = wanted;
    await loadMarkers(preferredMarker);
  }

  async function work(action) {
    if (busy || recording) return;
    busy = true;
    render();
    try { await action(); }
    catch (error) { setStatus(status, error.message); }
    finally {
      busy = false;
      render();
      schedulePreview(0);
      if (preferredProfile !== null && visible() && !recording) work(loadProfiles);
    }
  }

  function storeEdit(value) {
    const original = savedRow(value.idx);
    const edits = dirty() || new Map();
    if (original && numbers(value).every((entry,i) => entry === numbers(original)[i])) edits.delete(value.idx);
    else edits.set(value.idx, value);
    drafts.set(profile.value, edits);
  }

  function updateOffsets() {
    const row = selected();
    if (!row) return;
    clearTimeout(mountTimer);
    mountEdit = null;
    if (!inputs.every(input => input.validity.valid)) {
      setStatus(status, '请检查安装参数');
      render();
      return;
    }
    const baseline = numbers(row);
    const next = inputs.map((input, i) => input.valueAsNumber === rounded(baseline[i]) ? baseline[i] : input.valueAsNumber);
    const value = {idx:row.idx, offsetMm:next.slice(0,3), rotationDeg:next.slice(3,6), sizeMm:next[6]};
    const pending = {profile:profile.value, value, resized:value.sizeMm !== row.sizeMm};
    mountEdit = pending;
    render();
    mountTimer = setTimeout(async () => {
      try {
        const result = await request('reanchor', {profile_id:pending.profile, edits:changes(), value});
        if (mountEdit !== pending) return;
        for (const item of result.edits) storeEdit(item);
        if (pending.resized) {
          compared.clear();
          clearGraph();
        }
        if (positionRun) {
          // Reproject even if the current camera exposure has not changed.
          positionRun.after = null;
          invalidateFrame(false);
          schedulePreview(0);
        } else if (pending.resized) invalidateFrame();
        setStatus(status, pending.resized ? '已更新此标签边长。重新校正可核验标签关系。' :
          dirty()?.size ? '已同步整组安装参数，待保存。' : '');
      } catch (error) {
        if (mountEdit !== pending) return;
        fillInputs();
        setStatus(status, error.message);
      } finally {
        if (mountEdit === pending) {
          mountEdit = null;
          render();
        }
      }
    }, 65);
  }

  function checkCell(row, text, tone) {
    const node = row.insertCell();
    node.textContent = text;
    if (tone) node.dataset.tone = tone;
    return node;
  }

  function tagButton(hit) {
    const control = document.createElement('button');
    control.type = 'button';
    control.className = 'small quiet';
    control.textContent = 'ID ' + hit.idx + (hit.declared ? '' : ' · 登记');
    control.disabled = recording || busy || !base || Boolean(alignmentRun || manualRun);
    control.onclick = () => {
      if (hit.declared) {
        if (String(hit.idx) !== marker.value) pickMarker(String(hit.idx));
      } else setAddForm(true, hit.idx);
    };
    return control;
  }

  function errorText(error) {
    return error ? error.mm.toFixed(1) + ' mm / ' + error.deg.toFixed(1) + '°' : '—';
  }

  function renderEvidence() {
    const list = rows();
    const hits = new Map((latest?.markers || []).map(hit => [hit.idx,hit]));
    for (const row of list) if (!hits.has(row.idx)) hits.set(row.idx, {idx:row.idx, declared:true});
    const pairs = new Map([...compared].map(([key, pair]) => [key, {...pair, current:false}]));
    for (const pair of latest?.pairs || []) {
      const key = pair.a + '/' + pair.b;
      if (pair.edited?.stereo || !pairs.has(key)) pairs.set(key, {...pair, current:true});
    }
    const comparisons = [...pairs.values()].sort((a,b) => a.a - b.a || a.b - b.b);
    const count = list.filter(row => seen.has(row.idx)).length;
    setStatus($('liveWristCoverage'), count + ' / ' + list.length + ' 已读到');
    setStatus($('liveWristPairCoverage'), compared.size ? '本轮已核对 ' + compared.size + ' 对' : '');
    const key = JSON.stringify([Array.from(hits),
      comparisons.map(pair => [pair.a, pair.b, errorText(pair.saved), errorText(pair.edited),
        pair.edited?.stereo, pair.edited?.agrees, pair.fittingFrame, pair.current]),
      marker.value, [...seen], latest?.paired]);
    if (key === evidenceKey) return;
    evidenceKey = key;
    tagRows.replaceChildren();
    pairRows.replaceChildren();
    for (const hit of [...hits.values()].sort((a,b) => Number(b.declared) - Number(a.declared) || a.idx - b.idx)) {
      const tr = tagRows.insertRow();
      tr.dataset.selected = String(hit.declared && String(hit.idx) === marker.value);
      checkCell(tr, '').append(tagButton(hit));
      checkCell(tr, !latest ? '—' : hit.eyes?.[0] ? '✓' : '·', hit.eyes?.[0] ? 'ok' : '');
      checkCell(tr, !latest?.paired ? '—' : hit.eyes?.[1] ? '✓' : '·', hit.eyes?.[1] ? 'ok' : '');
      const [text,tone] = states[hit.status] || ['—',''];
      checkCell(tr, text, tone);
      checkCell(tr, seen.has(hit.idx) ? '✓' : '—', seen.has(hit.idx) ? 'ok' : '');
    }
    for (const pair of comparisons) {
      const tr = pairRows.insertRow();
      const result = pair.edited;
      checkCell(tr, pair.a + ' / ' + pair.b);
      checkCell(tr, errorText(pair.saved));
      checkCell(tr, errorText(result));
      if (pair.fittingFrame) {
        checkCell(tr, '同帧拟合', 'warn');
      } else {
        checkCell(tr, !result?.stereo ? '仅供参考' : result.agrees ? '相符' : '有偏差',
          !result?.stereo ? 'warn' : result.agrees ? 'ok' : 'bad');
      }
      checkCell(tr, pair.current ? '当前帧' : '本轮前帧');
    }
    $('liveWristPairTable').hidden = !comparisons.length;
    $('liveWristPairEmpty').hidden = Boolean(comparisons.length);
  }

  function drawLine(a, b, ctx) {
    if (!a || !b) return;
    ctx.moveTo(...a);
    ctx.lineTo(...b);
  }

  function drawPose(pose, color, ghost, ctx = canvas.getContext('2d')) {
    if (!pose?.axes[0]) return;
    ctx.globalAlpha = ghost ? .72 : 1;
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = ghost ? 2 : 3;
    ctx.setLineDash(ghost ? [5, 4] : []);
    if (pose.points) {
      ctx.beginPath();
      for (const chain of chains) {
        for (let i = 1; i < chain.length; i++) drawLine(pose.points[chain[i-1]], pose.points[chain[i]], ctx);
      }
      ctx.stroke();
    }
    for (let i = 1; i < pose.axes.length; i++) {
      const tip = pose.axes[i];
      if (!tip) continue;
      const axisColor = ghost ? color : ['#ff9889', '#82e1a9', '#96c6ff'][i-1];
      ctx.strokeStyle = ctx.fillStyle = axisColor;
      ctx.beginPath();
      drawLine(pose.axes[0], tip, ctx);
      ctx.stroke();
      ctx.font = '13px system-ui';
      ctx.fillText('XYZ'[i-1], tip[0] + 4, tip[1] - 3);
    }
    ctx.setLineDash([]);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(...pose.axes[0], 5, 0, Math.PI*2);
    ctx.fill();
    ctx.globalAlpha = 1;
  }

  function drawTags(value) {
    const statesById = new Map(value.markers.map(row => [row.idx,row]));
    ctx.font = '14px system-ui';
    for (const tag of value.detections) {
      const hit = statesById.get(tag.idx);
      const x = tag.corners[0][0], y = tag.corners[0][1];
      const color = hit?.status === 'duplicate' ? '#ff9889' : hit?.declared ? '#a2dcff' : '#ffd185';
      ctx.strokeStyle = ctx.fillStyle = color;
      ctx.lineWidth = String(tag.idx) === marker.value ? 3 : 1.5;
      ctx.beginPath();
      tag.corners.forEach(([a,b],i) => { if (i) ctx.lineTo(a,b); else ctx.moveTo(a,b); });
      ctx.closePath();
      ctx.stroke();
      ctx.fillText('ID ' + tag.idx, x, Math.max(y - 5, 15));
    }
  }

  const exposureKey = value => value.cameraGeneration + '/' + value.deviceNs;

  function receiveEvidence(value) {
    if (generation !== null && generation !== value.cameraGeneration) {
      seen.clear();
      compared.clear();
      fitExposures.clear();
    }
    generation = value.cameraGeneration;
    const exposure = exposureKey(value);
    if (fitExposures.has(exposure)) {
      value.pairs = value.pairs.map(pair => ({...pair, fittingFrame:Boolean(pair.edited?.stereo)}));
    }
    for (const row of value.markers) {
      if (row.status !== 'duplicate' && row.eyes.some(Boolean)) seen.add(row.idx);
    }
    for (const pair of value.pairs) {
      if (pair.edited?.stereo && !pair.fittingFrame) compared.set(pair.a + '/' + pair.b, pair);
    }
    latest = value;
    $('liveWristPairThreshold').title =
      '腕部位置差 ≤ ' + value.thresholds.mm + ' mm，角度差 ≤ ' + value.thresholds.deg + '°。';
    renderEvidence();
  }

  function showFrame(value, version, changed) {
    const imageRequest = ++paintRequest;
    const view = new Image();
    view.onload = () => {
      if (imageRequest !== paintRequest || version !== previewVersion || !visible() || recording || !running()) return;
      const [width, height] = value.size;
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
        canvas.style.setProperty('--wrist-preview-ratio', width + ' / ' + height);
      }
      ctx.drawImage(view, 0, 0);
      drawTags(value);
      if (changed) drawPose(value.saved, '#eef3fa', true);
      drawPose(value.edited, '#78e2cb', false);
      canvas.hidden = false;
      $('liveWristPoseLegend').hidden = !changed || !value.saved || !value.edited;
      window.recordingWorld?.setWristEdit(value.edited?.world ? {
        side:value.side, origin:value.origin, anchor:value.anchor,
        saved:value.saved?.world, edited:value.edited.world, dirty:changed
      } : null);
    };
    view.src = 'data:image/jpeg;base64,' + value.image;
  }

  function ready() {
    return base && visible() && !recording && !busy;
  }

  function schedulePreview(delay = Math.max(0, (positionRun ? 85 : 100) - (performance.now() - previewStarted))) {
    clearTimeout(previewTimer);
    if (running() && ready()) previewTimer = setTimeout(preview, delay);
  }

  const pairKey = (a, b) => a + '/' + b;
  const ids = values => [...values].map(id => 'ID ' + id).join('、');
  const hasSolution = report => ['accepted','unchanged'].includes(report?.state);
  const readyRelation = edge => edge.fit.length >= graphOptions.fitMin && edge.holdout.length >= graphOptions.holdoutMin;

  function clearGraph() {
    graphPanel.hidden = true;
    setStatus(alignStatus, '');
  }

  function connectedLabels(run, edges) {
    const linked = new Set([run.referenceId]);
    let previous = 0;
    while (linked.size !== previous) {
      previous = linked.size;
      for (const {a,b} of edges) {
        if (linked.has(a)) linked.add(b);
        if (linked.has(b)) linked.add(a);
      }
    }
    return linked;
  }

  function renderGraph(run, notice = '') {
    const observed = run.edges.filter(edge => edge.fit.length || edge.holdout.length);
    const ready = run.edges.filter(readyRelation);
    const linked = connectedLabels(run, observed);
    const verified = connectedLabels(run, ready);
    graphPanel.hidden = false;
    setStatus($('liveWristGraphCoverage'), '已采到 ' + observed.length + ' / ' + run.edges.length +
      ' 对 · 可拟合核验 ' + ready.length + ' 对');
    setStatus(alignStatus, '参考 ID ' + run.referenceId + ' · 已连通 ' + linked.size + ' / ' + run.tags.length +
      ' · 样本齐备连通 ' + verified.size + ' / ' + run.tags.length);
    const bad = run.result?.pairs?.filter(row => !row.passed) || [];
    const outside = run.tags.filter(id => !linked.has(id));
    let hint = notice;
    if (!hint && run.fitting) hint = '正在联合拟合及核验留出姿态';
    if (!hint && bad.length) {
      hint = '核验超限 · ' + bad.map(row => pairKey(row.a,row.b)).join('、') + '。请检查标签边长或安装是否松动。';
    }
    if (!hint && hasSolution(run.result)) hint = '整组已通过核验，可结束校正或继续补采其他标签对。';
    if (!hint && linked.size > 1 && outside.length)
      hint = '让 ' + ids(outside) + ' 中的任一枚与已连通标签同时进入双目画面。';
    if (!hint) hint = '让双目同时看清任意两枚标签，缓慢换角度或距离。';
    setStatus($('liveWristGraphHint'), hint);
    const results = new Map((run.result?.pairs || []).map(row => [pairKey(row.a,row.b),row]));
    const geometry = new Map((hasSolution(run.result) ? run.result.pairGeometry || [] : [])
      .map(row => [pairKey(row.a,row.b),row]));
    graphRows.replaceChildren();
    for (const edge of run.edges) {
      const row = graphRows.insertRow();
      const pair = pairKey(edge.a,edge.b);
      const result = results.get(pair);
      const mount = geometry.get(pair);
      checkCell(row, edge.a + ' / ' + edge.b);
      checkCell(row, edge.fit.length + ' / ' + graphOptions.fitMin, edge.fit.length >= graphOptions.fitMin ? 'ok' : '');
      checkCell(row, edge.holdout.length + ' / ' + graphOptions.holdoutMin, readyRelation(edge) ? 'ok' : '');
      const cell = checkCell(row, result ? errorText(result.before) + ' → ' + errorText(result.after) :
        mount ? '由相邻标签推得 · 待同框核验' : '—', result ? result.passed ? 'ok' : 'bad' : '');
      if (result) cell.title = '最大误差 ' + result.after.maxMm.toFixed(1) + ' mm / ' + result.after.maxDeg.toFixed(1) + '°';
      if (mount) {
        const details = '相对位移 ' + mount.translationMm.map(value => value.toFixed(1)).join(' / ') +
          ' mm，旋转 ' + mount.rotationDeg.toFixed(1) + '°';
        cell.title = [cell.title, details].filter(Boolean).join(' · ');
      }
    }
  }

  function distinctPose(pose, previous) {
    const shiftMm = Math.hypot(...pose.translationM.map((value,i) => value - previous.translationM[i])) * 1000;
    if (shiftMm >= graphOptions.poseMm) return true;
    const trace = pose.rotation.reduce((total,row,i) => total +
      row.reduce((sum,value,j) => sum + value * previous.rotation[i][j], 0), 0);
    const angle = Math.acos(Math.max(-1, Math.min(1, (trace - 1) / 2))) * 180 / Math.PI;
    return angle >= graphOptions.poseDeg;
  }

  function collectRelations(run, data) {
    const markers = data.graphMarkers;
    if (!markers) return false;
    const eligible = run.edges.filter(({a,b,fit,holdout}) => markers[a] && markers[b] &&
      [...fit, ...holdout].every(sample => distinctPose(markers[a], sample.aPose)));
    const needFit = eligible.filter(edge => edge.fit.length < graphOptions.fitMin);
    const needHoldout = eligible.filter(edge => edge.fit.length >= graphOptions.fitMin &&
      edge.holdout.length < graphOptions.holdoutMin);
    // An exposure has one role for the entire graph. Prioritize a first
    // connection, then alternate when visible pairs still need both roles.
    const firstConnection = needFit.some(edge => edge.fit.length === 0);
    const fitting = firstConnection || (needFit.length > 0 && (!needHoldout.length || run.lastRole === 'holdout'));
    const role = fitting || !needHoldout.length ? 'fit' : 'holdout';
    const targets = role === 'fit' ? eligible.filter(edge => edge.fit.length < graphOptions.fitMax) : needHoldout;
    if (!targets.length) return false;
    for (const edge of targets) {
      edge[role].push({...data.cursor, aPose:markers[edge.a], bPose:markers[edge.b]});
    }
    run.lastRole = role;
    if (role === 'fit') fitExposures.add(exposureKey(data));
    return true;
  }

  function stopAlignment(reason = '已结束校正') {
    if (!alignmentRun) return;
    const run = alignmentRun;
    alignmentRun = null;
    clearTimeout(previewTimer);
    previewVersion++;
    window.recordingWorld?.setWristEdit(null);
    previewWithCalibration('核验已停止', run.cameraCalibration);
    renderGraph(run, reason);
    render();
  }

  function finishAlignment(run) {
    if (!hasSolution(run.result)) {
      stopAlignment('尚未通过整组核验，保留原安装参数。');
      return;
    }
    for (const row of run.result.suggestions) storeEdit(row);
    const row = selected();
    inputs.forEach((input, i) => { input.value = rounded(numbers(row)[i]); });
    stopAlignment(run.result.state === 'accepted' ? '核验通过，已更新整组安装草稿。' :
      '现有安装参数已通过核验。');
  }

  async function fitGraph(run) {
    if (alignmentRun !== run || run.fitting) return;
    const relations = run.edges.filter(readyRelation);
    const key = relations.map(row => pairKey(row.a,row.b) + ':' + row.fit.length).join(',');
    const connected = connectedLabels(run, relations).size === run.tags.length;
    const finalFit = run.ending && !run.finalFit;
    if (!connected || (key === run.fitKey && !finalFit)) {
      if (run.ending) finishAlignment(run);
      else renderGraph(run);
      return;
    }
    run.fitKey = key;
    run.finalFit = run.ending;
    run.fitting = true;
    renderGraph(run);
    try {
      const result = await request('fit_graph', {profile_id:profile.value, idx:run.referenceId, edits:changes(), relations});
      if (alignmentRun === run) {
        compared.clear();
        run.result = result;
      }
    } catch (error) {
      if (alignmentRun === run) {
        run.result = null;
        if (run.ending) stopAlignment(error.message);
        else setStatus(status, error.message);
      }
    } finally {
      run.fitting = false;
      if (alignmentRun === run) fitGraph(run);
    }
  }

  function acceptAlignment(run, data) {
    if (data.cursor) run.after = data.cursor;
    if (data.cameraCalibration) run.cameraCalibration = data.cameraCalibration;
    const state = data.alignment?.state;
    if (state === 'camera_changed' || state === 'calibration_changed') {
      run.result = null;
      stopAlignment((state === 'camera_changed' ? '相机已切换' : '双目标定档已切换') + '，请重新开始校正。');
      return;
    }
    if (collectRelations(run, data)) {
      if (run.fitting) renderGraph(run);
      else fitGraph(run);
    } else if (data.alignment?.state === 'waiting_camera') {
      setStatus(previewStatus, data.alignment.reason || '等待同步双目画面');
    }
  }

  function previewWithCalibration(message, calibration) {
    const source = calibration?.source === 'station_profile' ? '双目标定 v' + calibration.version :
      calibration?.source === 'factory_reported' ? '设备自报参数' : '';
    setStatus(previewStatus, source ? source + ' · ' + message : message);
  }

  async function preview() {
    if (!ready() || !running() || previewing) return;
    const version = previewVersion;
    const position = positionRun, relation = alignmentRun;
    const run = position || relation;
    const resultAtRequest = relation?.result;
    const edits = new Map(changes().map(row => [row.idx, row]));
    const proposal = hasSolution(resultAtRequest) ? resultAtRequest.suggestions : [];
    for (const row of proposal) edits.set(row.idx, row);
    previewing = true;
    previewStarted = performance.now();
    try {
      const params = {profile_id:profile.value, idx:position ? selected().idx : relation.referenceId,
        edits:[...edits.values()], after:run.after};
      let data;
      if (position) {
        const fullScan = previewStarted - position.lastScan >= 450;
        if (fullScan) position.lastScan = previewStarted;
        data = await request('position_frame', {...params, full_scan:fullScan});
      } else {
        data = await request('graph_frame', params);
      }
      if (version !== previewVersion || run.ending || run !== (positionRun || alignmentRun) || !visible() || recording) return;
      if (position) {
        if (['camera_changed', 'calibration_changed'].includes(data.alignment?.state)) {
          position.after = null;
          invalidateFrame();
          return;
        }
        if (data.cursor) position.after = data.cursor;
        if (data.edited) {
          const quality = data.status === 'stereo' ? '双目' : 'CAM0 单目';
          previewWithCalibration(quality + ' · 核验参考 ID ' + data.markerId, data.cameraCalibration);
        } else if (data.alignment?.state !== 'waiting_frame') {
          previewWithCalibration(data.alignment?.reason ||
            (data.lensReady === false ? 'CAM0 内参未就绪' : '让相机看清任一已登记标签'), data.cameraCalibration);
          if (data.alignment?.state === 'waiting_camera' && !canvas.hidden) invalidateFrame();
        }
      } else {
        acceptAlignment(run, data);
        if (alignmentRun !== relation || relation.result !== resultAtRequest) return;
        if (data.markers) {
          const state = !data.lensReady ? '相机内参未就绪' : !data.stereoReady ? '双目外参未就绪' :
            Object.keys(data.graphMarkers || {}).length + ' 枚通过双目拟合';
          previewWithCalibration(state, data.cameraCalibration);
        } else if (data.alignment?.state === 'waiting_frame') {
          previewWithCalibration('等待同步双目画面', data.cameraCalibration);
        }
      }
      if (data.markers) receiveEvidence(data);
      if (data.image) showFrame(data, version, edits.size > 0);
    } catch (error) {
      if (version === previewVersion && visible()) {
        if (position) setStatus(previewStatus, error.message);
        else stopAlignment(error.message);
      }
    } finally {
      previewing = false;
      schedulePreview();
    }
  }

  function stopPosition(message) {
    if (!positionRun) return;
    positionRun = null;
    previewVersion++;
    clearTimeout(previewTimer);
    window.recordingWorld?.setWristEdit(null);
    setStatus(previewStatus, message);
    render();
  }

  function stopLivePreview() {
    if (manualRun) stopManual('已结束手动预览');
    stopAlignment();
    stopPosition('已结束安装位置校正');
    clearTimeout(previewTimer);
    invalidateFrame();
    setStatus(previewStatus, '点击开始校正后显示实时画面');
  }

  panel.addEventListener('toggle', () => {
    if (!panel.open) stopLivePreview();
    else if (advanced.open && !recording) work(loadProfiles);
  });
  advanced.addEventListener('toggle', () => {
    if (advanced.open && !recording) work(loadProfiles);
    else {
      stopPosition('已结束安装位置校正');
      stopAlignment();
    }
  });
  document.addEventListener('visibilitychange', () => {
    if (!visible()) stopLivePreview();
    schedulePreview();
  });
  profile.onchange = () => {
    base = null;
    setStatus(status, '');
    work(() => loadMarkers());
  };
  function pickMarker(id) {
    if (mountEdit) {
      marker.value = String(mountEdit.value.idx);
      return;
    }
    setSelectors(id);
    fillInputs();
  }
  marker.onchange = () => pickMarker(marker.value);
  for (const input of inputs) input.addEventListener('input', updateOffsets);
  add.onclick = () => setAddForm(addForm.hidden);
  addForm.onsubmit = event => {
    event.preventDefault();
    const idx = addId.valueAsNumber;
    if (rows().some(row => row.idx === idx)) {
      setStatus(status, 'ID ' + idx + ' 已在此档案中');
      return;
    }
    storeEdit({idx, sizeMm:addSize.valueAsNumber, offsetMm:[0,0,0], rotationDeg:[0,0,0]});
    setAddForm(false);
    setSelectors(String(idx));
    fillInputs();
    setStatus(status, '已加入 ID ' + idx + '。可开始校正标签关系。');
  };
  reset.onclick = () => {
    drafts.delete(profile.value);
    compared.clear();
    fitExposures.clear();
    clearGraph();
    setSelectors();
    setStatus(status, '');
    fillInputs();
  };
  alignFrame.onclick = () => {
    if (alignmentRun) {
      const run = alignmentRun;
      if (run.ending) return;
      run.ending = true;
      clearTimeout(previewTimer);
      setStatus(previewStatus, '实时核验已停止');
      render();
      fitGraph(run);
      return;
    }
    const row = selected();
    if (positionRun || !row || !ready() || !graphOptions || mountEdit || inputs.some(input => !input.validity.valid)) return;
    const tags = rows().map(item => item.idx);
    if (tags.length < 2) return;
    const edges = tags.flatMap((a,i) => tags.slice(i+1).map(b => ({a,b,fit:[],holdout:[]})));
    alignmentRun = {referenceId:row.idx, tags, edges, after:null, fitKey:'', fitting:false, result:null};
    seen.clear();
    compared.clear();
    fitExposures.clear();
    invalidateFrame();
    setStatus(status, '');
    setStatus(previewStatus, '等待双目画面');
    renderGraph(alignmentRun);
    render();
    schedulePreview(0);
  };
  mountStart.onclick = () => {
    if (positionRun) {
      stopPosition('已结束安装位置校正');
      return;
    }
    if (!ready() || !selected() || alignmentRun || mountEdit) return;
    positionRun = {after:null, lastScan:-Infinity};
    invalidateFrame();
    setStatus(previewStatus, '等待实时核验');
    render();
    schedulePreview(0);
  };
  function stopManual(message) {
    clearTimeout(manualRun?.timer);
    manualRun = null;
    manualCanvas.hidden = true;
    setStatus(manualStatus, message);
    render();
  }

  function fillManual() {
    const draft = standardDrafts.get(hand.value);
    offsets.forEach((input, i) => { input.value = draft?.offsetMm[i] ?? ''; });
    flip.value = draft?.flip || 'none';
    render();
  }

  function manualChanged() {
    const draft = standardDrafts.get(hand.value);
    if (!draft || !manualRun) return;
    draft.offsetMm = offsets.map(input => input.value);
    draft.flip = flip.value;
    manualRun.revision++;
    manualRun.after = null;
    manualCanvas.hidden = true;
    render();
  }
  offsets.forEach(input => input.addEventListener('input', manualChanged));
  flip.onchange = manualChanged;

  async function manualPreview(run) {
    if (run !== manualRun) return;
    if (!visible() || recording) return stopManual('已结束手动预览');
    const revision = run.revision;
    try {
      if (offsets.some(input => !input.validity.valid)) {
        setStatus(manualStatus, '请填写有效的 X、Y、Z 平移（毫米）');
        return;
      }
      const fullScan = performance.now() - run.lastScan > 500;
      if (fullScan) run.lastScan = performance.now();
      const data = await request('manual_block_frame', {hand_side:run.side, after:run.after,
        offsetMm:offsets.map(input => input.valueAsNumber), flip:flip.value,
        baseRotationDeg:run.base.baseRotationDeg, full_scan:fullScan});
      if (run !== manualRun || run.revision !== revision) return;
      run.after = data.cursor || null;
      if (data.image) {
        const image = new Image();
        image.src = 'data:image/jpeg;base64,' + data.image;
        await image.decode();
        if (run !== manualRun || run.revision !== revision || !visible()) return;
        const [width, height] = data.size;
        if (manualCanvas.width !== width || manualCanvas.height !== height) {
          manualCanvas.width = width;
          manualCanvas.height = height;
        }
        const context = manualCanvas.getContext('2d');
        context.drawImage(image, 0, 0);
        drawPose(data.edited, '#78e2cb', false, context);
        manualCanvas.hidden = false;
        setStatus(manualStatus, data.edited?.points ? '青色为手套骨架。调整平移或翻转，使腕部和手指对齐。' :
          data.edited ? '已定位标定块，正在等待所选手套的同步骨架。' : data.hint || '请让相机看清所选手的标定块。');
      } else if (data.alignment?.state !== 'waiting_frame') {
        manualCanvas.hidden = true;
        setStatus(manualStatus, data.alignment?.reason || '等待新的标定画面');
      }
    } catch (error) {
      if (run === manualRun && revision === run.revision) {
        manualCanvas.hidden = true;
        setStatus(manualStatus, error.message);
      }
    } finally {
      if (run === manualRun) run.timer = setTimeout(() => manualPreview(run), 130);
    }
  }

  async function beginManual() {
    if (!visible() || hand.disabled) return;
    const side = hand.value;
    const run = {side, after:null, revision:0, lastScan:-Infinity};
    manualRun = run;
    render();
    setStatus(manualStatus, '正在载入这只手的安装位置…');
    try {
      const base = await request('manual_block_setup', {hand_side:side});
      if (manualRun !== run) return;
      if (!standardDrafts.has(side) || base.sha256 !== standardDrafts.get(side).base.sha256) {
        standardDrafts.set(side, {base, offsetMm:base.offsetMm, flip:'none'});
      }
      run.base = standardDrafts.get(side).base;
      fillManual();
      await manualPreview(run);
    } catch (error) {
      if (manualRun === run) stopManual(error.message);
    }
  }
  manualStart.onclick = () => manualRun ? stopManual('已结束预览，当前调整可保存。') : beginManual();
  hand.onchange = () => {
    const resume = Boolean(manualRun);
    stopManual('');
    fillManual();
    if (resume) beginManual();
  };
  standardSave.onclick = async () => {
    const side = hand.value, draft = standardDrafts.get(side);
    if (!draft || standardSave.disabled) return;
    stopManual('正在保存…');
    busy = true;
    render();
    try {
      const result = await request('manual_block_save', {hand_side:side, sha256:draft.base.sha256,
        offsetMm:offsets.map(input => input.valueAsNumber), flip:draft.flip});
      active = result.active;
      standardDrafts.delete(side);
      setStatus(manualStatus, (side === 'left' ? '左手' : '右手') + '手动安装参数已保存并启用。');
      window.recordingWorld?.refresh();
      if (advanced.open) await loadProfiles();
      await loadWristArchive();
    } catch (error) { setStatus(manualStatus, error.message); }
    finally { busy = false; render(); }
  };
  retryProfile.onclick = () => {
    preferredProfile = profile.value || null;
    work(loadProfiles);
  };
  save.onclick = () => work(async () => {
    const edits = changes();
    if (!edits.length) return;
    stopPosition('正在保存安装位置');
    const selectedProfile = profile.value, preferredMarker = marker.value;
    const value = await request('save', {profile_id:selectedProfile, active_id:active, sha256:base.sha256, edits});
    drafts.delete(selectedProfile);
    active = value.active;
    await loadProfiles(preferredMarker);
    window.recordingWorld?.refresh();
    await loadWristArchive();
    setStatus(status, '安装参数已保存并启用。');
  });
  $('liveWristArchive').onclick = async () => {
    await showCaptureTab('calib');
    const advanced = $('calib').querySelector('[data-calib-view="calibAdvanced"]');
    advanced.click();
    await loadWristArchive();
    $('wristArchiveTitle').scrollIntoView({block:'start'});
  };


  window.recordingWrist = {
    openProfile(id) {
      stopLivePreview();
      advanced.open = true;
      preferredProfile = id;
      setStatus(status, '');
      if (!recording) work(loadProfiles);
    },
    refresh() {
      if (visible() && advanced.open && !base && !recording) work(loadProfiles);
      else if (!visible()) stopLivePreview();
      schedulePreview();
    },
    setRecording(value) {
      if (recording === value) return;
      recording = value;
      if (recording) stopLivePreview();
      render();
      if (!recording && preferredProfile !== null && visible()) work(loadProfiles);
      else schedulePreview();
    }
  };
  render();
})();
