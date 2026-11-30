/* Recording and EXO inputs for node 01. Playback follows the displayed CAM0 exposure. */
(() => {
  'use strict';

  const el = (tag, name, text) => {
    const node = document.createElement(tag);
    if (name) node.className = name;
    if (text != null) node.textContent = text;
    return node;
  };
  const captureUrl = path => '/ego-capture' + path;
  const handLabel = {left:'左手', right:'右手'};
  const stateLabel = {ready:'已绑定', complete:'已交付', observations_ready:'观测已交付',
    needs_input:'待补齐', available:'已绑定', missing:'缺失', unavailable:'不可用'};
  const clockLabel = {offset_and_drift:'二维码对时', qr_offset_and_drift:'二维码对时',
    device_ns_qr_offset_and_drift:'二维码曝光时钟', offset_only:'二维码时差校正',
    qr_offset_only:'二维码时差校正', host_receipt:'主机接收时间对齐',
    uncorrected_receipt:'主机接收时间对齐', station_default:'按站点延时对齐'};
  const fmt = (value, digits, unit) => Number.isFinite(value) ? value.toFixed(digits) + ' ' + unit : null;
  const fraction = (value, total) => Number.isFinite(value) && Number.isFinite(total) ? value + ' / ' + total : null;
  const roles = id => id?.match(/\d+$/) ? 'EXO ' + id.match(/\d+$/)[0] : 'EXO';

  function group(host, title, fields) {
    const rows = fields.filter(([, value]) => value != null && value !== '');
    if (!rows.length) return;
    const section = el('section', 'input-info-group');
    const entries = el('dl', 'input-info-fields');
    for (const [label, value] of rows) {
      const row = el('div');
      row.append(el('dt', null, label), el('dd', null, value));
      entries.append(row);
    }
    section.append(el('h4', null, title), entries);
    host.append(section);
  }

  function calibrationTiming(clock) {
    if (!clock?.status) return null;
    const basis = clock.status === 'station_default'
      ? (clock.validated ? '站点校准' : '站点预设 · 待核验')
      : clock.status === 'applied' ? '本次录制校准' : null;
    if (!basis) return null;
    return [basis, fmt(clock.offsetMs, 1, 'ms')].filter(Boolean).join(' · ');
  }

  function fillDetails(host, data) {
    const {recording, stereo, glove, timing, qc, world, delivery, exo} = data;
    const sideNames = (glove.sides || []).map(side => handLabel[side]).filter(Boolean);
    const time = recording.createdAt ? new Date(recording.createdAt) : null;
    const names = Object.entries(delivery.inputs || {}).map(([key, status]) => {
      const labels = {images:'画面', touch:'触觉', handShape:'腕局部骨架', cameraWrists:'腕部位姿', camera:'相机位姿'};
      return labels[key] + ' ' + (stateLabel[status] || status);
    });
    host.replaceChildren();
    group(host, '录制来源', [
      ['会话', [recording.name, data.recordingId].filter(Boolean).join(' · ')],
      ['片段', data.segmentId + ' · ' + data.startS.toFixed(3) + '–' + data.endS.toFixed(3) + ' s'],
      ['录制时间', time && Number.isFinite(+time) ? time.toLocaleString('zh-CN',{hour12:false}) : null],
      ['格式', recording.format === 'touchscale_rgbd' ? 'TouchScale · RGB-D' : 'Ego 双目'],
      ['场景', recording.sceneId],
      ['录制时指定的物体', recording.objectId === 'unassigned' ? '未指定' : recording.objectId]
    ]);
    const assigned = Object.entries(stereo.eyeAssignment || {}).filter(([, side]) => side in handLabel);
    const scope = world.origin?.source?.includes('charuco') ? 'ChArUco 桌面板'
      : world.worldId?.endsWith(':recorded-table') ? '录制桌面坐标系' : world.worldId;
    group(host, '设备与空间标定', [
      ['双目设备', stereo.serial],
      ['物理左右目', assigned.length ? assigned.map(([eye, side]) => 'CAM' + eye + ' ' + (side === 'left' ? '左目' : '右目')).join(' · ') : '未确认'],
      ['双目标定', stereo.source === 'bound_profile'
        ? '已绑定档案' + (stereo.profile?.version ? ' v' + stereo.profile.version : '')
        : stereo.recordedCalibration ? '录制随附参数' : null],
      ['双目基线', fmt(stereo.baselineMm, 2, 'mm')],
      ['手套', [sideNames.join('、'), glove.protocol].filter(Boolean).join(' · ')],
      ['腕部标签', Object.entries(glove.wristTags || {}).filter(([, ids]) => ids.length)
        .map(([side, ids]) => handLabel[side] + ' ID ' + ids.join('、')).join(' · ')],
      ['空间原点', scope],
      ['标定板格长', fmt(world.origin?.squareMm, 2, 'mm')],
      ['板面高出桌面', Number.isFinite(world.boardAboveTableM?.valueM)
        ? fmt(world.boardAboveTableM.valueM * 1000, 1, 'mm') : null]
    ]);

    const tact = timing.tactile?.status;
    const originLabel = timing.gridClock?.kind && clockLabel[timing.gridClock.kind];
    group(host, '时间对齐', [
      ['相机时间', originLabel || (timing.head?.mode ? clockLabel[timing.head.mode] : '主机接收时间')],
      ['CAM0 二维码观测', Number.isFinite(timing.head?.observations) ? String(timing.head.observations) + ' 次' : null],
      ['CAM0 对时残差中位数', fmt(timing.head?.median_abs_residual_ms, 1, 'ms')],
      ['视触复核', {applied:'任务前后对帧 · 补偿已应用', not_requested:'本次未做', awaiting_pairs:'待确认接触帧',
        incompatible_clocks:'时间基准待复核', no_task:'无已确认任务区间'}[tact] || (tact ? '尚无已应用补偿' : null)],
      ['触觉交付时钟', calibrationTiming(glove.calibration)],
      ['骨架交付时钟', calibrationTiming(glove.shapeClock)]
    ]);
    group(host, '整理与交付', [
      ['录制整理', qc.ready ? '已整理' : '未整理'],
      ['录制双目配对', Number.isFinite(qc.pairs) ? qc.pairs.toLocaleString('zh-CN') + ' 组' : null],
      ['双目设备时间差中位数', fmt(qc.pairDelta?.median, 3, 'ms')],
      ['回放缓存', Number.isFinite(qc.cache?.fps) ? fmt(qc.cache.fps, 2, 'FPS') + ' · 共用录制缓存' : null],
      ['片段交付', stateLabel[delivery.status] || (delivery.status ? delivery.status : '暂无已绑定清单')],
      ['片段交付帧', Number.isFinite(delivery.frameCount)
        ? [delivery.frameCount.toLocaleString('zh-CN') + ' 帧', Number.isFinite(delivery.hz) ? delivery.hz + ' Hz' : null].filter(Boolean).join(' · ') : null],
      ['世界定位覆盖', fraction(world.validFrames, world.totalFrames)],
      ['压力通道', Number.isFinite(glove.pressureChannels) ? String(glove.pressureChannels) : null],
      ['触觉基线', glove.baseline?.provenance === 'inferred' ? '从录制静置区间估计' : glove.baseline?.source ? '已绑定基线' : null],
      ['腕局部骨架样本', Object.entries(glove.shapeSamples || {}).filter(([, count]) => count > 0)
        .map(([side, count]) => handLabel[side] + ' ' + count.toLocaleString('zh-CN') + ' 条').join(' · ')],
      ['交付内容', names.join(' · ')]
    ]);
    for (const camera of exo.cameras || []) {
      group(host, roles(camera.id), [
        ['原片', camera.video_url ? [camera.label, camera.source === 'live' ? '同步录制' : '导入原片'].filter(Boolean).join(' · ') : (camera.reason || '不可用')],
        ['时间', clockLabel[camera.clock?.model] || clockLabel[camera.sync] || '未对时'],
        ['分辨率', camera.width && camera.height ? camera.width + ' × ' + camera.height : null],
        ['片段可匹配帧', fraction(camera.matchedFrames, camera.frameTotal)],
        ['内参', Number.isFinite(camera.intrinsics?.holdoutRmsPx) ? '已绑定 · 留出误差 ' + fmt(camera.intrinsics.holdoutRmsPx, 2, 'px')
          : camera.intrinsics?.model || camera.recordedProfile || null],
        ['桌面外参', camera.extrinsics?.status === 'ok'
          ? ['已绑定', fmt(camera.extrinsics.boardRmsPx?.median, 2, 'px')].filter(Boolean).join(' · ')
          : camera.tableCheck?.status === 'passed'
            ? ['整理时已校验', fmt(camera.tableCheck.rmsPx, 2, 'px')].filter(Boolean).join(' · ')
            : camera.tableCheck?.status ? '暂无已核验桌面外参' : null]
      ]);
    }
    if (!exo.cameras?.length) {
      group(host, '外部相机', [['EXO', exo.unavailable ? '资料读取失败' : exo.declared?.length
        ? exo.declared.map(roles).join('、') + ' · 暂无可读取原片' : '未录制']]);
    }
  }

  function cameraCard(camera, host) {
    const article = el('article', 'input-exo-card');
    const head = el('header', 'input-exo-head');
    const title = roles(camera.id);
    const state = el('span', 'input-exo-state');
    head.append(el('h3', null, title), state);
    const media = el('div', 'input-exo-media');
    const video = el('video', 'input-exo-matched');
    const raw = el('video', 'input-exo-original');
    const poster = el('img', 'input-exo-poster');
    poster.alt = title + ' 原片预览';
    const still = el('img', 'input-exo-still');
    still.alt = title + ' 对齐帧';
    const empty = el('span', 'input-exo-empty', '原片不可用');
    for (const player of [video, raw]) {
      player.preload = 'metadata';
      player.playsInline = true;
      player.muted = true;
      player.setAttribute('aria-label', title + (player === video ? ' 同步画面' : ' 原片'));
    }
    raw.controls = true;
    const original = el('button', 'input-exo-open', '播放原片');
    original.type = 'button';
    original.hidden = !camera.video_url;
    if (camera.poster_url) poster.src = raw.poster = captureUrl(camera.poster_url);
    media.append(video, raw, poster, still, empty);
    article.append(head, media, original);
    host.append(article);
    let latest, ready = false, videoFailed = false, rawFailed = false, rawOpen = false, rawSource = false;
    let stillIndex = -1, failedStillIndex = -1, loadedStill = false, disposed = false, wantedMedia;

    function showRaw() {
      article.dataset.sync = 'raw';
      state.textContent = camera.video_url ? '原片预览 · 未对时' : '原片不可用';
      state.title = camera.reason || (camera.frame_url ? '当前没有可用的对应帧' : '');
      video.pause();
      video.hidden = still.hidden = true;
      raw.hidden = !rawOpen || rawFailed;
      poster.hidden = !camera.poster_url || !raw.hidden;
      empty.hidden = !poster.hidden || !raw.hidden;
      original.hidden = !camera.video_url || !raw.hidden;
      if (rawFailed && camera.video_url) original.textContent = '打开原片';
    }

    function putStill(index) {
      if (index === stillIndex) return;
      loadedStill = false;
      still.hidden = true;
      stillIndex = index;
      state.textContent = '对齐画面载入中';
      const image = new Image();
      image.onload = () => {
        if (disposed || index !== stillIndex || article.dataset.sync === 'raw') return;
        still.src = image.src;
        still.hidden = false;
        loadedStill = true;
        state.textContent = clockLabel[camera.matches?.[latest?.cameraDeviceNs]?.[2]] || '已对时';
      };
      image.onerror = () => {
        if (!disposed && index === stillIndex) {
          failedStillIndex = index;
          showRaw();
        }
      };
      image.src = captureUrl(camera.frame_url) + '&frame=' + index;
    }

    function update(playback) {
      latest = playback;
      const match = camera.matches?.[playback?.cameraDeviceNs];
      if (!match) {
        // A departure from the indexed interval invalidates any deferred media seek.
        stillIndex = -1;
        loadedStill = false;
        wantedMedia = undefined;
        showRaw();
        return;
      }
      const [index, pts, fit] = match;
      if (index === failedStillIndex) {
        showRaw();
        return;
      }
      article.dataset.sync = 'matched';
      state.textContent = clockLabel[fit] || '已对时';
      state.title = '';
      raw.pause();
      raw.hidden = poster.hidden = empty.hidden = original.hidden = true;
      if (!camera.seekable || videoFailed) {
        video.hidden = true;
        still.hidden = !loadedStill;
        putStill(index);
        if (!loadedStill) state.textContent = '对齐画面载入中';
        return;
      }
      still.hidden = true;
      video.hidden = false;
      if (!video.hasAttribute('src')) video.src = captureUrl(camera.video_url);
      if (!ready) {
        state.textContent = '对齐画面载入中';
        return;
      }
      const t = pts + .001;
      const threshold = Math.max(.075, 1.5 * (camera.frame_interval_s || .04));
      const correctTime = playback.playing ? wantedMedia == null || Math.abs(video.currentTime - t) > threshold
        : wantedMedia !== index || !video.paused;
      if (correctTime && (!video.seeking || wantedMedia !== index)) video.currentTime = t;
      wantedMedia = index;
      if (playback.playing) {
        video.playbackRate = playback.rate || 1;
        if (video.paused && !video.seeking) video.play().catch(() => {});
      } else video.pause();
    }

    video.onloadedmetadata = () => { ready = true; update(latest); };
    video.onseeked = () => {
      if (article.dataset.sync === 'matched' && latest?.playing && video.paused) video.play().catch(() => {});
    };
    video.onerror = () => { videoFailed = true; update(latest); };
    raw.onerror = () => { rawFailed = true; if (article.dataset.sync === 'raw') showRaw(); };
    original.onclick = () => {
      if (rawFailed) {
        window.open(captureUrl(camera.video_url), '_blank', 'noopener');
        return;
      }
      rawOpen = true;
      if (!rawSource) {
        rawSource = true;
        raw.src = captureUrl(camera.video_url);
      }
      showRaw();
      raw.play().catch(() => {});
    };
    showRaw();
    return {update, dispose() {
      disposed = true;
      for (const player of [raw, video]) {
        player.onerror = player.onloadedmetadata = player.onseeked = null;
        player.pause();
        player.removeAttribute('src');
        player.load();
      }
      article.remove();
    }};
  }

  function create(details, cameras, onDetails) {
    let clip = null, controller, views = [], latest;
    const key = scope => scope ? scope.ref.clip + ':' + scope.ref.segmentRevision : '';
    function setPlayback(playback) {
      if (!clip || playback?.clip !== clip.ref.clip) return;
      latest = playback;
      for (const view of views) view.update(playback);
    }
    async function setClip(scope, reload = false) {
      if (!reload && key(scope) === key(clip)) return;
      controller?.abort();
      views.forEach(view => view.dispose());
      views = [];
      clip = scope;
      latest = null;
      cameras.hidden = true;
      details.hidden = !scope;
      details.replaceChildren();
      onDetails?.(null);
      if (!scope) return;
      details.append(el('p', 'input-info-loading', '正在读取录制资料…'));
      const request = new AbortController();
      controller = request;
      try {
        const response = await fetch('/api/workflow/input-details?' + new URLSearchParams(scope.ref),
          {signal:request.signal, cache:'no-store'});
        const data = await response.json();
        if (request.signal.aborted || request !== controller) return;
        if (!response.ok || data.schema !== 'ego-01-input-details-v1'
          || !Object.entries(scope.ref).every(([k,v]) => data[k] === v)) {
          throw Error(data.error || '录制资料与当前片段不一致');
        }
        fillDetails(details, data);
        onDetails?.(data);
        views = (data.exo.cameras || []).map(camera => cameraCard(camera, cameras));
        cameras.hidden = views.length === 0;
        if (latest) setPlayback(latest);
      } catch (error) {
        if (!request.signal.aborted && request === controller) {
          details.replaceChildren(el('p', 'input-info-loading', error.message));
        }
      }
    }
    return {setClip, setPlayback};
  }

  window.EgoInputRecording = {create};
})();
