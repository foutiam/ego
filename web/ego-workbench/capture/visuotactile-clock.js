(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const panel = $('visuotactileClock');
  if (!panel) return;
  const apiPath = '/api/calibration/timing';
  const pressure = {field:'pressureToVideo', plot:$('timingPressurePlot'),
    slider:$('timingPressureRange'), readout:$('timingPressureDraft'), labels:['手套压力'], shifted:0};
  const sdk = {field:'sdkToPressure', plot:$('timingSdkPlot'),
    slider:$('timingSdkRange'), readout:$('timingSdkDraft'), labels:['原始 EMF', 'SDK 手形'], shifted:1};
  const metrics = [pressure, sdk];
  const eventPicker = $('timingEvent');
  const palette = ['#78dccc', '#f4bc78'];
  const cameras = [0, 1].map(i => ({
    role: i, image: $('timingCam' + i),
    empty: $('timingCam' + i + 'Empty'), qr: $('timingCam' + i + 'Qr')
  }));
  const prompts = {
    index:'第 1 步 · 戴手套用食指快速点 iPad，点下就抬起。',
    other:'第 2 步 · 换其他手指，轮流点 iPad 上的同一个按钮。',
    review:'校准完成。可以直接保存，也可以先复核曲线。',
    retry:'这轮信号不够稳定。点下时清楚弯曲手指，点完就抬起，再试一次。'
  };
  const pendingMessages = {
    start:'正在启动校准，等待电脑确认…',
    stop:'正在结束校准…',
    save:'正在保存档案…',
    current:'正在切换档案…'
  };
  let state, draftKey, listKey, notice, pollError, busy, preview, previewBusy = false, revision = 0, eventIndex = 0;

  function ms(value) {
    return Number.isFinite(value) ? (value > 0 ? '+' : '') + value + ' ms' : '—';
  }

  function measured(entry) {
    if (!Number.isFinite(entry?.offsetMs)) return null;
    const value = entry.offsetMs > 0 ? '+' + entry.offsetMs : String(entry.offsetMs);
    return value + (Number.isFinite(entry.uncertaintyMs) ? ' ± ' + entry.uncertaintyMs : '') + ' ms';
  }

  function plot(metric, row) {
    const ctx = metric.plot.getContext('2d');
    const w = metric.plot.width, h = metric.plot.height;
    const left = 40, right = w - 14, top = 25, bottom = h - 32;
    ctx.clearRect(0, 0, w, h);
    ctx.font = '12px system-ui';
    const shift = metric.slider.valueAsNumber / 1000;
    metric.readout.textContent = ms(metric.slider.disabled ? null : metric.slider.valueAsNumber);
    const values = row?.series?.map((series, i) => series.map(([t, y]) => [t + (i === metric.shifted ? shift : 0), y]));
    if (!values?.some(series => series.length)) {
      ctx.fillStyle = '#a9b9c8';
      ctx.fillText('这次点按没有可画的信号', left, (top+bottom)/2);
      return;
    }
    const center = row.t;
    const axis = t => left + (t - center + .5) * (right - left);
    const visible = values.flat().filter(([t]) => Math.abs(t - center) <= .5).map(([, y]) => y);
    const lo = Math.min(...visible), hi = Math.max(...visible);
    const yPixel = y => bottom - (y - lo) / Math.max(hi-lo, 1) * (bottom-top);
    ctx.strokeStyle = '#35495d';
    ctx.strokeRect(left, top, right-left, bottom-top);
    ctx.fillStyle = '#9fb4c8';
    for (const tick of [-.4, -.2, 0, .2, .4]) {
      const x = axis(center + tick);
      const label = tick === 0 ? '点按' : (tick > 0 ? '+' : '') + tick * 1000 + ' ms';
      ctx.fillText(label, x - ctx.measureText(label).width/2, h-11);
    }
    const centerX = axis(center);
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = '#abbdce';
    ctx.beginPath(); ctx.moveTo(centerX, top); ctx.lineTo(centerX, bottom); ctx.stroke();
    ctx.setLineDash([]);
    if (!visible.length) return;
    ctx.save();
    ctx.beginPath(); ctx.rect(left, top, right-left, bottom-top); ctx.clip();
    values.forEach((series, i) => {
      ctx.beginPath(); ctx.lineWidth = 2; ctx.strokeStyle = palette[i];
      let previous;
      for (const [t, y] of series) {
        if (previous === undefined || t - previous > .1) ctx.moveTo(axis(t), yPixel(y));
        else ctx.lineTo(axis(t), yPixel(y));
        previous = t;
      }
      ctx.stroke();
    });
    ctx.restore();
    metric.labels.forEach((label, i) => { ctx.fillStyle = palette[i]; ctx.fillText(label, left + i*115, 15); });
  }

  function draw() {
    const fit = state?.result;
    const ready = !state?.active && fit?.ready;
    $('timingSave').hidden = !ready;
    if (ready && $('timingReview').open) for (const metric of metrics) plot(metric, fit[metric.field].rows[eventIndex]);
  }

  function profiles(data) {
    const key = data.profiles.map(row => row.sha256).join(',') + '/' + data.current?.sha256;
    if (listKey === key) return;
    listKey = key;
    const nodes = data.profiles.map(row => {
      const li = document.createElement('li');
      const name = document.createElement('strong'); name.textContent = 'V' + row.version;
      const description = document.createElement('span'); description.className = 'muted';
      const touch = measured(row.pressureToVideo), hand = measured(row.sdkToPressure);
      description.textContent = [row.taps.total == null ? null : row.taps.total + ' 次',
        touch && '视触 ' + touch, hand && '手形 ' + hand,
        {imported:'合并旧档案', measured:'点按测量', manual:'手动调整'}[row.origin]].filter(Boolean).join(' · ');
      li.append(name, description);
      if (row.sha256 === data.current?.sha256) {
        const badge = document.createElement('span'); badge.className = 'tag'; badge.textContent = '当前'; li.append(badge);
      } else {
        const button = document.createElement('button'); button.type = 'button'; button.className = 'small';
        button.textContent = '设为当前';
        button.onclick = () => mutate('current', {version:row.version}, '已切换工位档案');
        li.append(button);
      }
      return li;
    });
    $('timingProfiles').replaceChildren(...nodes);
  }

  function showText(element, value) {
    if (element.textContent !== value) element.textContent = value;
  }

  function syncStatus() {
    const visibleCodes = preview?.eyes?.filter(eye => eye.qr === 'seen').length;
    const setup = preview?.blocker || (visibleCodes === 2
      ? '双目都读到了动态二维码。戴好手套后开始校准。'
      : '调整头戴或 iPad，让两个画面都能看到完整的动态二维码。');
    showText($('timingStatus'), notice || pollError || state?.error || prompts[state?.phase] || setup);
    const feedback = state?.tapFeedback;
    const info = $('timingDataStatus');
    if (!feedback || !state?.phase) {
      info.hidden = true;
      return;
    }
    const pressure = {
      matched:'压力已匹配', missing:'未匹配到压力，点实后抬起',
      uncertain:'压力起点不稳定，抬手后重试', no_data:'没有收到手套压力数据'
    };
    const hand = {
      matched:'手形已匹配', missing:'未匹配到手形变化，点下时弯曲手指',
      uncertain:'手形变化不稳定，换指再点', no_data:'没有收到 SDK 手形数据'
    };
    const changingFingers = feedback.phase === 'other';
    const ready = feedback.pressure === 'matched' && (!changingFingers || feedback.shape === 'matched');
    const details = [pressure[feedback.pressure], changingFingers && hand[feedback.shape]].filter(Boolean);
    const note = feedback.state === 'checking' ? '电脑已收到点按，正在核对手套信号…' : '最新点按 · ' + details.join(' · ');
    info.toggleAttribute('data-warn', feedback.state === 'checked' && !ready);
    showText(info, note);
    info.hidden = false;
  }

  function syncActions() {
    const start = $('timingStart');
    const ready = state?.result?.ready;
    start.hidden = Boolean(state?.active);
    start.textContent = busy === 'start' ? '正在启动…' : ready ? '重新校准' : '开始校准';
    start.classList.toggle('primary', busy === 'start' || !ready);
    $('timingStop').hidden = !state?.active;
    for (const button of [start, $('timingStop'), $('timingSave')]) button.disabled = Boolean(busy);
  }

  function showCameras(eyes = []) {
    const messages = {waiting:'等待画面', seen:'已读到动态码', unread:'未读到动态码', stale:'二维码时钟已过期'};
    for (const camera of cameras) {
      const status = eyes[camera.role];
      const available = Boolean(status?.available);
      updatePreviewStream(camera.image, camera.role, false, available);
      camera.empty.hidden = available;
      showText(camera.qr, messages[status?.qr] || messages.waiting);
      camera.qr.toggleAttribute('data-seen', status?.qr === 'seen');
    }
  }

  function previewVisible() {
    const frame = window.frameElement;
    return panel.open && !document.hidden && panel.getClientRects().length > 0
      && (!frame || frame.getClientRects().length > 0);
  }

  async function refreshPreview() {
    if (!previewVisible()) {
      showCameras();
      return;
    }
    if (previewBusy) return;
    previewBusy = true;
    try {
      const data = await api(apiPath + '/preview');
      if (!previewVisible()) return;
      preview = data;
      showCameras(data.eyes);
      syncStatus();
    } catch {
      if (previewVisible()) {
        showCameras();
        preview = {blocker:'相机预览暂不可用，等待采集服务。'};
        syncStatus();
      }
    } finally {
      previewBusy = false;
    }
  }

  function render(data) {
    state = data;
    const fit = data.result;
    syncActions();
    syncStatus();
    const review = $('timingReview');
    review.hidden = !fit?.ready || Boolean(data.active);
    profiles(data);
    if (fit?.token !== draftKey) {
      draftKey = fit?.token;
      review.open = false;
      eventIndex = Math.max(0, (fit?.evaluated || 1)-1);
      const options = Array.from({length:fit?.evaluated || 0}, (_, i) => new Option(String(i+1), String(i)));
      eventPicker.replaceChildren(...options); eventPicker.value = String(eventIndex);
      for (const metric of metrics) {
        const value = fit?.[metric.field]?.offsetMs;
        metric.slider.disabled = !Number.isFinite(value);
        metric.slider.value = Number.isFinite(value) ? value : 0;
      }
    }
    draw();
  }

  async function refresh() {
    if (busy || !previewVisible() && !state?.active) return;
    const stamp = revision;
    try {
      const data = await api(apiPath);
      if (stamp === revision && !busy) {
        pollError = null;
        render(data);
      }
    } catch (error) {
      if (stamp === revision && !busy) {
        pollError = '读取校准状态失败 · ' + error.message;
        syncStatus();
      }
    }
  }

  async function mutate(action, body = {}, message) {
    if (busy) return;
    busy = action;
    revision++;
    notice = pendingMessages[action];
    syncActions();
    syncStatus();
    try {
      const data = await post(apiPath + '/' + action, body);
      notice = message;
      pollError = null;
      render(data);
    } catch (error) {
      const label = {start:'无法开始校准', stop:'无法结束校准', save:'无法保存档案', current:'无法切换档案'};
      notice = label[action] + ' · ' + error.message;
    } finally {
      busy = null;
      syncActions();
      syncStatus();
    }
  }

  $('timingStart').onclick = () => mutate('start');
  $('timingStop').onclick = () => mutate('stop');
  $('timingSave').onclick = () => {
    const fit = state?.result;
    const payload = {token:fit?.token, baseSha256:state?.current?.sha256};
    for (const metric of metrics) payload[metric.field] = metric.slider.valueAsNumber;
    void mutate('save', payload, '已保存为当前工位档案');
  };
  $('timingReview').addEventListener('toggle', draw);
  eventPicker.onchange = () => { eventIndex = Number(eventPicker.value); draw(); };
  for (const metric of metrics) metric.slider.oninput = draw;
  $('timingPhoneOpen').onclick = () => {
    const links = $('timingPhoneInfo');
    links.hidden = false;
    links.open = true;
  };
  for (const {image} of cameras) {
    image.addEventListener('error', () => {
      delete image.dataset.stream;
      image.dataset.retryAt = String(performance.now() + 500);
    });
  }
  panel.addEventListener('toggle', () => {
    void refresh();
    void refreshPreview();
  });
  document.addEventListener('visibilitychange', refreshPreview);
  setInterval(refresh, 650);
  setInterval(refreshPreview, 650);
  api(apiPath).then(data => { if (!state && !busy) render(data); }).catch(() => {});
})();
