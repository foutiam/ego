/* Clip-scoped raw touch and manual labels, driven by the existing source player clock. */
(() => {
  'use strict';

  const leftPad = 45, rightPad = 15;
  const labels = {thumb:'拇指', index:'食指', middle:'中指', ring:'无名指', pinky:'小指'};
  const fmt = t => t.toFixed(3) + ' s';
  const handLabels = {left:'左手', right:'右手'};
  const handColors = {left:'#78d9c7', right:'#f2bb76'};

  function channelLabel(channel) {
    if (channel.offset == null) return channel.label;
    const [finger, site] = channel.label.split('_');
    const annotation = labels[finger] ? labels[finger] + (site === 'bend' ? '弯曲' : ' ' + (site || '')) : '';
    return [annotation.trim(), '字节 ' + channel.offset].filter(Boolean).join(' · ');
  }

  function create(panel, seek, onHands) {
    panel.innerHTML = [
      '<header class="input-timeline-head"><h3 id="inputTactileTitle">原始触觉</h3>',
      '<div class="input-timeline-controls">',
      '<select class="input-touch-mode" aria-label="触觉显示" hidden></select>',
      '<select class="input-touch-channel" aria-label="触觉通道" hidden></select>',
      '<select class="input-touch-clock" aria-label="触觉时间基准" hidden>',
      '<option value="aligned">校准时间</option><option value="raw">原始接收时间</option></select>',
      '</div></header>',
      '<div class="input-timeline-status"><p class="input-timeline-readout"></p><div class="input-touch-legend"></div></div>',
      '<div class="input-timeline-plot" hidden>',
      '<canvas class="input-waveform" aria-hidden="true"></canvas>',
      '<canvas class="input-waveform-cursor" role="slider" tabindex="0" aria-label="触觉时间轴" aria-orientation="horizontal"></canvas>',
      '</div>',
      '<div class="input-timeline-markers" aria-label="时间标注" hidden></div>'
    ].join('');
    const pick = selector => panel.querySelector(selector);
    const graph = pick('.input-timeline-plot'), wave = pick('.input-waveform'), cursor = pick('.input-waveform-cursor');
    const readout = pick('.input-timeline-readout'), channel = pick('.input-touch-channel'), clock = pick('.input-touch-clock');
    const mode = pick('.input-touch-mode'), legend = pick('.input-touch-legend'), markers = pick('.input-timeline-markers');
    let clip = null, payload = null, current = null, controller;
    let series = [], events = [], key = '';
    const channelData = new Map();
    const valueLabels = new Map();
    let width = 0, height = 0, endY = 0, maxY = 1;

    function scaleX(time) {
      return leftPad + (width - leftPad - rightPad) * (time - clip.start) / (clip.end - clip.start);
    }
    function atPixel(x) {
      const f = Math.max(0, Math.min(1, (x - leftPad) / Math.max(1, width - leftPad - rightPad)));
      return clip.start + f * (clip.end - clip.start);
    }
    function localSeek(time) {
      if (clip) seek(Math.max(clip.start, Math.min(time, clip.end - .000001)));
    }

    function renderMarkers() {
      markers.hidden = !clip || !events.length;
      markers.replaceChildren();
      if (markers.hidden) return;
      for (const event of events) {
        const fraction = (event.timeS - clip.start) / (clip.end - clip.start);
        if (fraction < 0 || fraction >= 1) continue;
        const marker = document.createElement('button');
        marker.type = 'button';
        marker.className = 'input-timeline-marker';
        marker.style.left = fraction * 100 + '%';
        marker.title = event.label + ' · +' + fmt(event.timeS - clip.start);
        marker.setAttribute('aria-label', marker.title);
        marker.onclick = () => localSeek(event.timeS);
        markers.appendChild(marker);
      }
    }

    function renderLegend() {
      legend.replaceChildren();
      valueLabels.clear();
      for (const curve of series) {
        const item = document.createElement('span');
        item.className = 'input-touch-hand';
        item.title = clock.value !== 'raw' && curve.aligned ? '视触校准时间' : '主机接收时间';
        item.style.setProperty('--hand-color', handColors[curve.hand]);
        const value = document.createElement('b');
        item.append(handLabels[curve.hand], ' ', value);
        legend.appendChild(item);
        valueLabels.set(curve.hand, value);
      }
    }

    function chooseSeries() {
      if (!payload) return;
      const hand = mode.value;
      channel.hidden = hand === 'all';
      if (hand === 'all') {
        series = payload.curves.map(curve => ({
          hand:curve.hand,
          aligned:curve.aligned,
          points:clock.value === 'raw' && curve.rawSamples ? curve.rawSamples : curve.samples
        }));
      } else {
        const data = channelData.get(hand);
        if (!data) return;
        const index = Number(channel.value);
        const timestamps = clock.value === 'raw' ? data.rawTimeS : data.alignedTimeS || data.rawTimeS;
        const points = [];
        for (let i = 0; i < timestamps.length; i++) {
          const time = timestamps[i], value = data.counts[i * data.channels.length + index];
          if (time < clip.start || time >= clip.end) continue;
          points.push([time, value]);
        }
        if (timestamps === data.alignedTimeS) points.sort((a, b) => a[0] - b[0]);
        series = [{hand, points, aligned:Boolean(data.alignedTimeS)}];
      }
      renderLegend();
      graph.hidden = false;
      paint();
    }

    async function fetchView(view, request) {
      const scope = clip;
      const params = new URLSearchParams({...scope.ref, view});
      const response = await fetch('/api/workflow/tactile-series?' + params, {signal:request.signal, cache:'no-store'});
      const data = await response.json();
      if (!response.ok || !Object.entries(scope.ref).every(([k,v]) => data[k] === v) ||
          data.startS !== scope.start || data.endS !== scope.end) throw Error(data.error || '触觉记录未能匹配该片段');
      return data;
    }

    async function changeMode() {
      const hand = mode.value, request = controller;
      if (hand === 'all') {
        chooseSeries();
        return;
      }
      try {
        if (!channelData.has(hand)) {
          channel.hidden = true;
          clearSeries('正在读取' + handLabels[hand] + '通道…');
          const data = await fetchView(hand, request);
          if (controller !== request) return;
          if (data.status !== 'ready' || data.hand !== hand) throw Error('该片段无可读的单通道样本');
          data.counts = Uint8Array.from(atob(data.rawCounts), char => char.charCodeAt(0));
          if (!data.channels.length || data.counts.length !== data.rawTimeS.length * data.channels.length ||
              (data.alignedTimeS && data.alignedTimeS.length !== data.rawTimeS.length)) {
            throw Error('触觉通道与样本数不一致');
          }
          channelData.set(hand, data);
        }
        if (mode.value !== hand) return;
        channel.replaceChildren(...channelData.get(hand).channels.map((item, i) => new Option(channelLabel(item), String(i))));
        chooseSeries();
      } catch (error) {
        if (controller !== request || request.signal.aborted || mode.value !== hand) return;
        mode.value = 'all';
        chooseSeries();
        readout.textContent = error.message + ' · 已显示全部通道';
      }
    }

    function clearSeries(message) {
      series = [];
      graph.hidden = true;
      renderLegend();
      readout.textContent = message;
    }

    function context(canvas) {
      const ratio = window.devicePixelRatio || 1;
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      const c = canvas.getContext('2d');
      c.setTransform(ratio, 0, 0, ratio, 0, 0);
      return c;
    }

    function paint() {
      if (!payload) return;
      ({width, height} = graph.getBoundingClientRect());
      if (!width || !height || width <= leftPad + rightPad) return;
      endY = height - 25;
      const percent = mode.value === 'all';
      const peak = series.reduce((high, curve) => curve.points.reduce((max, [, value]) => Math.max(max, value ?? 0), high), 0);
      maxY = percent ? 100 : Math.max(10, Math.ceil(peak / 10) * 10);
      const y = value => endY - (endY - 11) * value / maxY;
      const c = context(wave);
      context(cursor);
      c.font = '11px system-ui,sans-serif';
      c.strokeStyle = '#26394b';
      c.fillStyle = '#9aaebf';
      c.textAlign = 'right';
      for (const value of [0, Math.round(maxY / 2), maxY]) {
        const line = y(value);
        c.beginPath();
        c.moveTo(leftPad, line);
        c.lineTo(width - rightPad, line);
        c.stroke();
        c.fillText(value + (percent ? '%' : ''), leftPad - 7, line + 4);
      }
      c.textAlign = 'center';
      const duration = clip.end - clip.start;
      const ticks = Math.min(8, Math.max(3, Math.floor(width / 120)));
      const exponent = 10 ** Math.floor(Math.log10(duration / ticks));
      const step = ([1, 2, 2.5, 5, 10].find(n => n >= duration / ticks / exponent) || 10) * exponent;
      for (let t = 0; t < duration; t += step) {
        const x = scaleX(clip.start + t);
        if (t > 0 && width - rightPad - x < 50) continue;
        c.beginPath();
        c.moveTo(x, 11);
        c.lineTo(x, endY);
        c.stroke();
        c.fillText(Number(t.toFixed(3)) + (t === 0 ? ' s' : ''), x, height - 8);
      }

      c.textAlign = 'right';
      c.fillText(duration.toFixed(3) + ' s', width - rightPad, height - 8);
      for (const curve of series) drawCurve(c, curve, y, percent ? Infinity : .1);
      paintCursor();
    }

    function drawCurve(c, curve, y, maxGap) {
      c.strokeStyle = handColors[curve.hand];
      c.fillStyle = c.strokeStyle;
      c.lineWidth = 1.4;
      const trace = new Path2D(), dots = new Path2D();
      // Draw extrema per pixel so narrow peaks survive on smaller screens.
      let lastX = -1, seen = false, lastTime, low, high;
      const flush = () => {
        if (!seen) return;
        trace.lineTo(lastX, y(low));
        trace.lineTo(lastX, y(high));
      };
      for (const [time, value] of curve.points) {
        if (value == null) {
          flush();
          seen = false;
          continue;
        }
        const x = Math.floor(scaleX(time));
        if (seen && x === lastX && time - lastTime <= maxGap) {
          low = Math.min(low, value);
          high = Math.max(high, value);
        } else {
          flush();
          if (!seen || time - lastTime > maxGap) {
            dots.moveTo(x + 1.25, y(value));
            dots.arc(x, y(value), 1.25, 0, 2 * Math.PI);
            trace.moveTo(x, y(value));
          } else {
            trace.lineTo(x, y(value));
          }
          lastX = x;
          low = high = value;
          seen = true;
        }
        lastTime = time;
      }
      flush();
      c.stroke(trace);
      c.fill(dots);
    }

    function nearestValue(points, time, maxGap) {
      let lo = 0, hi = points.length;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (points[mid][0] < time) lo = mid + 1;
        else hi = mid;
      }
      const before = points[lo - 1], after = points[lo];
      const nearest = !after || (before && time - before[0] <= after[0] - time) ? before : after;
      return nearest && Math.abs(nearest[0] - time) <= maxGap ? nearest[1] : null;
    }

    function paintCursor() {
      if (!clip || !payload || graph.hidden || !width) return;
      const c = cursor.getContext('2d');
      c.clearRect(0, 0, width, height);
      const t = Number.isFinite(current) ? Math.max(clip.start, Math.min(current, clip.end)) : clip.start;
      const x = scaleX(t);
      c.strokeStyle = '#d8ede9';
      c.lineWidth = 1;
      c.beginPath();
      c.moveTo(x, 8);
      c.lineTo(x, endY);
      c.stroke();
      readout.textContent = '+' + fmt(t - clip.start) + ' · 录制 ' + fmt(t);
      const percent = mode.value === 'all';
      const measurements = [];
      for (const curve of series) {
        const value = nearestValue(curve.points, t, percent ? .25 : .1);
        const display = value == null ? '—' : percent ? Math.round(value) + '%' : value + ' counts';
        valueLabels.get(curve.hand).textContent = display;
        measurements.push(handLabels[curve.hand] + ' ' + display);
      }
      cursor.setAttribute('aria-valuemin', '0');
      cursor.setAttribute('aria-valuemax', (clip.end - clip.start).toFixed(3));
      cursor.setAttribute('aria-valuenow', (t - clip.start).toFixed(3));
      cursor.setAttribute('aria-valuetext', [readout.textContent, ...measurements].join(' · '));
    }

    async function setClip(next) {
      const nextKey = next ? next.ref.clip + ':' + next.ref.segmentRevision : '';
      if (key === nextKey) return;
      key = nextKey;
      controller?.abort();
      payload = null;
      current = null;
      events = [];
      channelData.clear();
      clip = next;
      onHands?.([]);
      panel.hidden = !clip;
      mode.hidden = channel.hidden = clock.hidden = true;
      clearSeries('正在读取原始触觉…');
      renderMarkers();
      if (!clip) return;
      const request = new AbortController();
      controller = request;
      try {
        const data = await fetchView('aggregate', request);
        if (controller !== request || request.signal.aborted) return;
        if (data.status !== 'ready' || !data.curves?.length) {
          readout.textContent = '该片段无原始手套触觉。';
          return;
        }
        payload = data;
        onHands?.(data.curves.map(curve => curve.hand));
        mode.replaceChildren(new Option('全部通道 · 归一化', 'all'),
          ...data.curves.map(({hand}) => new Option(handLabels[hand] + ' · 单通道', hand)));
        mode.hidden = false;
        clock.hidden = !data.curves.some(curve => curve.rawSamples);
        clock.value = clock.hidden ? 'raw' : 'aligned';
        chooseSeries();
      } catch (error) {
        if (controller === request && !request.signal.aborted) readout.textContent = error.message;
      }
    }

    mode.onchange = changeMode;
    channel.onchange = clock.onchange = chooseSeries;
    cursor.onclick = event => {
      localSeek(atPixel(event.clientX - cursor.getBoundingClientRect().left));
    };
    cursor.onkeydown = event => {
      if (!clip) return;
      const t = Number.isFinite(current) ? current : clip.start;
      const step = event.shiftKey ? .5 : .1;
      const target = {Home:clip.start, End:clip.end, ArrowLeft:t-step, ArrowRight:t+step,
                      ArrowDown:t-step, ArrowUp:t+step}[event.key];
      if (target === undefined) return;
      event.preventDefault();
      event.stopPropagation();
      localSeek(target);
    };
    new ResizeObserver(paint).observe(graph);
    return {setClip, setEvents(saved) {
      events = saved;
      renderMarkers();
    }, setTime(id, time) {
      if (clip?.ref.clip !== id || !Number.isFinite(time) || current === time) return;
      current = time;
      paintCursor();
    }};
  }

  window.EgoInputTimeline = {create};
})();

