/* 03 read-only "触觉接触" view (owner: 03). Mounting is done by the integration side (no panel framework change here).
 *
 * window.EgoHand03TouchContact.mount(container, {seg, computedBase?, onSeek?}) -> {setTime(t), reload(), destroy()}
 *   seg           registered segment key (seg-...)
 *   computedBase  URL prefix of viewer/computed (default 'viewer/computed/')
 *   onSeek(t)     called with the recording time when the user clicks a curve (the page jumps to that frame)
 * Data: the 03 hand03_touch_fast pointer (manifest-03-hand03_touch_fast-30hz.json) -> contactTraceUrl
 * (touch-contact-30hz.json, ego-03-touch-contact-trace-v1): per region amplitude above the recording rest, enter line,
 * contact state, SNR confidence, contact spans (rising-edge onset or "段首已接触").
 */
(function () {
  'use strict';
  const LABEL = { thumb: '拇指', index: '食指', middle: '中指', ring: '无名指', little: '小指', palm: '手掌' };
  const VERDICT = { contact: '接触', suspicious: '可疑', none: '无接触' };
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const css = getComputedStyle(document.documentElement);
  const color = (name, fallback) => (css.getPropertyValue(name) || '').trim() || fallback;

  function mount(container, opts) {
    opts = opts || {};
    const base = opts.computedBase || 'viewer/computed/';
    const state = { trace: null, t: null, destroyed: false };
    const root = el('div', 'h03tc');
    const head = el('div', 'h03tc-head'); const status = el('span', 'h03tc-status', '读取中…');
    head.append(el('strong', null, '03 触觉接触（只读）'), status);
    const canvas = el('canvas', 'h03tc-canvas');
    const note = el('p', 'h03tc-note', '曲线：区域最高格高于录制静息的计数（80 ms 中值，非牛顿）。虚线：进入线；点线：2×进入线。' +
      '绿底：接触（起点为段内上升沿）；红底：段首已接触（起点记段首）。下方细条：信噪比置信度（0–1）。竖线：当前帧；点击曲线跳到该时刻。');
    root.append(head, canvas, note);
    container.replaceChildren(root);
    canvas.style.cssText = 'width:100%;display:block;border-radius:6px;cursor:crosshair';
    note.style.cssText = 'font-size:12px;opacity:.75;margin:6px 0 0';

    async function load() {
      try {
        const ptr = await (await fetch(base + encodeURIComponent(opts.seg) + '/manifest-03-hand03_touch_fast-30hz.json', { cache: 'no-store' })).json();
        if (!ptr.contactTraceUrl) throw Error('该段的触觉快速结果还没有接触曲线（需要重新计算 03 触觉快速）');
        const url = new URL(ptr.contactTraceUrl.replace(/^viewer\/computed\//, base), document.baseURI);
        state.trace = await (await fetch(url, { cache: 'no-store' })).json();
        const v = Object.entries((state.trace.regions || []).reduce((a, r) => (r.startVerdict && (a[r.name] = r.startVerdict), a), {}));
        status.textContent = `段 ${state.trace.segment.startS.toFixed(3)}–${state.trace.segment.endS.toFixed(3)} s · ${(state.trace.spans || []).length} 次接触` +
          (v.length ? ' · 段首偏高：' + v.map(([k, x]) => LABEL[k] + VERDICT[x]).join('，') : '') + ' · 分块 ' + (state.trace.sites || []).length;
        draw();
      } catch (e) { status.textContent = '读取失败：' + e.message; }
    }
    function fit() {
      const w = Math.max(320, container.clientWidth || 600), rows = (state.trace && state.trace.regions.length) || 6;
      const h = 34 + rows * 64; const dpr = devicePixelRatio || 1;
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); canvas.style.height = h + 'px';
      return { w, h, dpr };
    }
    function draw() {
      if (state.destroyed || !state.trace) return;
      const { w, h, dpr } = fit(); const ctx = canvas.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const fg = color('--fg', '#cfd8e3'), bg = color('--panel', '#0f1823'), grid = 'rgba(127,147,166,.25)';
      ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);
      const T = state.trace.timeS, t0 = state.trace.segment.startS, t1 = state.trace.segment.endS;
      const x0 = 70, x1 = w - 10, X = t => x0 + (t - t0) / Math.max(t1 - t0, 1e-6) * (x1 - x0);
      ctx.font = '11px system-ui'; ctx.fillStyle = fg;
      for (let s = Math.ceil(t0); s <= t1; s++) { const x = X(s); ctx.strokeStyle = grid; ctx.beginPath(); ctx.moveTo(x, 10); ctx.lineTo(x, h - 14); ctx.stroke(); ctx.fillText(s.toFixed(0) + ' s', x - 10, h - 2); }
      state.trace.regions.forEach((r, i) => {
        const y0 = 12 + i * 64, y1 = y0 + 44, py = y1 + 4;
        const top = Math.max(2 * (r.enter || 8), ...r.amp.filter(v => v != null)) * 1.05 || 1;
        const Y = v => y1 - Math.min(v, top) / top * (y1 - y0);
        ctx.fillStyle = fg; ctx.fillText(LABEL[r.name] || r.name, 6, y0 + 16);
        if (r.startVerdict) ctx.fillText('段首' + VERDICT[r.startVerdict], 6, y0 + 30);
        for (const sp of (state.trace.spans || []).filter(s => s.region === r.name)) {
          ctx.fillStyle = sp.flag === 'at_segment_start' ? 'rgba(220,80,60,.22)' : 'rgba(60,180,90,.22)';
          ctx.fillRect(X(sp.onsetS), y0, Math.max(1, X(sp.endS) - X(sp.onsetS)), y1 - y0);
          ctx.fillStyle = sp.flag === 'at_segment_start' ? '#dc503c' : '#3cb45a'; ctx.fillRect(X(sp.onsetS) - 1, y0, 2, y1 - y0);
        }
        if (!r.has) { ctx.fillStyle = fg; ctx.fillText('无通道', x0 + 8, y0 + 26); return; }
        ctx.setLineDash([5, 4]); ctx.strokeStyle = 'rgba(160,170,180,.8)'; ctx.beginPath(); ctx.moveTo(x0, Y(r.enter)); ctx.lineTo(x1, Y(r.enter)); ctx.stroke();
        ctx.setLineDash([2, 3]); ctx.beginPath(); ctx.moveTo(x0, Y(2 * r.enter)); ctx.lineTo(x1, Y(2 * r.enter)); ctx.stroke(); ctx.setLineDash([]);
        ctx.strokeStyle = `hsl(${[12, 42, 130, 205, 280, 330][i] || 200},70%,60%)`; ctx.lineWidth = 1.4; ctx.beginPath();
        let pen = false;
        T.forEach((t, k) => { const v = r.amp[k]; if (v == null) { pen = false; return; } const x = X(t), y = Y(v); if (pen) ctx.lineTo(x, y); else { ctx.moveTo(x, y); pen = true; } });
        ctx.stroke(); ctx.lineWidth = 1;
        T.forEach((t, k) => { const p = r.p[k] || 0; if (!p) return; ctx.fillStyle = `rgba(90,160,240,${0.15 + 0.85 * p})`; ctx.fillRect(X(t), py, Math.max(1, (x1 - x0) / T.length + .5), 6); });
      });
      if (state.t != null && state.t >= t0 && state.t <= t1) { ctx.strokeStyle = '#ffd24a'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(X(state.t), 4); ctx.lineTo(X(state.t), h - 14); ctx.stroke(); ctx.lineWidth = 1; }
      state.geom = { x0, x1, t0, t1 };
    }
    canvas.addEventListener('click', e => {
      if (!state.geom || !opts.onSeek) return;
      const b = canvas.getBoundingClientRect(), g = state.geom; const x = e.clientX - b.left;
      if (x < g.x0 || x > g.x1) return;
      opts.onSeek(g.t0 + (x - g.x0) / (g.x1 - g.x0) * (g.t1 - g.t0));
    });
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(() => draw()) : null; if (ro) ro.observe(container);
    load();
    return {
      setTime(t) { state.t = (typeof t === 'number' && isFinite(t)) ? t : null; draw(); },
      reload: load,
      destroy() { state.destroyed = true; if (ro) ro.disconnect(); root.remove(); },
    };
  }
  window.EgoHand03TouchContact = { mount };
})();
