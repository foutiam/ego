/* 03 read-only view of the 01 glove touch map (owner: 03). Editing is in 01 「采集与处理 → 设备与标定」.
 *
 * window.EgoHand03GloveMapView.mount(container, {recordingId}) reads GET /api/workflow/glove-map?recording=<rid>
 * (scripts/hand03_glove_map.view: glove_touch_maps.resolve + 03's placement of every cell on the painted MANO area)
 * and draws the 23 x 20 grid (regions, bend channel, reserved) next to the MANO LEFT hand, each face coloured with the
 * cell it belongs to. Hover a cell to highlight its faces; pick a region to see its two directions.
 */
(function () {
  'use strict';
  const ROWS = 23, COLS = 20;
  const REGIONS = ['thumb', 'index', 'middle', 'ring', 'little', 'palm'];
  const LABEL = { thumb: '拇指', index: '食指', middle: '中指', ring: '无名指', little: '小指', palm: '掌面' };
  const HUE = { thumb: 12, index: 42, middle: 130, ring: 205, little: 280, palm: 330 };
  const AXIS = { '+row': '行号增大', '-row': '行号减小', '+col': '列号增大', '-col': '列号减小' };
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = a => { const n = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const key = (r, c) => r + ',' + c;
  let manoCache = null;

  function mount(container, opts) {
    opts = opts || {};
    const state = { data: null, mano: null, cellOf: new Map(), faceCell: new Map(), cellInfo: new Map(), active: 'index', hover: null, cam: { yaw: 0, pitch: 0, dist: .55 }, destroyed: false };
    const root = el('div', 'h03gm');
    const head = el('div', 'h03gm-head'); const status = el('span', 'h03gm-status', '读取中…');
    head.append(el('strong', null, '01 手套触觉映射（只读）'), status);
    const regionBar = el('div', 'h03gm-regions'); const dirLine = el('p', 'h03gm-note');
    const body = el('div', 'h03gm-body'); const grid = el('canvas', 'h03gm-grid'); const hand = el('canvas', 'h03gm-hand');
    const hover = el('div', 'h03gm-hover', ' ');
    const left = el('div'); left.append(grid, hover); body.append(left, hand);
    const note = el('p', 'h03gm-note', '在「采集与处理 → 设备与标定」编辑；保存后重新计算 03 生效。格子与它对应的手面同色（沿指根→指尖由暗到亮、横向条纹），悬停格子高亮它的手面。不是米制标定。');
    root.append(head, regionBar, dirLine, body, note);
    container.replaceChildren(root);
    root.style.cssText = 'margin-top:8px';
    body.style.cssText = 'display:grid;grid-template-columns:minmax(220px,1fr) minmax(240px,1.2fr);gap:8px';
    [grid, hand].forEach(c => { c.style.cssText = 'width:100%;display:block;border-radius:6px;touch-action:none'; });
    [regionBar].forEach(b => { b.style.cssText = 'display:flex;flex-wrap:wrap;gap:6px;margin:4px 0'; });

    async function load() {
      try {
        const r = await fetch('/api/workflow/glove-map?recording=' + encodeURIComponent(opts.recordingId || ''), { cache: 'no-store' });
        const d = await r.json(); if (!r.ok) throw Error(d.error || r.status);
        if (!manoCache) {
          const m = await (await fetch(d.manoUrl, { cache: 'no-store' })).json(); const v = m.vertices;
          manoCache = { polys: m.faces.map((f, i) => { const pts = [v[f[0]], v[f[1]], v[f[2]]]; return { id: i, pts, normal: norm(cross(sub(pts[1], pts[0]), sub(pts[2], pts[0]))) }; }),
            basis: { x: m.frame.across, y: m.frame.up, n: m.frame.palmar } };
        }
        state.mano = manoCache; state.data = d;
        state.cellOf.clear(); state.faceCell.clear(); state.cellInfo.clear();
        for (const [rk, rows] of Object.entries(d.cells)) for (const c of rows) {
          const k = key(c.r, c.c); state.cellOf.set(k, rk); state.cellInfo.set(k, c);
          for (const f of c.faces) if (!c.sharedNearestFace || !state.faceCell.has(f)) state.faceCell.set(f, k);
        }
        // W (glove_surface_weights) blends neighbouring cells: a face shows the cell with its largest weight.
        if (d.faceCell) { state.faceCell.clear(); for (const [f, k] of Object.entries(d.faceCell)) state.faceCell.set(Number(f), k); }
        const i = d.info;
        const kindText = { station_latest: '跟随站点档案最新版', pinned: '固定到这一版' }[i.bindingKind];
        status.textContent = i.sha256 ? `${i.name || i.id} · v${i.version} · ${kindText || i.bindingKind} · 映射 sha256 ${String(i.sha256).slice(0, 12)} · 权重 W ${String(i.weightsSha256).slice(0, 12)}`
          : '该录制没有映射 · 用录制标定生成的旧版映射（sha256 为空） · 权重 W ' + String(i.weightsSha256).slice(0, 12);
        renderBar(); draw();
      } catch (e) { status.textContent = '读取失败：' + e.message; }
    }
    function renderBar() {
      regionBar.replaceChildren(...REGIONS.map(r => {
        const b = el('button', 'small' + (state.active === r ? ' primary' : ''), LABEL[r]); b.type = 'button';
        b.onclick = () => { state.active = r; renderBar(); draw(); }; return b;
      }));
      const reg = (state.data && state.data.map.regions || []).find(x => x.region === state.active && (x.kind || 'pressure') === 'pressure');
      const wr = (state.data && state.data.info.weightRegions || []).find(x => x.region === state.active && x.kind === 'pressure');
      dirLine.textContent = (wr && wr.status !== 'ok' ? `⚠ 权重展开失败：${wr.error} · ` : wr && wr.grade ? `展开质量：${wr.grade} · ` : '') + (reg && reg.direction ? `${LABEL[state.active]}：指根→指尖 = ${AXIS[reg.direction.proximalToDistal]}；拇指侧→小指侧 = ${AXIS[reg.direction.radialToUlnar]}；${reg.cells.length} 格 · ${(reg.surfaceFaces || []).length} 个手面` : `${LABEL[state.active]}：没有格子或方向`);
    }
    function cellColor(k, light = 0) {
      const rk = state.cellOf.get(k); if (!rk) return '#1b2735';
      const [region, kind] = rk.split('/'); const c = state.cellInfo.get(k);
      if (kind === 'bend') return `hsl(${HUE[region]},15%,${55 + light}%)`;
      if (!c || !c.along) return `hsl(${HUE[region]},60%,${45 + light}%)`;
      const a = (c.along[0] + c.along[1]) / 2, b = (c.across[0] + c.across[1]) / 2;
      return `hsl(${HUE[region] + ((Math.round(b * 8) % 2) ? 10 : -6)},${60 + 25 * b}%,${30 + 45 * a + light}%)`;
    }
    function geom() { const W = grid.width, H = grid.height; const cs = Math.min((W - 30) / COLS, (H - 20) / ROWS); return { cs, x0: 24, y0: 14 }; }
    function drawGrid() {
      const ctx = grid.getContext('2d'); const W = grid.width, H = grid.height; ctx.fillStyle = '#0f1823'; ctx.fillRect(0, 0, W, H);
      const { cs, x0, y0 } = geom(); ctx.font = `${Math.round(9 * devicePixelRatio)}px system-ui`; ctx.fillStyle = '#7f93a6';
      for (let c = 0; c < COLS; c += 2) ctx.fillText(String(c), x0 + c * cs + 2, y0 - 3);
      for (let r = 0; r < ROWS; r += 2) ctx.fillText(String(r), 2, y0 + (r + .8) * cs);
      for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
        const k = key(r, c), rk = state.cellOf.get(k); const dim = rk && !rk.startsWith(state.active + '/') ? -12 : 0;
        ctx.fillStyle = cellColor(k, dim); ctx.fillRect(x0 + c * cs + 1, y0 + r * cs + 1, cs - 2, cs - 2);
        if (state.hover === k) { ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.strokeRect(x0 + c * cs + 1, y0 + r * cs + 1, cs - 2, cs - 2); }
      }
    }
    function camMatrix(basis) {
      const cy = Math.cos(state.cam.yaw), sy = Math.sin(state.cam.yaw), cp = Math.cos(state.cam.pitch), sp = Math.sin(state.cam.pitch);
      return v => { const x0 = dot(v, basis.x), y0 = dot(v, basis.y), z0 = dot(v, basis.n); const x1 = cy * x0 + sy * z0, z1 = -sy * x0 + cy * z0; return [x1, cp * y0 - sp * z1, sp * y0 + cp * z1]; };
    }
    function drawHand() {
      const ctx = hand.getContext('2d'); const W = hand.width, H = hand.height; ctx.fillStyle = '#0f1823'; ctx.fillRect(0, 0, W, H);
      if (!state.mano) return;
      const R = camMatrix(state.mano.basis), F = Math.min(W, H) * state.cam.dist / .19; const hi = new Set((state.hover && state.cellInfo.get(state.hover)?.faces) || []);
      const out = [];
      for (const p of state.mano.polys) {
        const n = R(p.normal); if (n[2] <= 0) continue; const cam = p.pts.map(q => R(q)); if (cam.some(q => state.cam.dist - q[2] < .02)) continue;
        out.push({ id: p.id, scr: cam.map(q => [W / 2 + F * q[0] / (state.cam.dist - q[2]), H / 2 - F * q[1] / (state.cam.dist - q[2])]), depth: cam.reduce((a, q) => a + state.cam.dist - q[2], 0) / 3, shade: .35 + .65 * n[2] });
      }
      out.sort((a, b) => b.depth - a.depth);
      for (const r of out) {
        const k = state.faceCell.get(r.id); let fill;
        if (hi.has(r.id)) fill = '#fff'; else if (k) fill = cellColor(k, Math.round(-10 + 12 * r.shade)); else { const g = Math.round(70 + 90 * r.shade); fill = `rgb(${g},${g + 4},${g + 8})`; }
        ctx.beginPath(); ctx.moveTo(...r.scr[0]); ctx.lineTo(...r.scr[1]); ctx.lineTo(...r.scr[2]); ctx.closePath(); ctx.fillStyle = fill; ctx.fill(); ctx.strokeStyle = 'rgba(10,16,24,.3)'; ctx.stroke();
      }
      ctx.fillStyle = '#9fb3c4'; ctx.font = `${Math.round(12 * devicePixelRatio)}px system-ui`;
      ctx.fillText('MANO 左手 · ' + (state.cam.yaw === 0 && state.cam.pitch === 0 ? '掌面（拇指在左）' : '自由视角') + ' · 拖动旋转，滚轮缩放', 10 * devicePixelRatio, 18 * devicePixelRatio);
    }
    function draw() { drawGrid(); drawHand(); }
    grid.addEventListener('pointermove', e => {
      const b = grid.getBoundingClientRect(); const { cs, x0, y0 } = geom();
      const c = Math.floor(((e.clientX - b.left) * grid.width / b.width - x0) / cs), r = Math.floor(((e.clientY - b.top) * grid.height / b.height - y0) / cs);
      const k = r >= 0 && r < ROWS && c >= 0 && c < COLS ? key(r, c) : null; if (k === state.hover) return; state.hover = k;
      const rk = k && state.cellOf.get(k), info = k && state.cellInfo.get(k);
      hover.textContent = k ? `行 ${r} 列 ${c} · 字节 ${6 + r * COLS + c} · ${rk ? LABEL[rk.split('/')[0]] + (rk.endsWith('/bend') ? ' · 弯曲通道（不计接触）' : '') + ' · ' + (info ? info.faces.length : 0) + ' 个手面' : '未分配（reserved）'}` : ' ';
      draw();
    });
    grid.addEventListener('pointerleave', () => { state.hover = null; hover.textContent = ' '; draw(); });
    let drag = null;
    hand.addEventListener('pointerdown', e => { hand.setPointerCapture(e.pointerId); drag = { x: e.clientX, y: e.clientY }; });
    hand.addEventListener('pointermove', e => { if (!drag) return; state.cam.yaw += (e.clientX - drag.x) * .01; state.cam.pitch = clamp(state.cam.pitch + (e.clientY - drag.y) * .01, -1.5, 1.5); drag.x = e.clientX; drag.y = e.clientY; drawHand(); });
    hand.addEventListener('pointerup', () => { drag = null; });
    hand.addEventListener('wheel', e => { e.preventDefault(); state.cam.dist = clamp(state.cam.dist * Math.exp(e.deltaY * .001), .2, 2); drawHand(); }, { passive: false });
    function fit(canvas, aspect, minH) { const w = Math.max(200, canvas.clientWidth || 300); const h = Math.max(minH, Math.round(w * aspect)); canvas.style.height = h + 'px'; canvas.width = Math.round(w * devicePixelRatio); canvas.height = Math.round(h * devicePixelRatio); }
    function resize() { if (state.destroyed) return; fit(grid, ROWS / COLS * .92, 220); fit(hand, .9, 240); draw(); }
    const ro = typeof ResizeObserver === 'function' ? new ResizeObserver(resize) : null; if (ro) ro.observe(root);
    load();
    return { reload: load, destroy() { state.destroyed = true; if (ro) ro.disconnect(); root.remove(); } };
  }
  window.EgoHand03GloveMapView = { mount };
})();
