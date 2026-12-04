/* 03 glove touch-map viewer/editor (owner: 03 hand node).
 *
 * window.EgoHand03TouchMap.mount(container, {recordingId, seg, apiBase, token, traceUrl?}) embeds the editor;
 * window.EgoHand03TouchMap.open(opts) shows the same editor in a dialog.
 *
 * Data:
 *  - map (editable): GET/POST {apiBase}/api/hand03/touch-map/<recordingId> (schema ego-03-touch-map-v1,
 *    compare-and-swap with parentSha256; 409 = edited elsewhere). Stores per-site grid cells/bytes and
 *    painted MANO faces (surface.model mano-left-v1.2, MANO_LEFT face indices). 03 (scripts/hand03_touch.py)
 *    uses the cells/bytes on its next run.
 *  - MANO surface (read only): viewer/hand03-mano-surface.json from scripts/hand03_mano_atlas.py: the MANO LEFT
 *    mesh in the 04 Part A reference pose and, per face, the glove cells of the 04 ABC Part A/B atlas
 *    (source04_hand_surface_atlas.mano_tactile_atlas). Unpainted maps show that 04 mapping through the sites' cells.
 *  - trace (read only): hand03-touch-trace.json next to the segment's 03 receipt
 *    (viewer/computed/<seg>/manifest-03-human_emf_clean_v2-30hz.json -> handCleanUrl directory).
 *    It carries the calibration sites, rest baseline, per-receipt baseline residual grid, filtered finger
 *    signal, thresholds, contact, grip phase and the 03 hand frames.
 * The hand is drawn with a plain 2D canvas (no external library). Palm side follows 04: palmar = up x
 * (index - little) for the left hand, so the palm view shows the thumb on the left.
 */
(function () {
  'use strict';
  const SCHEMA = 'ego-03-touch-map-v1';
  const TRACE_SCHEMA = 'ego-03-touch-trace-v1';
  const SURFACE_MODEL = 'mano-left-v1.2';
  // 01's hand mesh (moved 2026-11-30 from viewer/hand03-mano-surface.json; this editor is retired, not mounted)
  const MANO_URL = '/capture-station/calibration/hand-mesh/mano-surface-left-45cc04c95e75.json';
  const MANO_SCHEMA = 'ego-03-mano-touch-surface-v1';
  const POINTER = 'manifest-03-human_emf_clean_v2-30hz.json';
  const FINGERS = ['thumb', 'index', 'middle', 'ring', 'pinky'];
  const FINGER_LABEL = { thumb: '拇指', index: '食指', middle: '中指', ring: '无名指', pinky: '小指' };
  const TOUCH_SITES = FINGERS.flatMap(f => [1, 2, 3].map(k => f + '_' + k));
  const HUE = { thumb: 12, index: 42, middle: 130, ring: 205, pinky: 280 };
  const PHASE_COLOR = { unknown: '#3a4552', approach: '#4b5d70', touch: '#c9a227', loading: '#e0812f', holding: '#3fae6a',
    slip_candidate: '#d6453d', unloading: '#8a6fd1', released: '#5f7f99' };
  const PHASE_LABEL = { unknown: '未知', approach: '接近', touch: '触碰', loading: '加载', holding: '持握',
    slip_candidate: '疑似滑动', unloading: '卸载', released: '松开' };
  const ROWS = 23, COLS = 20;

  // ------------------------------------------------------------------ small helpers
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = a => { const n = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };
  const lerp = (a, b, u) => add(a, mul(sub(b, a), u));
  const fingerOf = id => id.split('_')[0];
  const siteColor = (id, alpha = 1, light = 0) => {
    if (id === 'index_bend') return `hsla(0,0%,${62 + light}%,${alpha})`;
    const k = Number(id.split('_')[1]) || 1;
    return `hsla(${HUE[fingerOf(id)]},${78 - k * 8}%,${44 + k * 9 + light}%,${alpha})`;
  };
  const cellKey = (r, c) => r + ',' + c;
  const byteOf = (r, c) => 6 + r * COLS + c;
  const cellOfByte = b => [Math.floor((b - 6) / COLS), (b - 6) % COLS];
  function decodeB64(text) {
    const s = atob(text || ''); const out = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
    return out;
  }
  function fmt(v, d = 1) { return Number.isFinite(v) ? Number(v).toFixed(d) : '—'; }

  // ------------------------------------------------------------------ MANO surface
  let manoLoad = null;
  function loadMano() {
    if (!manoLoad) manoLoad = fetch(new URL(MANO_URL, document.baseURI), { cache: 'no-store' })
      .then(r => { if (!r.ok) throw Error(MANO_URL + ' ' + r.status); return r.json(); })
      .then(doc => {
        if (doc.schema !== MANO_SCHEMA || doc.model !== SURFACE_MODEL) throw Error('MANO 手面文件格式不符');
        const v = doc.vertices;
        const polys = doc.faces.map((f, i) => {
          const pts = [v[f[0]], v[f[1]], v[f[2]]];
          return { id: i, pts, normal: norm(cross(sub(pts[1], pts[0]), sub(pts[2], pts[0]))), cells: doc.faceCells[i] || [] };
        });
        const fr = doc.frame;
        return { doc, polys, basis: { x: fr.across, y: fr.up, n: fr.palmar } };
      })
      .catch(e => { manoLoad = null; throw e; });
    return manoLoad;
  }
  // Face -> site from the 04 atlas: the site whose cells hold the largest share of the face, if it beats both
  // instrumented non-site skin (e.g. palm cells) and uninstrumented skin.
  function atlasFaces(mano, sites) {
    const own = new Map();
    for (const s of sites.values()) for (const k of s.cells) { const [r, c] = k.split(',').map(Number); own.set(r * COLS + c, s.id); }
    const out = new Map();
    for (const poly of mano.polys) {
      const score = new Map(); let inst = 0, other = 0;
      for (const [cell, w] of poly.cells) { inst += w; const id = own.get(cell); if (id) score.set(id, (score.get(id) || 0) + w); else other += w; }
      let best = null, bw = Math.max(other, 1 - inst);
      for (const [id, w] of score) if (w > bw) { best = id; bw = w; }
      if (best) out.set(poly.id, best);
    }
    return out;
  }

  // ------------------------------------------------------------------ editor
  function mount(container, opts) {
    opts = opts || {};
    const state = {
      recordingId: opts.recordingId, seg: opts.seg, apiBase: opts.apiBase, token: opts.token,
      sites: new Map(), faces: new Map(), parentSha: null, mapExists: false, dirty: false,
      trace: null, residual: null, receipts: 0, t: 0, active: 'index_1', mode: 'rotate', brush: 18,
      cam: { yaw: 0, pitch: 0, dist: .55 }, destroyed: false, preview: null, mano: null, facesSource: 'atlas04', oldSurface: null,
    };
    const root = el('div', 'h03tm');
    root.innerHTML = '';
    // header
    const head = el('div', 'h03tm-head');
    const title = el('div', 'h03tm-title'); title.append(el('strong', null, '03 · 手套触觉映射'), el('span', 'h03tm-sub', (opts.recordingId || '未登记录制') + (opts.seg ? ' · ' + opts.seg : '')));
    const status = el('span', 'h03tm-status', '读取中…');
    const actions = el('div', 'h03tm-actions');
    const btnReload = el('button', 'small', '重新读取'), btnReset = el('button', 'small', '恢复为标定'), btnSave = el('button', 'small primary', '保存映射');
    // 03 is read-only: the tactile layout (regions, cells, direction, hand area) is edited in 01 「设备与标定 → 手套触觉布局」.
    const readOnly = opts.readOnly !== false;
    actions.append(btnReload);
    if (!readOnly) actions.append(btnReset, btnSave);
    head.append(title, status, actions);
    // section 1: raw data and confirmation
    const secInfo = section('原始触觉与映射来源', true); const info = el('div', 'h03tm-info'); secInfo.body.append(info);
    // section 2: editor
    const secEdit = section('映射编辑', true);
    const editGrid = el('div', 'h03tm-edit');
    const handBox = el('div', 'h03tm-hand');
    const handBar = el('div', 'h03tm-bar');
    const modeSel = select(opts.readOnly !== false ? [['rotate', '旋转查看']] : [['rotate', '旋转查看'], ['paint', '涂刷到当前位点'], ['erase', '擦除']], 'rotate', v => { state.mode = v; canvas3d.dataset.mode = v; });
    const brush = el('input'); brush.type = 'range'; brush.min = '4'; brush.max = '60'; brush.value = String(state.brush); brush.oninput = () => { state.brush = Number(brush.value); };
    const btnView = el('button', 'small', '正视掌面'); btnView.onclick = () => { state.cam.yaw = 0; state.cam.pitch = 0; state.cam.dist = .55; draw3d(); };
    const btnBack = el('button', 'small', '手背'); btnBack.onclick = () => { state.cam.yaw = Math.PI; state.cam.pitch = 0; draw3d(); };
    const btnAtlas = el('button', 'small', '手面恢复为 04 映射');
    btnAtlas.onclick = () => { if (!state.mano) return; state.facesSource = 'atlas04'; markDirty(); renderSites(); draw3d(); };
    handBar.append(labelled('操作', modeSel), btnView, btnBack);
    if (!readOnly) handBar.append(labelled('笔刷', brush), btnAtlas);
    // The 01 tactile layout of this recording, read only (same component as the 01 editor).
    const layoutBox = el('div', 'h03tm-layout');
    if (readOnly) {
      // The 01 glove touch map this recording uses (glove_touch_maps.resolve), read only, with 03's cell placement.
      const script = document.querySelector('script[data-glove-map-view]') || Object.assign(document.createElement('script'), { src: 'viewer/hand03-glove-map-view.js?v=2' });
      script.dataset.gloveMapView = '1';
      const mountView = () => { if (window.EgoHand03GloveMapView && !state.destroyed) { const host = el('div'); layoutBox.append(host); window.EgoHand03GloveMapView.mount(host, { recordingId: opts.recordingId }); } };
      if (window.EgoHand03GloveMapView) mountView(); else { script.addEventListener('load', mountView, { once: true }); if (!script.isConnected) document.head.append(script); }
    }
    const canvas3d = el('canvas', 'h03tm-canvas3d'); canvas3d.dataset.mode = 'rotate';
    const handNote = el('p', 'h03tm-note', 'MANO 左手（04 Part A 参考姿态）。左键拖动旋转（涂刷模式下右键拖动旋转），滚轮缩放。手面按位点上色，亮度为当前时刻该位点的残差计数。未涂刷时显示 04 ABC Part A/B 的手套—皮肤映射（按格子换算到位点）；浅蓝为有传感格但不属于任何位点的皮肤（如掌心）。');
    handBox.append(handBar, canvas3d, handNote);
    const side = el('div', 'h03tm-side');
    const siteList = el('div', 'h03tm-sites');
    const gridWrap = el('div', 'h03tm-gridwrap'); const canvasGrid = el('canvas', 'h03tm-grid');
    const gridNote = el('p', 'h03tm-note', '23×20 原始网格（数值为减去静置基线后的残差）。选中位点后点击或拖动格子：加入当前位点；按住 Shift 或在擦除模式下移除。');
    const hover = el('div', 'h03tm-hover', ' ');
    gridWrap.append(canvasGrid, hover, gridNote);
    side.append(siteList, gridWrap);
    editGrid.append(handBox, side); secEdit.body.append(editGrid);
    // section 3: timeline
    const secTime = section('时间轴 · 残差、滤波信号、阈值、接触与手张合阶段（hand_aperture_phase，不是持握判定）', true);
    const timeBar = el('div', 'h03tm-bar');
    const slider = el('input', 'h03tm-slider'); slider.type = 'range'; slider.min = '0'; slider.max = '0'; slider.value = '0';
    const timeLabel = el('span', 'h03tm-time', '—');
    timeBar.append(slider, timeLabel);
    const canvasTime = el('canvas', 'h03tm-timeline');
    const legend = el('div', 'h03tm-legend');
    secTime.body.append(timeBar, canvasTime, legend);
    // opts.parts = {info, editor, timeline}: place the three parts into separate (already collapsible) hosts.
    const parts = opts.parts && opts.parts.info && opts.parts.editor && opts.parts.timeline ? opts.parts : null;
    const wrappers = [root];
    if (parts) {
      const infoRoot = el('div', 'h03tm h03tm-part'), timeRoot = el('div', 'h03tm h03tm-part');
      infoRoot.append(info); root.append(head, editGrid); timeRoot.append(timeBar, canvasTime, legend);
      parts.info.replaceChildren(infoRoot); parts.editor.replaceChildren(root); parts.timeline.replaceChildren(timeRoot);
      wrappers.push(infoRoot, timeRoot);
    } else {
      root.append(head, secInfo.node, secEdit.node, secTime.node);
      container.replaceChildren(root);
    }
    if (readOnly) (parts ? root : secEdit.body).append(layoutBox);

    function section(name, open) {
      const node = el('details', 'h03tm-section'); node.open = open; const sum = el('summary', null, name); const body = el('div', 'h03tm-body');
      node.append(sum, body); return { node, body };
    }
    function select(options, value, onchange) {
      const s = el('select'); for (const [v, t] of options) { const o = el('option', null, t); o.value = v; s.append(o); }
      s.value = value; s.onchange = () => onchange(s.value); return s;
    }
    function labelled(text, control) { const l = el('label', 'h03tm-field'); l.append(el('span', null, text), control); return l; }
    function setStatus(text, kind) { status.textContent = text; status.dataset.kind = kind || ''; }

    // -------------------------------------------------------------- data loading
    async function api(method, body) {
      if (!state.apiBase || !state.token) throw Error('本地计算服务未连接（缺少 apiBase/token）');
      const options = { method, headers: { Authorization: 'Bearer ' + state.token }, cache: 'no-store' };
      if (body) { options.headers['Content-Type'] = 'application/json'; options.body = JSON.stringify(body); }
      const res = await fetch(state.apiBase + '/api/hand03/touch-map/' + encodeURIComponent(state.recordingId), options);
      let data = null; try { data = await res.json(); } catch (_) { /* empty */ }
      if (!res.ok) { const e = Error((data && data.error) || ('请求失败 ' + res.status)); e.status = res.status; e.data = data; throw e; }
      return data;
    }
    async function json(url) { const r = await fetch(new URL(url, document.baseURI), { cache: 'no-store' }); if (!r.ok) throw Error(url + ' ' + r.status); return r.json(); }
    async function loadTrace() {
      if (opts.traceUrl) return json(opts.traceUrl);
      if (!state.seg) return null;
      const pointer = await json('viewer/computed/' + state.seg + '/' + POINTER);
      const url = String(pointer.handCleanUrl || '');
      if (!url.startsWith('viewer/computed/' + state.seg + '/versions/') || url.includes('..')) throw Error('03 指针路径异常');
      return json(url.replace(/[^/]+$/, 'hand03-touch-trace.json'));
    }
    function sitesFrom(list) {
      const out = new Map();
      for (const s of list || []) {
        const cells = new Set();
        for (const c of s.cells || (s.bytes || []).map(cellOfByte)) cells.add(cellKey(c[0], c[1]));
        out.set(s.id, { id: s.id, finger: s.finger, role: s.role || 'touch', cells });
      }
      return out;
    }
    function facesFrom(surface) {
      const out = new Map();
      for (const [site, ids] of Object.entries((surface && surface.faces) || {})) for (const id of ids) if (Number.isInteger(id)) out.set(id, site);
      return out;
    }
    async function reload() {
      setStatus('读取中…');
      let map = null, traceError = null;
      try { state.trace = await loadTrace(); } catch (e) { state.trace = null; traceError = e.message; }
      try { state.mano = await loadMano(); } catch (e) { state.mano = null; traceError = (traceError ? traceError + '；' : '') + 'MANO 手面读取失败：' + e.message; }
      if (state.trace && state.trace.schema !== TRACE_SCHEMA) { traceError = '触觉处理记录格式不符'; state.trace = null; }
      try {
        if (state.recordingId) { const got = await api('GET'); state.parentSha = got.sha256; state.mapExists = !!got.exists; map = got.map; state.mapVersion = (map && Number(map.version)) || 0; }
      } catch (e) { setStatus('映射读取失败：' + e.message, 'error'); }
      const calib = state.trace && state.trace.calibration && state.trace.calibration.touchSites;
      state.sites = sitesFrom(map ? map.sites : calib);
      const surf = map && map.surface;
      state.oldSurface = surf && surf.model !== SURFACE_MODEL ? surf.model : null;
      if (surf && surf.model === SURFACE_MODEL && surf.source === 'operator_painted') { state.faces = facesFrom(surf); state.facesSource = 'edited'; }
      else { state.facesSource = 'atlas04'; state.faces = state.mano ? atlasFaces(state.mano, state.sites) : new Map(); }
      state.dirty = false;
      const tr = state.trace && state.trace.receipts;
      state.residual = tr ? decodeB64(tr.residualB64) : null;
      state.receipts = tr ? tr.timeS.length : 0;
      slider.max = String(Math.max(0, state.receipts - 1)); state.t = Math.min(state.t, Math.max(0, state.receipts - 1)); slider.value = String(state.t);
      computePreview(); renderInfo(traceError); renderSites(); resize();
      if (!state.sites.size) setStatus(traceError ? '尚无该片段的 03 触觉处理记录（需用新版 03 重新计算）' : '没有可编辑的位点', 'warn');
      else if (status.dataset.kind !== 'error') setStatus(state.mapExists ? '已读取编辑后的映射' : '未编辑 · 显示录制标定的位点', '');
    }

    // -------------------------------------------------------------- derived values
    function computePreview() {
      // Unfiltered per-site and per-finger counts recomputed from the residual grid with the edited cells.
      if (!state.residual || !state.receipts) { state.preview = null; return; }
      const n = state.receipts, site = {};
      for (const id of TOUCH_SITES) {
        const s = state.sites.get(id); const arr = new Float32Array(n);
        const idx = s ? [...s.cells].map(k => { const [r, c] = k.split(',').map(Number); return r * COLS + c; }) : [];
        if (idx.length) for (let i = 0; i < n; i++) { let m = 0; const o = i * ROWS * COLS; for (const j of idx) { const v = state.residual[o + j]; if (v > m) m = v; } arr[i] = m; }
        site[id] = arr;
      }
      const finger = FINGERS.map(f => { const a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = Math.max(site[f + '_1'][i], site[f + '_2'][i], site[f + '_3'][i]); return a; });
      state.preview = { site, finger };
    }
    function scaleOf(f) {
      const th = state.trace && state.trace.thresholds;
      const p95 = th ? th.p95[f] : 0, enter = th ? th.enter[f] : 8;
      return Math.max(p95 * 1.15, enter * 1.6, 12);
    }
    function currentTime() { const tr = state.trace && state.trace.receipts; return tr && tr.timeS.length ? tr.timeS[state.t] : NaN; }
    function markDirty() {
      state.dirty = true; setStatus('有未保存的修改', 'warn');
      if (state.facesSource === 'atlas04' && state.mano) state.faces = atlasFaces(state.mano, state.sites);
      computePreview();
    }

    // -------------------------------------------------------------- info
    function renderInfo(traceError) {
      info.replaceChildren();
      const t = state.trace; const rows = [];
      if (t) {
        const c = t.calibration || {}, s = t.source || {};
        rows.push(['标定文件', (c.path || '—') + ' · sha256 ' + String(c.sha256 || '').slice(0, 12)]);
        rows.push(['位点来源', String(s.touch_sites_source || '—') + (t.touchMap && t.touchMap.status === 'applied' ? '（本次计算使用编辑后的映射 ' + String(t.touchMap.sha256 || '').slice(0, 12) + '）' : '')]);
        rows.push(['确认状态', '通道映射：' + (s.touch_channel_map_source || '—') + '；位置映射：' + (s.position_mapping || '—') + '；位点：未明确确认']);
        rows.push(['静置基线', String(c.baselineSource || '—') + '（逐格原始计数，非牛顿）']);
        rows.push(['时钟', String((s.clock && s.clock.mapping) || '—') + ' · 窗口 ' + ((s.clock && s.clock.windowS) || []).map(v => fmt(v, 3)).join('–') + ' s']);
        rows.push(['采样', (s.packets ?? '—') + ' 包 · 去重后 ' + (state.receipts || 0) + ' 次接收 · 匹配 03 帧 ' + (s.matchedFrames ?? '—') + '/' + (s.frames ?? '—')]);
        rows.push(['规则', String(t.rules || '—') + ' · 80 ms 因果中值，进入 max(8, 0.12·P95)，退出 max(4, 0.06·P95)，驻留 100 ms']);
        if (t.touchMap && t.touchMap.status === 'rejected') rows.push(['映射文件', '未采用：' + (t.touchMap.reason || '')]);
      } else rows.push(['03 处理记录', traceError ? '未找到（' + traceError + '）。用新版 03 重新计算该片段后可查看。' : '—']);
      rows.push(['映射文件', state.mapExists ? 'viewer/hand03-touch-map/' + state.recordingId + '.json · sha256 ' + String(state.parentSha || '').slice(0, 12) : '尚未编辑（保存后生成）']);
      const ms = state.mano && state.mano.doc.source;
      rows.push(['手面模型', state.mano ? 'MANO v1.2 左手 · 手面区域' + (state.facesSource === 'edited' ? '为人工涂刷' : '取自 04 ABC Part A/B 手套映射（' + String(ms.aInput || '') + ' · atlas ' + String(ms.atlasCodeSha256 || '').slice(0, 12) + '）') : '未读取']);
      if (state.oldSurface) rows.push(['旧手面', '映射文件里的 ' + state.oldSurface + ' 手面区域已不再使用；保存后改为 MANO 面。']);
      const dl = el('dl', 'h03tm-dl');
      for (const [k, v] of rows) dl.append(el('dt', null, k), el('dd', null, v));
      info.append(dl);
      if (t && t.thresholds) {
        const table = el('table', 'h03tm-table'); const hr = el('tr');
        ['', ...FINGERS.map(f => FINGER_LABEL[f])].forEach(x => hr.append(el('th', null, x)));
        table.append(hr);
        for (const [label, key, d] of [['P95', 'p95', 0], ['进入阈值', 'enter', 2], ['退出阈值', 'exit', 2]]) {
          const tr = el('tr'); tr.append(el('th', null, label)); t.thresholds[key].forEach(v => tr.append(el('td', null, fmt(v, d)))); table.append(tr);
        }
        info.append(table);
      }
      info.append(el('p', 'h03tm-note', '保存的映射在下一次 03 计算时生效；结果的指针与回执会记录所用映射的 sha256。计数为相对残差，不是力。'));
    }

    // -------------------------------------------------------------- sites list
    function renderSites() {
      siteList.replaceChildren();
      const faceCount = {}; for (const s of state.faces.values()) faceCount[s] = (faceCount[s] || 0) + 1;
      for (const f of FINGERS) {
        const group = el('div', 'h03tm-sitegroup'); group.append(el('span', 'h03tm-finger', FINGER_LABEL[f]));
        for (const id of [f + '_1', f + '_2', f + '_3'].concat(f === 'index' ? ['index_bend'] : [])) {
          const s = state.sites.get(id); const b = el('button', 'h03tm-site' + (state.active === id ? ' active' : ''));
          b.type = 'button'; b.style.setProperty('--site', siteColor(id));
          b.title = id + (id === 'index_bend' ? '（弯曲通道，不计接触）' : '');
          b.append(el('i'), el('span', null, id.replace(f + '_', '') === 'bend' ? '弯曲' : id.split('_')[1]),
            el('small', null, (s ? s.cells.size : 0) + '格·' + (faceCount[id] || 0) + '面'));
          b.onclick = () => { state.active = id; renderSites(); drawGrid(); };
          group.append(b);
        }
        siteList.append(group);
      }
      const tools = el('div', 'h03tm-sitetools');
      const clearFaces = el('button', 'small', '清除当前位点手面区域');
      clearFaces.onclick = () => { state.facesSource = 'edited'; for (const [k, v] of [...state.faces]) if (v === state.active) state.faces.delete(k); markDirty(); renderSites(); draw3d(); };
      tools.append(el('span', 'h03tm-note', '当前位点：' + state.active), clearFaces);
      siteList.append(tools);
    }

    // -------------------------------------------------------------- 3D hand
    let rendered = [];
    function camMatrix(basis) {
      // Hand frame (x across, y up, z palm normal) rotated by yaw (about y) and pitch (about x).
      const cy = Math.cos(state.cam.yaw), sy = Math.sin(state.cam.yaw), cp = Math.cos(state.cam.pitch), sp = Math.sin(state.cam.pitch);
      return v => {
        const x0 = dot(v, basis.x), y0 = dot(v, basis.y), z0 = dot(v, basis.n);
        const x1 = cy * x0 + sy * z0, z1 = -sy * x0 + cy * z0;
        return [x1, cp * y0 - sp * z1, sp * y0 + cp * z1];
      };
    }
    function draw3d() {
      const ctx = canvas3d.getContext('2d'); const W = canvas3d.width, H = canvas3d.height; if (!W || !H) return;
      ctx.fillStyle = '#0f1823'; ctx.fillRect(0, 0, W, H);
      if (!state.mano) { rendered = []; ctx.fillStyle = '#9fb3c4'; ctx.font = `${Math.round(12 * devicePixelRatio)}px system-ui`; ctx.fillText('MANO 手面未读取', 10 * devicePixelRatio, 18 * devicePixelRatio); return; }
      const { polys, basis } = state.mano; const center = [0, 0, 0];
      const R = camMatrix(basis); const F = Math.min(W, H) * state.cam.dist / .19;
      const tr = state.trace && state.trace.receipts; const act = {};
      if (state.preview) for (const id of TOUCH_SITES) act[id] = clamp(state.preview.site[id][state.t] / scaleOf(FINGERS.indexOf(fingerOf(id))), 0, 1);
      rendered = [];
      for (const poly of polys) {
        const n = R(poly.normal); if (n[2] <= 0) continue;
        const cam = poly.pts.map(p => R(sub(p, center)));
        const depth = cam.reduce((a, q) => a + (state.cam.dist - q[2]), 0) / cam.length;
        if (cam.some(q => state.cam.dist - q[2] < .02)) continue;
        const scr = cam.map(q => [W / 2 + F * q[0] / (state.cam.dist - q[2]), H / 2 - F * q[1] / (state.cam.dist - q[2])]);
        rendered.push({ id: poly.id, scr, depth, shade: .35 + .65 * n[2], inst: poly.cells.length > 0 });
      }
      rendered.sort((a, b) => b.depth - a.depth);
      for (const r of rendered) {
        const site = state.faces.get(r.id);
        let fill;
        if (site) { const a = act[site] || 0; fill = siteColor(site, 1, Math.round(-18 + 30 * a + 10 * r.shade)); }
        else if (r.inst) { const g = Math.round(70 + 90 * r.shade); fill = `rgb(${g - 8},${g + 10},${g + 34})`; }
        else { const g = Math.round(70 + 90 * r.shade); fill = `rgb(${g},${g + 4},${g + 8})`; }
        ctx.beginPath(); ctx.moveTo(r.scr[0][0], r.scr[0][1]); for (let i = 1; i < r.scr.length; i++) ctx.lineTo(r.scr[i][0], r.scr[i][1]); ctx.closePath();
        ctx.fillStyle = fill; ctx.fill(); ctx.strokeStyle = 'rgba(10,16,24,.35)'; ctx.lineWidth = 1; ctx.stroke();
      }
      ctx.fillStyle = '#9fb3c4'; ctx.font = `${Math.round(12 * devicePixelRatio)}px system-ui`; ctx.textAlign = 'left';
      ctx.fillText('MANO 左手 · ' + (state.cam.pitch === 0 && state.cam.yaw === 0 ? '掌面（拇指在左）' : state.cam.pitch === 0 && Math.abs(state.cam.yaw - Math.PI) < 1e-9 ? '手背' : '自由视角') + (tr ? ' · t=' + fmt(currentTime(), 3) + ' s' : ''), 10 * devicePixelRatio, 18 * devicePixelRatio);
    }
    function inside(pt, poly) {
      let sign = 0;
      for (let i = 0; i < poly.length; i++) {
        const a = poly[i], b = poly[(i + 1) % poly.length];
        const c = (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0]);
        if (c !== 0) { if (sign && Math.sign(c) !== sign) return false; sign = Math.sign(c); }
      }
      return true;
    }
    function paintAt(x, y, erase) {
      if (readOnly) return;
      let hit = null;
      for (let i = rendered.length - 1; i >= 0; i--) if (inside([x, y], rendered[i].scr)) { hit = rendered[i]; break; }
      if (!hit) return;
      const rad = state.brush * devicePixelRatio; let changed = false;
      for (const r of rendered) {
        const cx = r.scr.reduce((a, p) => a + p[0], 0) / r.scr.length, cy = r.scr.reduce((a, p) => a + p[1], 0) / r.scr.length;
        if (r !== hit && (Math.hypot(cx - x, cy - y) > rad || r.depth > hit.depth + .025)) continue;
        if (erase) { if (state.faces.get(r.id) === state.active || (state.faces.has(r.id) && state.mode === 'erase')) { state.faces.delete(r.id); changed = true; } }
        else if (state.faces.get(r.id) !== state.active) { state.faces.set(r.id, state.active); changed = true; }
      }
      if (changed) { state.facesSource = 'edited'; markDirty(); draw3d(); }
    }
    let drag = null;
    canvas3d.addEventListener('contextmenu', e => e.preventDefault());
    canvas3d.addEventListener('pointerdown', e => {
      canvas3d.setPointerCapture(e.pointerId);
      const paint = state.mode !== 'rotate' && e.button === 0;
      drag = { x: e.clientX, y: e.clientY, paint, erase: state.mode === 'erase' || e.shiftKey };
      if (paint) { const b = canvas3d.getBoundingClientRect(); paintAt((e.clientX - b.left) * canvas3d.width / b.width, (e.clientY - b.top) * canvas3d.height / b.height, drag.erase); }
    });
    canvas3d.addEventListener('pointermove', e => {
      if (!drag) return;
      if (drag.paint) { const b = canvas3d.getBoundingClientRect(); paintAt((e.clientX - b.left) * canvas3d.width / b.width, (e.clientY - b.top) * canvas3d.height / b.height, drag.erase); return; }
      state.cam.yaw += (e.clientX - drag.x) * .01; state.cam.pitch = clamp(state.cam.pitch + (e.clientY - drag.y) * .01, -1.5, 1.5);
      drag.x = e.clientX; drag.y = e.clientY; draw3d();
    });
    canvas3d.addEventListener('pointerup', () => { drag = null; renderSites(); drawGrid(); drawTime(); });
    canvas3d.addEventListener('wheel', e => { e.preventDefault(); state.cam.dist = clamp(state.cam.dist * Math.exp(e.deltaY * .001), .2, 2); draw3d(); }, { passive: false });

    // -------------------------------------------------------------- grid
    function cellOwner() { const own = new Map(); for (const s of state.sites.values()) for (const k of s.cells) own.set(k, s.id); return own; }
    let gridGeom = null;
    function drawGrid() {
      const ctx = canvasGrid.getContext('2d'); const W = canvasGrid.width, H = canvasGrid.height; if (!W) return;
      ctx.fillStyle = '#0f1823'; ctx.fillRect(0, 0, W, H);
      const pad = 22 * devicePixelRatio, cs = Math.min((W - pad - 4) / COLS, (H - pad - 4) / ROWS);
      gridGeom = { pad, cs };
      const own = cellOwner(); const frame = state.residual ? state.t * ROWS * COLS : -1;
      ctx.font = `${Math.round(9 * devicePixelRatio)}px system-ui`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
        const x = pad + c * cs, y = pad + r * cs; const v = frame >= 0 ? state.residual[frame + r * COLS + c] : 0;
        const vendor = (r <= 14 && c >= 4) || r >= 17;
        const heat = clamp(Math.log1p(v) / Math.log1p(255), 0, 1);
        ctx.fillStyle = vendor ? `hsl(${50 - 50 * heat},${heat ? 85 : 0}%,${10 + 50 * heat}%)` : '#0a1119';
        ctx.fillRect(x + .5, y + .5, cs - 1, cs - 1);
        const site = own.get(cellKey(r, c));
        if (site) { ctx.strokeStyle = siteColor(site); ctx.lineWidth = (site === state.active ? 3 : 1.6) * devicePixelRatio; ctx.strokeRect(x + 2, y + 2, cs - 4, cs - 4); }
        if (v >= 4 && cs > 14 * devicePixelRatio) { ctx.fillStyle = heat > .55 ? '#111' : '#dfe8ee'; ctx.fillText(String(v), x + cs / 2, y + cs / 2); }
      }
      ctx.fillStyle = '#7f93a5';
      for (let c = 0; c < COLS; c += 2) ctx.fillText(String(c), pad + c * cs + cs / 2, pad / 2);
      ctx.textAlign = 'right';
      for (let r = 0; r < ROWS; r += 2) ctx.fillText(String(r), pad - 4, pad + r * cs + cs / 2);
      ctx.textAlign = 'left'; ctx.fillStyle = '#9fb3c4';
      ctx.fillText('掌 0–14 行', pad + 4 * cs, pad + 15.5 * cs);
      const cols = { thumb: 0, index: 4, middle: 8, ring: 12, pinky: 16 };
      for (const f of FINGERS) ctx.fillText(FINGER_LABEL[f], pad + cols[f] * cs + 2, pad + 16.5 * cs);
    }
    function gridCell(e) {
      if (!gridGeom) return null; const b = canvasGrid.getBoundingClientRect();
      const x = (e.clientX - b.left) * canvasGrid.width / b.width, y = (e.clientY - b.top) * canvasGrid.height / b.height;
      const c = Math.floor((x - gridGeom.pad) / gridGeom.cs), r = Math.floor((y - gridGeom.pad) / gridGeom.cs);
      return r >= 0 && r < ROWS && c >= 0 && c < COLS ? [r, c] : null;
    }
    let gridDrag = null;
    function editCell(rc, remove) {
      if (readOnly) return;
      const key = cellKey(rc[0], rc[1]); let changed = false;
      const site = state.sites.get(state.active) || (() => { const s = { id: state.active, finger: fingerOf(state.active), role: state.active === 'index_bend' ? 'bend' : 'touch', cells: new Set() }; state.sites.set(state.active, s); return s; })();
      if (remove) { if (site.cells.delete(key)) changed = true; }
      else if (!site.cells.has(key)) { for (const s of state.sites.values()) s.cells.delete(key); site.cells.add(key); changed = true; }
      if (changed) { markDirty(); drawGrid(); }
    }
    canvasGrid.addEventListener('pointerdown', e => { const rc = gridCell(e); if (!rc) return; canvasGrid.setPointerCapture(e.pointerId); gridDrag = { remove: e.shiftKey || state.mode === 'erase' }; editCell(rc, gridDrag.remove); });
    canvasGrid.addEventListener('pointermove', e => {
      const rc = gridCell(e);
      if (rc) {
        const own = cellOwner().get(cellKey(rc[0], rc[1]));
        const v = state.residual ? state.residual[state.t * ROWS * COLS + rc[0] * COLS + rc[1]] : null;
        hover.textContent = `行 ${rc[0]} 列 ${rc[1]} · 字节 ${byteOf(rc[0], rc[1])}` + (v != null ? ` · 残差 ${v}` : '') + (own ? ' · ' + own : ' · 未分配');
      }
      if (gridDrag && rc) editCell(rc, gridDrag.remove);
    });
    canvasGrid.addEventListener('pointerup', () => { if (gridDrag) { gridDrag = null; renderSites(); drawTime(); draw3d(); } });

    // -------------------------------------------------------------- timeline
    function drawTime() {
      const ctx = canvasTime.getContext('2d'); const W = canvasTime.width, H = canvasTime.height; if (!W) return;
      ctx.fillStyle = '#0f1823'; ctx.fillRect(0, 0, W, H);
      const tr = state.trace && state.trace.receipts; const dpr = devicePixelRatio;
      if (!tr || !tr.timeS.length) { ctx.fillStyle = '#9fb3c4'; ctx.font = `${13 * dpr}px system-ui`; ctx.fillText('没有该片段的触觉处理记录。', 12 * dpr, 24 * dpr); timeLabel.textContent = '—'; return; }
      const n = tr.timeS.length, t0 = tr.timeS[0], t1 = tr.timeS[n - 1], left = 64 * dpr, right = W - 8 * dpr;
      const X = t => left + (right - left) * (t - t0) / Math.max(t1 - t0, 1e-6);
      const phaseH = 16 * dpr, rowH = (H - phaseH - 22 * dpr) / 5;
      ctx.font = `${11 * dpr}px system-ui`;
      FINGERS.forEach((f, k) => {
        const y0 = 4 * dpr + k * rowH, y1 = y0 + rowH - 4 * dpr, S = scaleOf(k), Y = v => y1 - (y1 - y0) * clamp(v / S, 0, 1.05);
        ctx.fillStyle = '#131f2c'; ctx.fillRect(left, y0, right - left, y1 - y0);
        for (let i = 0; i < n; i++) if (tr.contact[i][k]) { ctx.fillStyle = `hsla(${HUE[f]},70%,45%,.28)`; ctx.fillRect(X(tr.timeS[i]), y0, Math.max(1, X(tr.timeS[Math.min(n - 1, i + 1)]) - X(tr.timeS[i])), y1 - y0); }
        for (let i = 0; i < n; i++) if (tr.nearSat && tr.nearSat[i][k]) { ctx.fillStyle = '#ff5a4e'; ctx.fillRect(X(tr.timeS[i]), y0, Math.max(1, dpr), 3 * dpr); }
        const th = state.trace.thresholds;
        for (const [v, color] of [[th.enter[k], '#e9c46a'], [th.exit[k], '#7aa6c2']]) { ctx.strokeStyle = color; ctx.setLineDash([4 * dpr, 3 * dpr]); ctx.beginPath(); ctx.moveTo(left, Y(v)); ctx.lineTo(right, Y(v)); ctx.stroke(); }
        ctx.setLineDash([]);
        if (state.preview) {
          for (const id of [f + '_1', f + '_2', f + '_3']) {
            ctx.strokeStyle = siteColor(id, .7); ctx.lineWidth = 1 * dpr; ctx.beginPath();
            const a = state.preview.site[id]; for (let i = 0; i < n; i++) { const x = X(tr.timeS[i]), y = Y(a[i]); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); } ctx.stroke();
          }
        }
        ctx.strokeStyle = '#f2f6f9'; ctx.lineWidth = 1.6 * dpr; ctx.beginPath();
        for (let i = 0; i < n; i++) { const x = X(tr.timeS[i]), y = Y(tr.fingerFiltered[i][k]); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); } ctx.stroke();
        ctx.fillStyle = '#c9d6e2'; ctx.textAlign = 'right'; ctx.fillText(FINGER_LABEL[f], left - 6 * dpr, (y0 + y1) / 2 + 4 * dpr);
        ctx.fillStyle = '#6f8396'; ctx.fillText(String(Math.round(S)), left - 6 * dpr, y0 + 9 * dpr);
      });
      const yp = H - phaseH - 18 * dpr; const names = state.trace.phaseNames || [];
      for (let i = 0; i < n; i++) { const name = names[tr.phase[i]] || 'unknown'; ctx.fillStyle = PHASE_COLOR[name] || '#333'; ctx.fillRect(X(tr.timeS[i]), yp, Math.max(1, X(tr.timeS[Math.min(n - 1, i + 1)]) - X(tr.timeS[i])), phaseH); }
      ctx.fillStyle = '#c9d6e2'; ctx.textAlign = 'right'; ctx.fillText('阶段', left - 6 * dpr, yp + phaseH - 4 * dpr);
      ctx.textAlign = 'center'; ctx.fillStyle = '#7f93a5';
      for (let s = Math.ceil(t0); s <= t1; s += 1) ctx.fillText(fmt(s, 0) + ' s', X(s), H - 4 * dpr);
      const xc = X(tr.timeS[state.t]); ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5 * dpr; ctx.beginPath(); ctx.moveTo(xc, 0); ctx.lineTo(xc, H - 14 * dpr); ctx.stroke();
      const k = tr.phase[state.t]; const name = names[k] || '';
      timeLabel.textContent = `${fmt(tr.timeS[state.t], 3)} s · 接收 ${state.t + 1}/${n} · ${PHASE_LABEL[name] || name} · ` +
        FINGERS.map((f, j) => FINGER_LABEL[f] + ' ' + fmt(tr.fingerFiltered[state.t][j], 0) + (tr.contact[state.t][j] ? '●' : '')).join('  ');
      drawTime.geom = { left, right, t0, t1 };
    }
    function setTime(i) { state.t = clamp(i | 0, 0, Math.max(0, state.receipts - 1)); slider.value = String(state.t); drawTime(); drawGrid(); draw3d(); }
    slider.oninput = () => setTime(Number(slider.value));
    let timeDrag = false;
    function timeAt(e) {
      const g = drawTime.geom; const tr = state.trace && state.trace.receipts; if (!g || !tr) return;
      const b = canvasTime.getBoundingClientRect(); const x = (e.clientX - b.left) * canvasTime.width / b.width;
      const t = g.t0 + (g.t1 - g.t0) * clamp((x - g.left) / (g.right - g.left), 0, 1);
      let lo = 0, hi = tr.timeS.length - 1; while (lo < hi) { const m = (lo + hi) >> 1; if (tr.timeS[m] < t) lo = m + 1; else hi = m; }
      setTime(lo);
    }
    canvasTime.addEventListener('pointerdown', e => { timeDrag = true; canvasTime.setPointerCapture(e.pointerId); timeAt(e); });
    canvasTime.addEventListener('pointermove', e => { if (timeDrag) timeAt(e); });
    canvasTime.addEventListener('pointerup', () => { timeDrag = false; });
    legend.replaceChildren(...[['白线', '滤波后手指信号（本次计算）'], ['细彩线', '各位点残差（按当前编辑即时预览，未滤波）'], ['黄虚线', '进入阈值'], ['蓝虚线', '退出阈值'], ['色带', '接触区间'], ['红点', '近饱和 ≥250']]
      .map(([a, b]) => { const s = el('span'); s.append(el('b', null, a), document.createTextNode(' ' + b)); return s; }),
      ...Object.keys(PHASE_COLOR).map(k => { const s = el('span', 'h03tm-phase'); const i = el('i'); i.style.background = PHASE_COLOR[k]; s.append(i, document.createTextNode(PHASE_LABEL[k])); return s; }));

    // -------------------------------------------------------------- save / reset
    function mapBody() {
      const sites = [...state.sites.values()].map(s => {
        const cells = [...s.cells].map(k => k.split(',').map(Number)).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
        return { id: s.id, finger: s.finger || fingerOf(s.id), role: s.role || 'touch', cells, bytes: cells.map(([r, c]) => byteOf(r, c)) };
      }).sort((a, b) => a.id.localeCompare(b.id));
      const faces = {}; for (const [face, site] of state.faces) (faces[site] = faces[site] || []).push(face);
      for (const k of Object.keys(faces)) faces[k].sort((a, b) => a - b);
      const c = (state.trace && state.trace.calibration) || {};
      return { schema: SCHEMA, recordingId: state.recordingId, version: (state.mapVersion || 0) + 1, parentSha256: state.parentSha || null,
        status: 'operator_confirmed', handedness: 'left', editor: 'hand03-touch-map.js v2',
        updatedAt: new Date().toISOString(), basedOnCalibrationSha256: c.sha256 || null, baselineSource: c.baselineSource || null,
        baselineFile: c.path || null, sites,
        surface: { model: SURFACE_MODEL, source: state.facesSource === 'edited' ? 'operator_painted' : '04_abc_atlas_default',
          atlas: state.mano ? { url: MANO_URL, aInput: state.mano.doc.source.aInput, manoSurfaceSha256: state.mano.doc.source.manoSurfaceSha256,
            atlasCodeSha256: state.mano.doc.source.atlasCodeSha256 } : null, faces },
        note: 'Cells are 23x20 pressure grid cells (byte = 6 + row*20 + col). Surface faces are MANO_LEFT v1.2 face indices. Counts are relative, not newtons.' };
    }
    btnSave.onclick = async () => {
      const missing = TOUCH_SITES.filter(id => !(state.sites.get(id) && state.sites.get(id).cells.size));
      if (missing.length) { setStatus('每个触觉位点至少需要一个格子：' + missing.join('、'), 'error'); return; }
      btnSave.disabled = true; setStatus('保存中…');
      try {
        const res = await api('POST', { parentSha256: state.parentSha, map: mapBody() });
        state.parentSha = res.sha256; state.mapExists = true; state.dirty = false; state.mapVersion = (state.mapVersion || 0) + 1;
        setStatus('已保存 · ' + res.sha256.slice(0, 12) + ' · 重新计算 03 后生效', 'ok'); renderInfo();
      } catch (e) {
        if (e.status === 409) setStatus('映射已被其他编辑修改，请先点“重新读取”（会放弃本地未保存修改）后再编辑保存。', 'error');
        else setStatus('保存失败：' + e.message, 'error');
      } finally { btnSave.disabled = false; }
    };
    btnReload.onclick = () => { if (!state.dirty || confirm('放弃未保存的修改并重新读取？')) reload(); };
    btnReset.onclick = () => {
      const calib = state.trace && state.trace.calibration && state.trace.calibration.touchSites;
      if (!calib) { setStatus('没有录制标定可恢复', 'error'); return; }
      if (!confirm('把格子分配恢复为录制标定、手面恢复为 04 映射？')) return;
      state.sites = sitesFrom(calib); state.facesSource = 'atlas04'; markDirty(); renderSites(); drawGrid(); drawTime(); draw3d();
    };

    // -------------------------------------------------------------- sizing
    function fit(canvas, aspect, minH) {
      const w = Math.max(200, canvas.clientWidth || canvas.parentNode.clientWidth || 300);
      const h = Math.max(minH, Math.round(w * aspect));
      canvas.style.height = h + 'px';
      canvas.width = Math.round(w * devicePixelRatio); canvas.height = Math.round(h * devicePixelRatio);
    }
    function resize() {
      if (state.destroyed) return;
      fit(canvas3d, .78, 260); fit(canvasGrid, ROWS / COLS * .98, 220); fit(canvasTime, .32, 220);
      draw3d(); drawGrid(); drawTime();
    }
    const ro = typeof ResizeObserver === 'function' ? new ResizeObserver(() => resize()) : null;
    if (ro) wrappers.forEach(w => ro.observe(w)); else window.addEventListener('resize', resize);
    reload();
    return {
      reload, element: root,
      isDirty: () => state.dirty,
      seg: state.seg, recordingId: state.recordingId,
      setTimeS(time) { const tr = state.trace && state.trace.receipts; if (!tr || !Number.isFinite(time)) return; let lo = 0, hi = tr.timeS.length - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (tr.timeS[m] <= time) lo = m; else hi = m - 1; } if (lo !== state.t) setTime(lo); },
      destroy() { state.destroyed = true; if (ro) ro.disconnect(); else window.removeEventListener('resize', resize); wrappers.forEach(w => w.remove()); },
    };
  }

  function open(opts) {
    const back = el('div', 'h03tm-dialog'); const box = el('div', 'h03tm-dialog-box');
    const close = el('button', 'small h03tm-close', '关闭'); const host = el('div');
    box.append(close, host); back.append(box); document.body.append(back);
    const editor = mount(host, opts);
    const done = () => { if (editor.isDirty() && !confirm('有未保存的修改，确定关闭？')) return; editor.destroy(); back.remove(); document.removeEventListener('keydown', esc); };
    const esc = e => { if (e.key === 'Escape') done(); };
    close.onclick = done; back.addEventListener('click', e => { if (e.target === back) done(); }); document.addEventListener('keydown', esc);
    return editor;
  }

  window.EgoHand03TouchMap = { version: 2, mount, open, loadMano, atlasFaces, schema: SCHEMA, traceSchema: TRACE_SCHEMA, surfaceModel: SURFACE_MODEL };
})();
