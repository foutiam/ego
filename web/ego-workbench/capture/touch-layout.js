/* 01 设备与标定 → 手套触觉布局 (owner: 01 calibration; read by 03).
 *
 * Six regions of the LEFT glove: five fingers and the palm. For each region the operator
 *   1. brushes its cells on the 23 x 20 glove grid,
 *   2. sets the grid direction: which way points to the fingertip (palm: to the fingers) and whether across is mirrored,
 *   3. paints its area on the MANO LEFT hand (default: the 04 Part A/B atlas faces of that part).
 * The cells are then laid over the painted area along that direction automatically (mapLayout, the same rule as
 * code/ego_capture/touch_layout.py map_layout), and the preview colours every face with the cell it belongs to.
 *
 * window.EgoTouchLayout.mount(container, {readOnly, recordingId, apiBase}) — readOnly is used by 03.
 * API: GET {apiBase}/api/calibration/touch-layouts, GET .../touch-layout?recording=, POST .../touch-layout.
 */
(function () {
  'use strict';
  const ROWS = 23, COLS = 20;
  const REGIONS = ['thumb', 'index', 'middle', 'ring', 'pinky', 'palm'];
  const LABEL = { thumb: '拇指', index: '食指', middle: '中指', ring: '无名指', pinky: '小指', palm: '掌面' };
  const HUE = { thumb: 12, index: 42, middle: 130, ring: 200, pinky: 280, palm: 330 };
  const TIPS = [['-r', '↑ 行号减小'], ['+r', '↓ 行号增大'], ['-c', '← 列号减小'], ['+c', '→ 列号增大']];
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = a => { const n = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const key = (r, c) => r + ',' + c;

  // ---------------------------------------------------------------- auto mapping (mirror of touch_layout.map_layout)
  function quantile(sorted, q) { const p = (sorted.length - 1) * q, i = Math.floor(p), f = p - i; return i + 1 < sorted.length ? sorted[i] * (1 - f) + sorted[i + 1] * f : sorted[i]; }
  function principal(points) {
    const m = [0, 0, 0]; points.forEach(p => { m[0] += p[0]; m[1] += p[1]; m[2] += p[2]; }); m.forEach((_, i) => { m[i] /= points.length; });
    const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (const p of points) { const d = sub(p, m); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) C[i][j] += d[i] * d[j]; }
    let v = [1, 1, 1];
    for (let k = 0; k < 60; k++) v = norm([dot(C[0], v), dot(C[1], v), dot(C[2], v)]);
    return v;
  }
  function gridCoords(cells, o) {
    const along = cells.map(([r, c]) => ({ '+r': r, '-r': -r, '+c': c, '-c': -c })[o.tip]);
    let across = cells.map(([r, c]) => (o.tip === '+r' || o.tip === '-r') ? c : r);
    if (o.mirror) across = across.map(x => -x);
    const a0 = Math.min(...along), b0 = Math.min(...across);
    return [along.map(x => x - a0), across.map(x => x - b0)];
  }
  function mapLayout(layout, mano) {
    const out = {};
    for (const name of REGIONS) {
      const reg = layout.regions[name], faces = reg.faces, cells = reg.cells;
      const row = { cellOfFace: new Map(), facesOfCell: new Map() };
      out[name] = row;
      if (!faces.length || !cells.length) continue;
      const X = faces.map(f => mano.centre[f]);
      let along = mano.frame.up, across = mano.frame.across;
      if (name !== 'palm') {
        along = principal(X); if (dot(along, mano.frame.up) < 0) along = along.map(x => -x);
        const a = mano.frame.across, k = dot(a, along); across = norm([a[0] - k * along[0], a[1] - k * along[1], a[2] - k * along[2]]);
      }
      const fr = vals => { const s = [...vals].sort((x, y) => x - y), lo = quantile(s, .02), hi = quantile(s, .98); return vals.map(x => clamp((x - lo) / Math.max(hi - lo, 1e-9), 0, 1)); };
      const fa = fr(X.map(x => dot(x, along))), fb = fr(X.map(x => dot(x, across)));
      const [ga, gb] = gridCoords(cells, reg.orientation);
      const na = Math.max(...ga) + 1, nb = Math.max(...gb) + 1;
      const ca = ga.map(x => (x + .5) / na), cb = gb.map(x => (x + .5) / nb);
      const d = (f, k) => ((fa[f] - ca[k]) * na) ** 2 + ((fb[f] - cb[k]) * nb) ** 2;
      faces.forEach((face, f) => {
        let best = 0, bd = Infinity; for (let k = 0; k < cells.length; k++) { const v = d(f, k); if (v < bd) { bd = v; best = k; } }
        const ck = key(...cells[best]); row.cellOfFace.set(face, ck);
        if (!row.facesOfCell.has(ck)) row.facesOfCell.set(ck, []); row.facesOfCell.get(ck).push(face);
      });
      cells.forEach(([r, c], k) => {   // a cell smaller than the faces takes the face under its centre
        const ck = key(r, c); if (row.facesOfCell.has(ck)) return;
        let best = 0, bd = Infinity; faces.forEach((_, f) => { const v = d(f, k); if (v < bd) { bd = v; best = f; } });
        row.facesOfCell.set(ck, [faces[best]]);
      });
      row.cellFrac = new Map(cells.map(([r, c], k) => [key(r, c), [ca[k], cb[k]]]));
    }
    return out;
  }

  function mount(container, opts) {
    opts = opts || {};
    const readOnly = !!opts.readOnly, base = (opts.apiBase || '/ego-capture').replace(/\/$/, '');
    const state = { w: null, pendingCorners: null, handView: 'hand', planeColor: 'distort', pickFace: null, recordings: [], card: null, version: null, viewing: null, bendFrom: null, profiles: [], profile: null, rec: opts.recordingId || null, layout: null, def: null, sha: null, exists: false, mano: null,
      active: 'index', mode: readOnly ? 'rotate' : 'cells', brush: 16, cam: { yaw: 0, pitch: 0, dist: .55 }, dirty: false, map: null,
      hoverCell: null, bend: new Set(), view: 'preview' };
    const root = el('div', 'tl');
    // One 触觉映射设定档 for the station: this card edits its latest version; saving makes a new version that every
    // recording follows (a recording can be pinned to an older version under 高级).
    const head = el('div', 'tl-head');
    const title = el('strong', 'tl-title', '手套触觉映射'); const meta = el('span', 'tl-meta muted', '—');
    const status = el('span', 'tl-status muted', '读取中…');
    head.append(title, meta);
    const labelIn = el('input', 'tl-label'); labelIn.placeholder = '设定档名称'; labelIn.setAttribute('aria-label', '设定档名称');
    const btnReload = el('button', 'small quiet', '重新读取'), btnDefault = el('button', 'small quiet', '恢复默认布局');
    const btnSave = el('button', 'small primary', '保存为新版本');
    [btnReload, btnDefault, btnSave].forEach(b => { b.type = 'button'; });
    const regionBar = el('div', 'tl-regions');
    const orientBar = el('div', 'tl-orient');
    const modeBar = el('div', 'tl-modes');
    const body = el('div', 'tl-body');
    const grid = el('canvas', 'tl-grid'); const hover = el('div', 'tl-hover muted', ' ');
    const hand = el('canvas', 'tl-hand');
    const handBox = el('div', 'tl-handbox'); handBox.append(hand);
    const gridBox = el('div', 'tl-gridbox'); gridBox.append(regionBar, orientBar, modeBar, grid, hover);
    body.append(handBox, gridBox);
    const foot = el('div', 'tl-foot');
    foot.append(el('span', 'tl-note muted', '选区域 → 网格刷格子 → 设指尖方向 → 在手上涂范围；格子按方向自动铺到涂出的范围，悬停格子高亮对应手面。'),
      status, btnDefault, btnReload, labelIn, btnSave);
    const adv = el('details', 'tl-advanced'); const advSum = el('summary', null, '高级：版本历史与各录制使用的版本');
    const advBody = el('div', 'tl-advbody'); adv.append(advSum, advBody);
    root.append(head, body, foot, adv);
    container.replaceChildren(root);

    const setStatus = (t, kind) => { status.textContent = t; status.dataset.kind = kind || ''; };
    async function getJSON(path) { const r = await fetch(base + path, { cache: 'no-store' }); const d = await r.json().catch(() => null); if (!r.ok) throw Error((d && d.error) || ('请求失败 ' + r.status)); return d; }
    async function postJSON(path, data) {
      if (typeof post === 'function') return post(path, data);   // capture page helper (origin + token)
      throw Error('只读页面不能保存');
    }
    async function loadMano(url) {
      if (state.mano) return state.mano;
      const r = await fetch(url, { cache: 'no-store' }); if (!r.ok) throw Error('MANO 手面读取失败 ' + r.status);
      const doc = await r.json(); const v = doc.vertices;
      const polys = doc.faces.map((f, i) => { const pts = [v[f[0]], v[f[1]], v[f[2]]]; return { id: i, pts, normal: norm(cross(sub(pts[1], pts[0]), sub(pts[2], pts[0]))) }; });
      state.mano = { doc, polys, centre: polys.map(p => [0, 1, 2].map(a => (p.pts[0][a] + p.pts[1][a] + p.pts[2][a]) / 3)),
        frame: { up: doc.frame.up, across: doc.frame.across, palmar: doc.frame.palmar }, basis: { x: doc.frame.across, y: doc.frame.up, n: doc.frame.palmar } };
      return state.mano;
    }
    function sha8(s) { return String(s || '').slice(0, 8); }
    async function loadList() {
      const d = await getJSON('/api/calibration/touch-layouts');
      state.card = d; state.recordings = d.recordings || [];
      renderHead(); renderAdvanced();
    }
    function renderHead() {
      const p = state.card && state.card.profile;
      title.textContent = p ? p.label : '手套触觉映射（尚未建立）';
      meta.textContent = p ? `v${p.version} · sha ${sha8(p.sha256)} · ${p.recordings} 条录制使用` + (state.viewing && !state.viewing.isLatest ? ` · 正在查看旧版本 v${state.viewing.version}（只读）` : '')
        : '保存后建立唯一的设定档，所有录制自动使用';
      btnSave.textContent = p ? '保存为新版本' : '建立设定档';
      btnSave.disabled = readOnly || !!(state.viewing && !state.viewing.isLatest);
    }
    function renderAdvanced() {
      const c = state.card || {}; const p = c.profile;
      const parts = [];
      if (p) parts.push(...renderSettings(p));
      if (p) {
        const t = el('table', 'wrist-archive-table'); const hr = el('tr'); ['版本', '保存时间', 'sha', '固定在此版本的录制', ''].forEach(x => hr.append(el('th', null, x))); t.append(hr);
        for (const v of p.versions) {
          const tr = el('tr'); const view = el('button', 'small quiet', v.id === p.headMapId ? '编辑' : '查看'); view.type = 'button';
          view.onclick = () => { if (state.dirty && !confirm('放弃未保存的修改？')) return; state.version = v.id === p.headMapId ? null : v.id; load(); };
          tr.append(el('td', null, 'v' + v.version + (v.id === p.headMapId ? '（最新）' : '')), el('td', null, v.createdAt ? new Date(v.createdAt).toLocaleString('zh-CN', { hour12: false }) : '—'),
            el('td', null, sha8(v.sha256)), el('td', null, v.pinned.join('、') || '—'), (() => { const td = el('td'); td.append(view); return td; })());
          t.append(tr);
        }
        parts.push(el('h4', null, '版本历史'), t);
      }
      const rt = el('table', 'wrist-archive-table'); const rh = el('tr'); ['录制', '手', '绑定的版本', '绑定来源', '改为'].forEach(x => rh.append(el('th', null, x))); rt.append(rh);
      for (const r of state.recordings) {
        const tr = el('tr'); const sel = el('select');
        sel.append(...[['', '改用最新版本'], ...((p && p.versions) || []).map(v => [v.id, 'v' + v.version])].map(([v, t]) => { const o = el('option', null, t); o.value = v; return o; }));
        sel.value = r.mode === 'pinned' && p && p.versions.some(v => v.id === r.mapId) ? r.mapId : '';
        const apply = el('button', 'small', '应用'); apply.type = 'button'; apply.disabled = readOnly || !p;
        apply.onclick = async () => {
          apply.disabled = true;
          try { await postJSON('/api/calibration/touch-layout/bind', { recording_id: r.id, map_id: sel.value || null }); await loadList(); setStatus(r.id + ' 已绑定到' + (sel.value ? '所选版本' : '当前最新版本'), 'ok'); }
          catch (e) { setStatus('修改失败：' + e.message, 'error'); apply.disabled = false; }
        };
        const used = r.mode === 'pinned' ? (r.profileId === (p && p.id) ? 'v' + r.version : '旧档案 ' + r.mapId + '（已停用）') : '未绑定';
        tr.append(el('td', null, r.id), el('td', null, HAND_LABEL[r.hand] || '—'), el('td', null, used),
          el('td', 'muted', BIND_SOURCE[r.source] || (r.mode === 'pinned' ? '手动' : r.reason || '—')), (() => { const td = el('td'); td.append(sel, apply); return td; })());
        rt.append(tr);
      }
      parts.push(el('h4', null, '各录制使用的版本'), rt);
      if ((c.inactive || []).length) parts.push(el('p', 'muted', '已停用的旧档案（文件保留、不再使用）：' + c.inactive.map(x => x.label + ' v' + x.version + (x.pinnedBy.length ? '，仍被 ' + x.pinnedBy.join('、') + ' 固定' : '')).join('；')));
      advBody.replaceChildren(...parts);
    }
    const HAND_LABEL = { left: '左手', right: '右手' };
    const BIND_SOURCE = { capture: '采集开始时', post_processing: '录制后整理时', migrated_from_station_latest: '迁移（原跟随最新）', operator: '手动' };
    // 标定档设置: main hand and what the other hand uses; saving writes a new version (versions are immutable).
    function renderSettings(p) {
      const box = el('div', 'touch-profile-settings');
      const hand = el('select'); [['left', '左手'], ['right', '右手']].forEach(([v, t]) => { const o = el('option', null, t); o.value = v; hand.append(o); });
      const other = el('select'); [['mirror', '镜像主手的映射（默认）'], ['none', '不提供']].forEach(([v, t]) => { const o = el('option', null, t); o.value = v; other.append(o); });
      hand.value = p.hand || 'left'; other.value = p.otherHand || 'mirror';
      const save = el('button', 'small', '保存设置为新版本'); save.type = 'button'; save.disabled = true;
      const changed = () => { save.disabled = readOnly || (hand.value === (p.hand || 'left') && other.value === (p.otherHand || 'mirror')); };
      hand.onchange = changed; other.onchange = changed;
      save.onclick = async () => {
        save.disabled = true;
        try { await postJSON('/api/calibration/touch-layout/settings', { parentSha256: p.sha256, hand: hand.value, otherHand: other.value }); state.version = null; await load(); setStatus('设置已保存为新版本', 'ok'); }
        catch (e) { setStatus('保存失败：' + e.message, 'error'); changed(); }
      };
      const row = (label, input) => { const l = el('label', 'touch-setting'); l.append(el('span', null, label), input); return l; };
      const otherLabel = (p.hand || 'left') === 'left' ? '右手' : '左手';
      box.append(row('主手', hand), row('另一只手（' + otherLabel + '）', other), save,
        el('p', 'muted', '另一只手默认由主手映射镜像得到：手模换成官方对侧 MANO（面编号按左右对照表换算），手套格子按右手与左手排布相同处理（尚未实测）。录制按自己的手读取对应的映射。'));
      return [el('h4', null, '标定档设置'), box];
    }
    async function load() {
      setStatus('读取中…');
      try {
        await loadList();
        const p = state.card.profile; const ref = (state.recordings[0] || {}).id || '';
        const url = state.version ? '/api/calibration/touch-layout?version=' + encodeURIComponent(state.version)
          : p ? '/api/calibration/touch-layout?profile=' + encodeURIComponent(p.id)
            : '/api/calibration/touch-layout?default=' + encodeURIComponent(ref);
        const d = await getJSON(url);
        await loadMano(d.manoUrl);
        state.layout = JSON.parse(JSON.stringify(d.layout)); state.sha = d.sha256; state.exists = !!d.mapId;
        state.viewing = d.mapId ? d : null;
        if (!state.def) { const dd = await getJSON('/api/calibration/touch-layout?default=' + encodeURIComponent(ref)); state.def = dd.layout; }
        state.bend = new Set((d.bendCells || []).map(([r, c]) => key(r, c)));
        labelIn.value = d.label || ''; state.bendFrom = ref;
        state.dirty = false; state.pendingCorners = null; remap(); renderHead(); scheduleWeights();
        setStatus(state.viewing && !state.viewing.isLatest ? '旧版本只读；在「高级」里点最新版本的「编辑」回到编辑' : d.mapId ? '已读取' : '还没有设定档：显示默认布局', d.mapId ? '' : 'warn');
      } catch (e) { setStatus('读取失败：' + e.message, 'error'); }
      renderBars(); draw();
    }
    function remap() { state.map = state.layout && state.mano ? mapLayout(state.layout, state.mano) : null; }
    function changed() { state.dirty = true; remap(); setStatus('有未保存的修改', 'warn'); renderBars(); draw(); scheduleWeights(); }

    // ---------------------------------------------------------------- glove surface weights W (four-corner unfolding)
    // The server unfolds every painted region onto the unit square (its four corners pinned, harmonic interior) and
    // spreads each cell over the faces with a bilinear tent: W (faces x cells), columns sum to 1. Read-only preview.
    let weightsTimer = null, weightsSeq = 0;
    function scheduleWeights() { clearTimeout(weightsTimer); weightsTimer = setTimeout(fetchWeights, 350); }
    const layoutName = n => n === 'little' ? 'pinky' : n;
    async function fetchWeights() {
      if (!state.layout || typeof post !== 'function') return;
      const seq = ++weightsSeq;
      try {
        const w = await postJSON('/api/calibration/touch-layout/weights-preview', { layout: state.layout });
        if (seq !== weightsSeq) return;
        const byCell = new Map(), faceUV = new Map(), auto = {}, errors = [], follow = {};
        const F = state.mano.doc.faces;
        for (const reg of w.regions) {
          const name = reg.kind === 'bend' ? 'bend' : layoutName(reg.region);
          if (reg.status !== 'ok') { errors.push((reg.kind === 'bend' ? '弯曲' : LABEL[name]) + '：' + reg.error); continue; }
          if (reg.followsRegion) {   // bend cells placed in the host region's unfolding, like normal cells
            const host = layoutName(reg.followsRegion.split('/')[0]);
            (follow[host] = follow[host] || []).push({ cellUV: reg.cellUV, cellKeys: w.cells.slice(reg.cellRange[0], reg.cellRange[1]).map(c => key(c.r, c.c)) });
            continue;
          }
          auto[name] = { corners: reg.corners, source: reg.cornersSource, metrics: reg.metrics, grade: reg.grade, warnings: reg.warnings || [],
            faces: reg.faces, logRatio: new Map(reg.faces.map((f, i) => [f, reg.faceLogAreaRatio[i]])), cellUV: reg.cellUV,
            cellKeys: w.cells.slice(reg.cellRange[0], reg.cellRange[1]).map(c => key(c.r, c.c)) };
          auto[name].uv = new Map(reg.uv.verts.map((v, i) => [v, reg.uv.uv[i]]));
          const uv = new Map(reg.uv.verts.map((v, i) => [v, reg.uv.uv[i]]));
          const cells = w.cells.slice(reg.cellRange[0], reg.cellRange[1]);
          const rows = new Set(cells.map(c => c.r)).size, cols = new Set(cells.map(c => c.c)).size;
          const tip = (state.layout.regions[name] || {}).orientation; const alongRows = !tip || tip.tip === '+r' || tip.tip === '-r';
          const nv = alongRows ? rows : cols, nu = alongRows ? cols : rows;
          const faces = new Set(); for (let i = 0; i < w.W.faces.length; i++) if (w.W.cells[i] >= reg.cellRange[0] && w.W.cells[i] < reg.cellRange[1]) faces.add(w.W.faces[i]);
          for (const f of faces) { const q = F[f].map(v => uv.get(v)); if (q.every(Boolean)) faceUV.set(f, [(q[0][0] + q[1][0] + q[2][0]) / 3, (q[0][1] + q[1][1] + q[2][1]) / 3, nu, nv, name]); }
        }
        for (let i = 0; i < w.W.faces.length; i++) {
          const c = w.cells[w.W.cells[i]]; const k = key(c.r, c.c);
          if (!byCell.has(k)) byCell.set(k, []); byCell.get(k).push([w.W.faces[i], w.W.weights[i]]);
        }
        const topCell = new Map(); for (const [k, list] of byCell) for (const [f, wt] of list) { const t = topCell.get(f); if (!t || wt > t[1]) topCell.set(f, [k, wt]); }
        state.w = { byCell, faceUV, auto, errors, topCell, follow };
        if (errors.length) setStatus((state.dirty ? '有未保存的修改 · ' : '') + errors.join('；'), 'warn'); else unfoldStatus();
        draw();
      } catch (e) { if (seq === weightsSeq) { state.w = null; setStatus('渐变预览失败：' + e.message, 'warn'); } }
    }
    function unfoldStatus() {
      const a = state.w && state.w.auto[state.active]; if (!a) return;
      const grades = REGIONS.filter(n => state.w.auto[n]).map(n => LABEL[n] + ' ' + state.w.auto[n].grade).join(' · ');
      setStatus(LABEL[state.active] + ' 展开' + a.grade + (a.warnings.length ? '：' + a.warnings.join('；') : '') + '（' + grades + '）', a.grade === '好' && !a.warnings.length ? 'ok' : 'warn');
    }
    function boundaryOf(name) {
      const reg = state.layout && state.layout.regions[name]; if (!reg || !state.mano) return new Set();
      const count = new Map(); const F = state.mano.doc.faces;
      for (const f of reg.faces) { const t = F[f]; for (const [a, b] of [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]]) { const e = a < b ? a + ',' + b : b + ',' + a; count.set(e, (count.get(e) || 0) + 1); } }
      const out = new Set(); for (const [e, n] of count) if (n === 1) e.split(',').forEach(v => out.add(Number(v)));
      return out;
    }
    function cornersOf(name) {
      const reg = state.layout && state.layout.regions[name];
      if (state.pendingCorners && state.pendingCorners.name === name) return { list: state.pendingCorners.list, source: 'pending' };
      if (reg && reg.corners) return { list: reg.corners, source: 'operator' };
      const a = state.w && state.w.auto[name]; return a ? { list: a.corners, source: a.source } : { list: [], source: null };
    }

    // ---------------------------------------------------------------- bars
    function renderBars() {
      regionBar.replaceChildren(...REGIONS.map(name => {
        const reg = state.layout && state.layout.regions[name];
        const b = el('button', 'small tl-region' + (state.active === name ? ' active' : ''));
        b.type = 'button'; b.style.setProperty('--tl', `hsl(${HUE[name]},70%,55%)`);
        b.append(el('i'), document.createTextNode(LABEL[name]), el('small', null, reg ? ` ${reg.cells.length}格·${reg.faces.length}面` : ''));
        b.onclick = () => { state.active = name; state.pickFace = null; renderBars(); draw(); unfoldStatus(); };
        return b;
      }));
      const reg = state.layout && state.layout.regions[state.active];
      orientBar.replaceChildren(el('span', 'muted', LABEL[state.active] + (state.active === 'palm' ? ' · 朝手指的方向：' : ' · 指尖方向：')));
      for (const [tip, label] of TIPS) {
        const b = el('button', 'small' + (reg && reg.orientation.tip === tip ? ' primary' : ''), label); b.type = 'button'; b.disabled = readOnly || !reg;
        b.onclick = () => { reg.orientation.tip = tip; changed(); }; orientBar.append(b);
      }
      const mirror = el('label', 'tl-mirror'); const cb = el('input'); cb.type = 'checkbox'; cb.checked = !!(reg && reg.orientation.mirror); cb.disabled = readOnly || !reg;
      cb.onchange = () => { reg.orientation.mirror = cb.checked; changed(); }; mirror.append(cb, document.createTextNode(' 横向镜像（拇指侧↔小指侧）'));
      orientBar.append(mirror);
      const modes = readOnly ? [['rotate', '旋转查看']] : [['cells', '刷格子'], ['paint', '涂手面'], ['erase', '擦除'], ['corners', '点四角'], ['rotate', '旋转查看']];
      modeBar.replaceChildren(...modes.map(([m, t]) => { const b = el('button', 'small' + (state.mode === m ? ' primary' : ''), t); b.type = 'button'; b.onclick = () => { state.mode = m; renderBars(); }; return b; }),
        (() => { const b = el('button', 'small' + (state.handView === 'plane' ? ' primary' : ' quiet'), state.handView === 'plane' ? '切回 3D 手' : '展开平面'); b.type = 'button'; b.title = '在同一画布上切换：3D 手 / 当前区域展开后的单位正方形'; b.onclick = () => { state.handView = state.handView === 'plane' ? 'hand' : 'plane'; renderBars(); drawHand(); }; return b; })(),
        ...(state.handView === 'plane' ? [(() => { const s = el('select'); for (const [v, t] of [['distort', '平面着色：扭曲'], ['weights', '平面着色：所属格子']]) { const o = el('option', null, t); o.value = v; s.append(o); } s.value = state.planeColor; s.onchange = () => { state.planeColor = s.value; drawHand(); }; return s; })()] : []),
        ...(state.handView === 'plane' ? [] : [['palm', '正视掌面', 0], ['back', '手背', Math.PI]]).map(([_, t, yaw]) => { const b = el('button', 'small quiet', t); b.type = 'button'; b.onclick = () => { state.cam.yaw = yaw; state.cam.pitch = 0; draw(); }; return b; }),
        ...(state.mode === 'corners' && !readOnly ? [(() => { const b = el('button', 'small quiet', '清除四角'); b.type = 'button'; b.onclick = () => { const r = state.layout.regions[state.active]; state.pendingCorners = null; if (r && r.corners) { delete r.corners; changed(); } else draw(); }; return b; })()] : []),
        (() => { const s = el('select'); for (const [v, t] of [['preview', '预览：按格子着色'], ['uvgrid', '展开网格（查扭曲）'], ['regions', '只看区域']]) { const o = el('option', null, t); o.value = v; s.append(o); } s.value = state.view; s.onchange = () => { state.view = s.value; draw(); }; return s; })());
    }

    // ---------------------------------------------------------------- colours
    function cellColor(name, ck, light = 0) {
      const f = state.map && state.map[name] && state.map[name].cellFrac && state.map[name].cellFrac.get(ck);
      if (!f) return `hsl(${HUE[name]},65%,${50 + light}%)`;
      const stripe = (Math.round(f[1] * 8) % 2) ? 10 : -6;
      return `hsl(${HUE[name] + stripe},${60 + 25 * f[1]}%,${30 + 45 * f[0] + light}%)`;
    }
    function regionOfCell() { const m = new Map(); if (state.layout) for (const n of REGIONS) for (const [r, c] of state.layout.regions[n].cells) m.set(key(r, c), n); return m; }
    function regionOfFace() { const m = new Map(); if (state.layout) for (const n of REGIONS) for (const f of state.layout.regions[n].faces) m.set(f, n); return m; }

    // ---------------------------------------------------------------- grid
    let gridDrag = null;
    function gridGeom() { const W = grid.width, H = grid.height, cs = Math.min((W - 30) / COLS, (H - 20) / ROWS); return { cs, x0: 24, y0: 14 }; }
    function drawGrid() {
      const ctx = grid.getContext('2d'); const W = grid.width, H = grid.height; ctx.fillStyle = '#0f1823'; ctx.fillRect(0, 0, W, H);
      const { cs, x0, y0 } = gridGeom(); const owner = regionOfCell();
      ctx.font = `${Math.round(9 * devicePixelRatio)}px system-ui`; ctx.fillStyle = '#7f93a6';
      for (let c = 0; c < COLS; c += 2) ctx.fillText(String(c), x0 + c * cs + 2, y0 - 3);
      for (let r = 0; r < ROWS; r += 2) ctx.fillText(String(r), 2, y0 + (r + .8) * cs);
      for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
        const ck = key(r, c), n = owner.get(ck);
        ctx.fillStyle = state.bend.has(ck) ? '#4a4f57' : n ? cellColor(n, ck, n === state.active ? 0 : -12) : '#1b2735';
        ctx.fillRect(x0 + c * cs + 1, y0 + r * cs + 1, cs - 2, cs - 2);
        if (state.hoverCell === ck) { ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.strokeRect(x0 + c * cs + 1, y0 + r * cs + 1, cs - 2, cs - 2); }
      }
      const reg = state.layout && state.layout.regions[state.active];
      if (reg && reg.cells.length) {   // direction arrow over the active region's bounding box
        const rs = reg.cells.map(x => x[0]), cl = reg.cells.map(x => x[1]);
        const r0 = Math.min(...rs), r1 = Math.max(...rs) + 1, c0 = Math.min(...cl), c1 = Math.max(...cl) + 1;
        ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2; ctx.strokeRect(x0 + c0 * cs, y0 + r0 * cs, (c1 - c0) * cs, (r1 - r0) * cs);
        const cx = x0 + (c0 + c1) / 2 * cs, cy = y0 + (r0 + r1) / 2 * cs, L = Math.max(cs * 1.5, Math.min((c1 - c0), (r1 - r0)) * cs * .4);
        const d = { '+r': [0, 1], '-r': [0, -1], '+c': [1, 0], '-c': [-1, 0] }[reg.orientation.tip];
        ctx.beginPath(); ctx.moveTo(cx - d[0] * L, cy - d[1] * L); ctx.lineTo(cx + d[0] * L, cy + d[1] * L); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(cx + d[0] * L, cy + d[1] * L); ctx.lineTo(cx + d[0] * L - d[0] * 8 - d[1] * 6, cy + d[1] * L - d[1] * 8 + d[0] * 6);
        ctx.lineTo(cx + d[0] * L - d[0] * 8 + d[1] * 6, cy + d[1] * L - d[1] * 8 - d[0] * 6); ctx.closePath(); ctx.fillStyle = '#fff'; ctx.fill();
        ctx.fillText(state.active === 'palm' ? '朝手指' : '指尖', cx + d[0] * (L + 10) - 10, cy + d[1] * (L + 12) + 4);
      }
      ctx.fillStyle = '#7f93a6'; ctx.fillText('灰：弯曲通道（不分配）', x0, H - 3);
    }
    function cellAt(e) {
      const b = grid.getBoundingClientRect(); const x = (e.clientX - b.left) * grid.width / b.width, y = (e.clientY - b.top) * grid.height / b.height;
      const { cs, x0, y0 } = gridGeom(); const c = Math.floor((x - x0) / cs), r = Math.floor((y - y0) / cs);
      return r >= 0 && r < ROWS && c >= 0 && c < COLS ? [r, c] : null;
    }
    function editCell(rc, remove) {
      const ck = key(...rc); if (state.bend.has(ck)) return false;
      let changedAny = false;
      for (const n of REGIONS) { const reg = state.layout.regions[n]; const i = reg.cells.findIndex(x => x[0] === rc[0] && x[1] === rc[1]); if (i >= 0 && (remove || n !== state.active)) { reg.cells.splice(i, 1); changedAny = true; } }
      if (!remove) { const reg = state.layout.regions[state.active]; if (!reg.cells.some(x => x[0] === rc[0] && x[1] === rc[1])) { reg.cells.push(rc); changedAny = true; } }
      return changedAny;
    }
    grid.addEventListener('pointerdown', e => {
      if (readOnly || state.mode === 'rotate' || state.mode === 'paint' || !state.layout) return;
      const rc = cellAt(e); if (!rc) return; grid.setPointerCapture(e.pointerId);
      gridDrag = { remove: e.shiftKey || state.mode === 'erase', any: false }; gridDrag.any = editCell(rc, gridDrag.remove) || gridDrag.any; drawGrid();
    });
    grid.addEventListener('pointermove', e => {
      const rc = cellAt(e); const ck = rc ? key(...rc) : null;
      if (ck !== state.hoverCell) {
        state.hoverCell = ck; const n = ck && regionOfCell().get(ck);
        hover.textContent = rc ? `行 ${rc[0]} 列 ${rc[1]} · 字节 ${6 + rc[0] * COLS + rc[1]} · ${state.bend.has(ck) ? '弯曲通道（跟随食指展开定位）' + (state.w && state.w.byCell.get(ck) ? ' · ' + state.w.byCell.get(ck).length + ' 个手面（渐变）' : '') : n ? LABEL[n] + ' · ' + (state.w && state.w.byCell.get(ck) ? state.w.byCell.get(ck).length + ' 个手面（渐变）' : ((state.map[n].facesOfCell.get(ck) || []).length) + ' 个手面') : '未分配'}` : ' ';
        draw();
      }
      if (gridDrag && rc) { gridDrag.any = editCell(rc, gridDrag.remove) || gridDrag.any; drawGrid(); }
    });
    grid.addEventListener('pointerup', () => { if (gridDrag && gridDrag.any) changed(); gridDrag = null; });
    grid.addEventListener('pointerleave', () => { state.hoverCell = null; hover.textContent = ' '; draw(); });

    // ---------------------------------------------------------------- hand
    let rendered = [];
    function camMatrix(basis) {
      const cy = Math.cos(state.cam.yaw), sy = Math.sin(state.cam.yaw), cp = Math.cos(state.cam.pitch), sp = Math.sin(state.cam.pitch);
      return v => { const x0 = dot(v, basis.x), y0 = dot(v, basis.y), z0 = dot(v, basis.n); const x1 = cy * x0 + sy * z0, z1 = -sy * x0 + cy * z0; return [x1, cp * y0 - sp * z1, sp * y0 + cp * z1]; };
    }
    function planeBox(W, H) { const s = devicePixelRatio, m = 34 * s, side = Math.min(W - 2 * m, H - 2 * m - 16 * s); return { x0: (W - side) / 2, y0: m, side }; }
    function planePoint(b, uv) { return [b.x0 + uv[0] * b.side, b.y0 + (1 - uv[1]) * b.side]; }   // v up: proximal at the bottom
    function drawPlane() {
      const ctx = hand.getContext('2d'); const W = hand.width, H = hand.height, s = devicePixelRatio; ctx.fillStyle = '#0f1823'; ctx.fillRect(0, 0, W, H);
      const a = state.w && state.w.auto[state.active]; ctx.font = `${Math.round(12 * s)}px system-ui`; ctx.fillStyle = '#9fb3c4';
      if (!a) { ctx.fillText(state.w ? LABEL[state.active] + '：没有可展开的涂色区域（看状态栏提示）' : '展开计算中…', 10 * s, 18 * s); planeRendered = []; return; }
      const b = planeBox(W, H), F = state.mano.doc.faces, name = state.active;
      const hoverW = state.hoverCell ? state.w.byCell.get(state.hoverCell) : null; const grad = new Map();
      if (hoverW) { const mx = Math.max(...hoverW.map(x => x[1])); for (const [f, wt] of hoverW) grad.set(f, wt / mx); }
      planeRendered = [];
      for (const f of a.faces) {
        const q = F[f].map(v => a.uv.get(v)); if (!q.every(Boolean)) continue;
        const pts = q.map(x => planePoint(b, x)); planeRendered.push({ id: f, scr: pts });
        let fill;
        if (grad.has(f)) fill = `hsl(48,100%,${Math.round(18 + 72 * grad.get(f))}%)`;
        else if (state.planeColor === 'weights') { const t = state.w.topCell.get(f); fill = t ? cellColor(name, t[0], 0) : '#3a4552'; }
        else { const lr = a.logRatio.get(f) || 0, k = Math.min(1, Math.abs(lr) / 1.2); fill = lr > 0 ? `rgb(${Math.round(90 + 150 * k)},${Math.round(90 - 40 * k)},${Math.round(90 - 40 * k)})` : `rgb(${Math.round(90 - 40 * k)},${Math.round(100 - 20 * k)},${Math.round(110 + 140 * k)})`; }
        ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]); ctx.lineTo(pts[1][0], pts[1][1]); ctx.lineTo(pts[2][0], pts[2][1]); ctx.closePath();
        ctx.fillStyle = fill; ctx.fill(); ctx.strokeStyle = f === state.pickFace ? '#ffffff' : 'rgba(10,16,24,.45)'; ctx.lineWidth = (f === state.pickFace ? 2.5 : 1) * s; ctx.stroke();
      }
      // cell grid (rows along v, columns along u) and the hovered cell
      const cu = a.cellUV; ctx.strokeStyle = 'rgba(255,255,255,.55)'; ctx.lineWidth = 1 * s;
      for (let x = 0; x <= 1 + 1e-9; x += cu.du) { const p0 = planePoint(b, [x, 0]), p1 = planePoint(b, [x, 1]); ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke(); }
      for (let y = 0; y <= 1 + 1e-9; y += cu.dv) { const p0 = planePoint(b, [0, y]), p1 = planePoint(b, [1, y]); ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke(); }
      for (const fl of (state.w.follow[name] || [])) {   // bend channel cells: same grid, drawn hatched
        fl.cellKeys.forEach((ck, i) => { const p0 = planePoint(b, [fl.cellUV.u[i] - cu.du / 2, fl.cellUV.v[i] + cu.dv / 2]); ctx.fillStyle = 'rgba(200,205,215,.35)'; ctx.fillRect(p0[0], p0[1], cu.du * b.side, cu.dv * b.side);
          ctx.strokeStyle = ck === state.hoverCell ? '#ffd54a' : '#d7dde6'; ctx.lineWidth = (ck === state.hoverCell ? 2.5 : 1.5) * s; ctx.setLineDash([4 * s, 3 * s]); ctx.strokeRect(p0[0], p0[1], cu.du * b.side, cu.dv * b.side); ctx.setLineDash([]); });
        const p = planePoint(b, [fl.cellUV.u[0] - cu.du / 2, fl.cellUV.v[0]]); ctx.fillStyle = '#e8edf3'; ctx.font = `${Math.round(11 * s)}px system-ui`; ctx.textBaseline = 'middle'; ctx.fillText('弯曲（跟随' + LABEL[name] + '）', p[0] + 4 * s, p[1]); ctx.textBaseline = 'alphabetic';
      }
      const hk = a.cellKeys.indexOf(state.hoverCell);
      if (hk >= 0) { const p0 = planePoint(b, [cu.u[hk] - cu.du / 2, cu.v[hk] + cu.dv / 2]); ctx.strokeStyle = '#ffd54a'; ctx.lineWidth = 2.5 * s; ctx.strokeRect(p0[0], p0[1], cu.du * b.side, cu.dv * b.side); }
      // corners 1-4 and side names
      const sides = name === 'palm' ? ['腕侧', '指根侧'] : ['指根', '指尖'];
      [[0, 0], [1, 0], [1, 1], [0, 1]].forEach((c, i) => { const p = planePoint(b, c); ctx.beginPath(); ctx.arc(p[0], p[1], 9 * s, 0, Math.PI * 2); ctx.fillStyle = '#ffffff'; ctx.fill(); ctx.fillStyle = '#0b1218'; ctx.font = `bold ${Math.round(11 * s)}px system-ui`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(String(i + 1), p[0], p[1] + .5); });
      ctx.fillStyle = '#c9d6e2'; ctx.font = `${Math.round(12 * s)}px system-ui`; ctx.textBaseline = 'middle';
      const mid = (u, v) => planePoint(b, [u, v]);
      let q = mid(.5, 0); ctx.textAlign = 'center'; ctx.fillText(sides[0] + '（1→2）', q[0], q[1] + 18 * s);
      q = mid(.5, 1); ctx.fillText(sides[1] + '（4→3）', q[0], q[1] - 18 * s);
      q = mid(0, .5); ctx.save(); ctx.translate(q[0] - 18 * s, q[1]); ctx.rotate(-Math.PI / 2); ctx.fillText('拇指侧', 0, 0); ctx.restore();
      q = mid(1, .5); ctx.save(); ctx.translate(q[0] + 18 * s, q[1]); ctx.rotate(Math.PI / 2); ctx.fillText('小指侧', 0, 0); ctx.restore();
      ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'; ctx.fillStyle = '#9fb3c4'; ctx.font = `${Math.round(11 * s)}px system-ui`;
      ctx.fillText(LABEL[name] + ' 展开' + a.grade + ' · 四角' + (a.source === 'auto' ? '自动' : '已点选') + (state.planeColor === 'weights' ? ' · 颜色 = 面片权重最大的格子' : ' · 红 = 展开后被拉伸，蓝 = 被压缩') + ' · 点三角形在 3D 中高亮', 10 * s, H - 8 * s);
    }
    let planeRendered = [];
    function drawHand() {
      if (state.handView === 'plane') { drawPlane(); return; }
      const ctx = hand.getContext('2d'); const W = hand.width, H = hand.height; ctx.fillStyle = '#0f1823'; ctx.fillRect(0, 0, W, H);
      if (!state.mano) return;
      const R = camMatrix(state.mano.basis), F = Math.min(W, H) * state.cam.dist / .19; const owner = regionOfFace();
      const hoverFaces = new Set(); const hoverW = state.w && state.hoverCell ? state.w.byCell.get(state.hoverCell) : null;
      const gradient = new Map(); if (hoverW) { const m = Math.max(...hoverW.map(x => x[1])); for (const [f, w] of hoverW) gradient.set(f, w / m); }
      else if (state.hoverCell && state.map) for (const n of REGIONS) for (const f of (state.map[n].facesOfCell.get(state.hoverCell) || [])) hoverFaces.add(f);
      rendered = [];
      for (const poly of state.mano.polys) {
        const n = R(poly.normal); if (n[2] <= 0) continue;
        const cam = poly.pts.map(p => R(p)); if (cam.some(q => state.cam.dist - q[2] < .02)) continue;
        const scr = cam.map(q => [W / 2 + F * q[0] / (state.cam.dist - q[2]), H / 2 - F * q[1] / (state.cam.dist - q[2])]);
        rendered.push({ id: poly.id, scr, depth: cam.reduce((a, q) => a + (state.cam.dist - q[2]), 0) / 3, shade: .35 + .65 * n[2] });
      }
      rendered.sort((a, b) => b.depth - a.depth);
      for (const r of rendered) {
        const name = owner.get(r.id); let fill;
        if (r.id === state.pickFace) fill = '#ffffff';
        else if (gradient.has(r.id)) { const g = gradient.get(r.id); fill = `hsl(48,100%,${Math.round(18 + 72 * g)}%)`; }
        else if (hoverFaces.has(r.id)) fill = '#ffffff';
        else if (name && state.view === 'uvgrid' && state.w && state.w.faceUV.has(r.id)) {
          const [u, v, nu, nv] = state.w.faceUV.get(r.id); const odd = (Math.floor(u * nu) + Math.floor(v * nv)) % 2;
          fill = `hsl(${HUE[name] || 0},${odd ? 70 : 35}%,${(odd ? 34 : 58) + 8 * r.shade}%)`; }
        else if (name) {
          const ck = state.view === 'preview' && state.map ? state.map[name].cellOfFace.get(r.id) : null;
          fill = ck ? cellColor(name, ck, Math.round(-10 + 12 * r.shade)) : `hsl(${HUE[name]},55%,${32 + 22 * r.shade}%)`;
        } else { const g = Math.round(70 + 90 * r.shade); fill = `rgb(${g},${g + 4},${g + 8})`; }
        ctx.beginPath(); ctx.moveTo(r.scr[0][0], r.scr[0][1]); ctx.lineTo(r.scr[1][0], r.scr[1][1]); ctx.lineTo(r.scr[2][0], r.scr[2][1]); ctx.closePath();
        ctx.fillStyle = fill; ctx.fill(); ctx.strokeStyle = 'rgba(10,16,24,.3)'; ctx.lineWidth = 1; ctx.stroke();
      }
      drawCorners(ctx, R, F, W, H);
      ctx.fillStyle = '#9fb3c4'; ctx.font = `${Math.round(12 * devicePixelRatio)}px system-ui`;
      ctx.fillText('MANO 左手 · ' + (state.cam.yaw === 0 && state.cam.pitch === 0 ? '掌面（拇指在左）' : '自由视角'), 10 * devicePixelRatio, 18 * devicePixelRatio);
    }
    function project(R, F, W, H, v) { const q = R(v); const z = state.cam.dist - q[2]; return z < .02 ? null : [W / 2 + F * q[0] / z, H / 2 - F * q[1] / z]; }
    function drawCorners(ctx, R, F, W, H) {
      if (!state.layout || state.view === 'regions') return;
      const { list, source } = cornersOf(state.active); const V = state.mano.doc.vertices; const s = devicePixelRatio;
      list.forEach((v, i) => {
        const p = project(R, F, W, H, V[v]); if (!p) return;
        ctx.beginPath(); ctx.arc(p[0], p[1], 8 * s, 0, Math.PI * 2); ctx.fillStyle = source === 'operator' || source === 'pending' ? '#ffffff' : 'rgba(255,255,255,.45)'; ctx.fill();
        ctx.fillStyle = '#0b1218'; ctx.font = `bold ${Math.round(10 * s)}px system-ui`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(String(i + 1), p[0], p[1] + .5);
      });
      ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
      if (list.length) { ctx.fillStyle = '#c9d6e2'; ctx.font = `${Math.round(11 * s)}px system-ui`; ctx.fillText('四角' + (source === 'auto' ? '（自动）' : source === 'pending' ? '（' + list.length + '/4）' : '') + '：1→2 指根 拇指侧→小指侧，4→3 指尖', 10 * s, H - 8 * s); }
    }
    function pickCorner(x, y) {
      const edge = boundaryOf(state.active); if (!edge.size) { setStatus('先在手上涂出这个区域，再点四角', 'warn'); return; }
      const W = hand.width, H = hand.height, R = camMatrix(state.mano.basis), F = Math.min(W, H) * state.cam.dist / .19, V = state.mano.doc.vertices;
      let best = null, bd = 30 * devicePixelRatio;
      for (const v of edge) { const p = project(R, F, W, H, V[v]); if (!p) continue; const dd = Math.hypot(p[0] - x, p[1] - y); if (dd < bd) { bd = dd; best = v; } }
      if (best == null) { setStatus('请点在涂色区域的边界附近', 'warn'); return; }
      if (!state.pendingCorners || state.pendingCorners.name !== state.active) state.pendingCorners = { name: state.active, list: [] };
      const list = state.pendingCorners.list; if (list.includes(best)) return;
      list.push(best);
      if (list.length === 4) { state.layout.regions[state.active].corners = list.slice(); state.pendingCorners = null; changed(); }
      else { setStatus('四角：已选 ' + list.length + '/4（顺序 指根拇指侧 → 指根小指侧 → 指尖小指侧 → 指尖拇指侧）', 'warn'); drawHand(); }
    }
    function dropStaleCorners() {
      for (const n of REGIONS) { const r = state.layout.regions[n]; if (!r.corners) continue; const edge = boundaryOf(n); if (!r.corners.every(v => edge.has(v))) { delete r.corners; setStatus(LABEL[n] + '的涂色范围变了，四角已清除，请重新点选（或用自动四角）', 'warn'); } }
    }
    function inside(pt, tri) { let s = 0; for (let i = 0; i < 3; i++) { const a = tri[i], b = tri[(i + 1) % 3]; const c = (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0]); if (c) { if (s && Math.sign(c) !== s) return false; s = Math.sign(c); } } return true; }
    function paintAt(x, y, erase) {
      let hit = null; for (let i = rendered.length - 1; i >= 0; i--) if (inside([x, y], rendered[i].scr)) { hit = rendered[i]; break; }
      if (!hit) return false; const rad = state.brush * devicePixelRatio; let any = false;
      for (const r of rendered) {
        const cx = (r.scr[0][0] + r.scr[1][0] + r.scr[2][0]) / 3, cy = (r.scr[0][1] + r.scr[1][1] + r.scr[2][1]) / 3;
        if (r !== hit && (Math.hypot(cx - x, cy - y) > rad || r.depth > hit.depth + .025)) continue;
        for (const n of REGIONS) { const fs = state.layout.regions[n].faces, i = fs.indexOf(r.id); if (i >= 0 && (erase || n !== state.active)) { fs.splice(i, 1); any = true; } }
        if (!erase && !state.layout.regions[state.active].faces.includes(r.id)) { state.layout.regions[state.active].faces.push(r.id); any = true; }
      }
      return any;
    }
    let drag = null;
    hand.addEventListener('contextmenu', e => e.preventDefault());
    hand.addEventListener('pointerdown', e => {
      hand.setPointerCapture(e.pointerId);
      if (state.handView === 'plane' && e.button === 0) { const bb = hand.getBoundingClientRect(); const x = (e.clientX - bb.left) * hand.width / bb.width, y = (e.clientY - bb.top) * hand.height / bb.height;
        const hit = planeRendered.find(r => inside([x, y], r.scr)); state.pickFace = hit ? hit.id : null; drawPlane(); if (hit) setStatus('面片 ' + hit.id + (state.w.topCell.get(hit.id) ? ' · 主要属于格子 ' + state.w.topCell.get(hit.id)[0].replace(',', ' 行 ') + ' 列（切回 3D 手可看到它的位置）' : ''), ''); return; }
      if (!readOnly && state.mode === 'corners' && e.button === 0 && state.layout) { const b = hand.getBoundingClientRect(); pickCorner((e.clientX - b.left) * hand.width / b.width, (e.clientY - b.top) * hand.height / b.height); return; }
      const paint = !readOnly && (state.mode === 'paint' || state.mode === 'erase') && e.button === 0;
      drag = { x: e.clientX, y: e.clientY, paint, erase: state.mode === 'erase' || e.shiftKey, any: false };
      if (paint) { const b = hand.getBoundingClientRect(); drag.any = paintAt((e.clientX - b.left) * hand.width / b.width, (e.clientY - b.top) * hand.height / b.height, drag.erase); drawHand(); }
    });
    hand.addEventListener('pointermove', e => {
      if (!drag) return;
      if (drag.paint) { const b = hand.getBoundingClientRect(); drag.any = paintAt((e.clientX - b.left) * hand.width / b.width, (e.clientY - b.top) * hand.height / b.height, drag.erase) || drag.any; drawHand(); return; }
      state.cam.yaw += (e.clientX - drag.x) * .01; state.cam.pitch = clamp(state.cam.pitch + (e.clientY - drag.y) * .01, -1.5, 1.5); drag.x = e.clientX; drag.y = e.clientY; drawHand();
    });
    hand.addEventListener('pointerup', () => { if (drag && drag.any) { const msg = status.textContent; dropStaleCorners(); changed(); } drag = null; });
    hand.addEventListener('wheel', e => { e.preventDefault(); state.cam.dist = clamp(state.cam.dist * Math.exp(e.deltaY * .001), .2, 2); drawHand(); }, { passive: false });

    // ---------------------------------------------------------------- actions / sizing
    btnReload.onclick = () => { if (!state.dirty || confirm('放弃未保存的修改并重新读取？')) load(); };
    btnDefault.onclick = () => { if (!state.def || !confirm('恢复为默认布局（说明书彩色区域、默认方向和默认手面）？')) return; state.layout = JSON.parse(JSON.stringify(state.def)); changed(); };
    btnSave.onclick = async () => {
      btnSave.disabled = true; setStatus('保存中…');
      try {
        const res = await postJSON('/api/calibration/touch-layout/save', { parentSha256: state.sha, label: labelIn.value, layout: state.layout, bendFrom: state.bendFrom || null });
        state.version = null; state.dirty = false; await load();
        setStatus('已保存为 v' + res.saved.version + '，跟随最新版本的录制已改用它 · 03 重新计算后生效', 'ok');
      } catch (e) { setStatus('保存失败：' + e.message, 'error'); } finally { renderHead(); }
    };
    function fit(canvas, aspect, minH, maxH) {
      const w = Math.max(220, canvas.clientWidth || canvas.parentNode.clientWidth || 300); const h = Math.min(maxH || 1e9, Math.max(minH, Math.round(w * aspect)));
      canvas.style.height = h + 'px'; canvas.width = Math.round(w * devicePixelRatio); canvas.height = Math.round(h * devicePixelRatio);
    }
    function draw() { drawGrid(); drawHand(); }
    function resize() { fit(grid, ROWS / COLS * .92, 240, 430); fit(hand, .9, 260, 440); draw(); }
    const ro = typeof ResizeObserver === 'function' ? new ResizeObserver(resize) : null; if (ro) ro.observe(root); else window.addEventListener('resize', resize);
    renderBars(); load();
    return { reload: load, element: root, isDirty: () => state.dirty, destroy() { if (ro) ro.disconnect(); root.remove(); } };
  }
  window.EgoTouchLayout = { mount, mapLayout, regions: REGIONS };
})();
