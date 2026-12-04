/* 03 hand–camera calibration check (read only; owner: 03; profiles are owned and edited by 01).
 *
 * window.EgoHand03Calibration.mount(container, {recordingId, seg, apiBase, token, traceUrl?, onSeek?})
 *   The view has no timeline of its own: it follows the page's playback (setTimeS); clicking the wrist-tag bar
 *   calls onSeek(time) so the page jumps there (owner 2026-12-01).
 *
 * Shows the calibration profile of the RECORDING (all its segments use it): parameters, the error against a reference
 * where one exists, and an overlay check on cam0 / cam1 over the segment's frames. Nothing here edits a profile or
 * starts a computation; calibration is set and corrected in 01 ("设备与标定"). A problem can be marked for 01:
 *   GET  {apiBase}/api/calibration/recordings/<rid>/profile -> {activeProfileId, version, sha256, profile}
 *   POST {apiBase}/api/calibration/recordings/<rid>/issues  {issue}     (until 01 provides it: download / copy the issue)
 * Without the 01 profile API the view shows the wrist_from_marker the delivery was built with (declared install).
 *
 * Data: the segment's hand03-touch-trace.json `handCameraCalibration` block (per grid frame worldFromMarker of ID1 and
 * cameraFromWorld, both camera models, cam1FromCam0, optional reference) and the 03 wrist-local joints.
 */
(function () {
  'use strict';
  const POINTERS = ['manifest-03-human_emf_tip_ik-30hz.json', 'manifest-03-human_emf_clean_v2-30hz.json'];   // default 03 hand first
  const CH = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8, 9], [0, 10, 11, 12, 13, 14], [0, 15, 16, 17, 18, 19], [0, 20, 21, 22, 23, 24]];
  const STATUS_LABEL = { draft: '草稿', validated: '已验证', archived: '已归档', operator_adjusted: '操作员已调整' };
  const EXO_STATUS = { exo_mono_measured: '看到标签并测出腕位', fit_rejected: '看到标签但拟合被拒', no_marker: '没看到标签' };
  const FUSED = { stereo_only: '腕位只用头戴双目', exo_only: '腕位只用 EXO', fused_ivw: '腕位双目+EXO 融合', none: '该帧无腕位' };
  const WARN_MEDIAN_DEG = 2.0;     // reference error above which the view suggests checking the calibration
  const ISSUE_KINDS = [['direction', '手的朝向不对'], ['offset', '手整体偏移'], ['frames', '个别帧对不上'], ['tag', '标签位姿可疑'], ['other', '其他']];

  // ---------------------------------------------------------------- math (exported for checks)
  const M = {
    mul(a, b) { const o = []; for (let i = 0; i < 4; i++) { o.push([]); for (let j = 0; j < 4; j++) { let s = 0; for (let k = 0; k < 4; k++) s += a[i][k] * b[k][j]; o[i].push(s); } } return o; },
    inv(a) { const R = [[a[0][0], a[1][0], a[2][0]], [a[0][1], a[1][1], a[2][1]], [a[0][2], a[1][2], a[2][2]]]; const t = [0, 1, 2].map(i => -(R[i][0] * a[0][3] + R[i][1] * a[1][3] + R[i][2] * a[2][3])); return [[...R[0], t[0]], [...R[1], t[1]], [...R[2], t[2]], [0, 0, 0, 1]]; },
    from34(r) { return r ? [[r[0], r[1], r[2], r[3]], [r[4], r[5], r[6], r[7]], [r[8], r[9], r[10], r[11]], [0, 0, 0, 1]] : null; },
    fromRT(R, t) { return [[...R[0], t[0]], [...R[1], t[1]], [...R[2], t[2]], [0, 0, 0, 1]]; },
    apply(T, p) { return [0, 1, 2].map(i => T[i][0] * p[0] + T[i][1] * p[1] + T[i][2] * p[2] + T[i][3]); },
    eulerToR([a, b, c]) {   // extrinsic XYZ, degrees: R = Rz(c) Ry(b) Rx(a)
      const [x, y, z] = [a, b, c].map(v => v * Math.PI / 180), cx = Math.cos(x), sx = Math.sin(x), cy = Math.cos(y), sy = Math.sin(y), cz = Math.cos(z), sz = Math.sin(z);
      return [[cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx], [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx], [-sy, cy * sx, cy * cx]];
    },
    RToEuler(R) {
      const sy = -R[2][0], y = Math.asin(Math.max(-1, Math.min(1, sy)));
      let x, z;
      if (Math.abs(sy) < 0.999999) { x = Math.atan2(R[2][1], R[2][2]); z = Math.atan2(R[1][0], R[0][0]); }
      else { x = Math.atan2(-R[1][2], R[1][1]); z = 0; }
      return [x, y, z].map(v => v * 180 / Math.PI);
    },
    RToQuatXYZW(R) {
      const tr = R[0][0] + R[1][1] + R[2][2]; let x, y, z, w;
      if (tr > 0) { const s = Math.sqrt(tr + 1) * 2; w = s / 4; x = (R[2][1] - R[1][2]) / s; y = (R[0][2] - R[2][0]) / s; z = (R[1][0] - R[0][1]) / s; }
      else if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) { const s = Math.sqrt(1 + R[0][0] - R[1][1] - R[2][2]) * 2; w = (R[2][1] - R[1][2]) / s; x = s / 4; y = (R[0][1] + R[1][0]) / s; z = (R[0][2] + R[2][0]) / s; }
      else if (R[1][1] > R[2][2]) { const s = Math.sqrt(1 + R[1][1] - R[0][0] - R[2][2]) * 2; w = (R[0][2] - R[2][0]) / s; x = (R[0][1] + R[1][0]) / s; y = s / 4; z = (R[1][2] + R[2][1]) / s; }
      else { const s = Math.sqrt(1 + R[2][2] - R[0][0] - R[1][1]) * 2; w = (R[1][0] - R[0][1]) / s; x = (R[0][2] + R[2][0]) / s; y = (R[1][2] + R[2][1]) / s; z = s / 4; }
      return [x, y, z, w];
    },
    angleDeg(R1, R2) { let tr = 0; for (let i = 0; i < 3; i++) for (let k = 0; k < 3; k++) tr += R1[k][i] * R2[k][i]; return Math.acos(Math.max(-1, Math.min(1, (tr - 1) / 2))) * 180 / Math.PI; },
    project(p, cam) {   // device Kannala-Brandt (ego_capture.hand_openxr_tracking.project_points)
      if (!(p[2] > 0.05)) return null;
      const x = p[0] / p[2], y = p[1] / p[2], r = Math.hypot(x, y), th = Math.atan(r), D = cam.D, t2 = th * th;
      const thd = th * (1 + D[0] * t2 + D[1] * t2 * t2 + D[2] * t2 * t2 * t2 + D[3] * t2 * t2 * t2 * t2);
      const s = r > 1e-12 ? thd / r : 1;
      return [cam.fx * x * s + cam.cx, cam.fy * y * s + cam.cy];
    },
    quantile(values, q) { const v = values.filter(Number.isFinite).sort((a, b) => a - b); if (!v.length) return NaN; const i = (v.length - 1) * q, lo = Math.floor(i); return v[lo] + (v[Math.min(lo + 1, v.length - 1)] - v[lo]) * (i - lo); },
    frameError(cal, local, T_wm, i) {   // median angle (deg) between 03 joints (cam0) and the reference rays of frame i
      const ref = cal && cal.reference, rays = ref && ref.rays[i];
      const wm = M.from34(cal.frames.worldFromMarker[i]), cw = M.from34(cal.frames.cameraFromWorld[i]), pts = local[i];
      if (!rays || !wm || !cw || !pts || !T_wm) return NaN;
      const T = M.mul(cw, M.mul(wm, M.inv(T_wm)));
      return M.quantile(ref.jointIndices.map((j, k) => { const p = M.apply(T, pts[j]), n = Math.hypot(...p), r = rays[k];
        return Math.acos(Math.max(-1, Math.min(1, (p[0] * r[0] + p[1] * r[1] + p[2] * r[2]) / n))) * 180 / Math.PI; }), .5);
    },
    referenceError(cal, local, T_wm) {
      if (!cal || !cal.reference || !T_wm) return null;
      const per = cal.reference.rays.map((_, i) => M.frameError(cal, local, T_wm, i)).filter(Number.isFinite);
      return per.length ? { median: M.quantile(per, .5), p90: M.quantile(per, .9), frames: per.length } : null;
    },
  };

  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const fmt = (v, d = 1) => Number.isFinite(v) ? Number(v).toFixed(d) : '—';
  const short = s => s ? String(s).slice(0, 12) : '—';
  const Rof = T => T.slice(0, 3).map(r => r.slice(0, 3));
  function installOf(profile, idx = 1) {
    const m = (profile && profile.markers || []).find(x => x.idx === idx);
    const w = m && m.wrist_from_marker;
    return w ? M.fromRT(w.rotation, w.translationM) : null;
  }

  function mount(container, opts) {
    opts = opts || {};
    const st = { rid: opts.recordingId, seg: opts.seg, api: opts.apiBase, token: opts.token, apiReady: false,
      active: null, profile: null, sha: null, version: null, install: null, declared: null, trace: null, frame: 0,
      destroyed: false, issues: [] };
    const root = el('div', 'h03cal');
    const head = el('div', 'h03cal-head');
    const title = el('div', 'h03cal-title');
    title.append(el('strong', null, '03 · 手与相机空间标定（只读检查）'), el('span', 'h03cal-sub', '录制 ' + (st.rid || '—') + (st.seg ? ' · 当前片段 ' + st.seg : '')));
    const status = el('div', 'h03cal-status', '读取中…');
    head.append(title, status);
    const scope = el('p', 'h03cal-note h03cal-scope', '标定档案按录制设定，整条录制的所有片段共用；设置与修正在 01「设备与标定」完成，03 只做检查。');
    const badges = el('div', 'h03cal-badges');
    const body = el('div', 'h03cal-body');
    const params = el('div', 'h03cal-params');
    const view = el('div', 'h03cal-view');
    const cams = el('div', 'h03cal-cams');
    const canvases = [0, 1].map(eye => { const c = el('canvas', 'h03cal-canvas'); c.dataset.eye = String(eye); cams.append(c); return c; });
    // EXO (01 exoCamera): a third view, the hand of the same frame projected into the EXO camera over its video frame
    const exoCanvas = el('canvas', 'h03cal-canvas'); exoCanvas.dataset.eye = 'exo'; exoCanvas.hidden = true; cams.append(exoCanvas);
    const exoVideo = document.createElement('video'); exoVideo.muted = true; exoVideo.preload = 'auto'; exoVideo.playsInline = true;
    const exo = { cam: null, pts: null, obs: null, fused: null, grid: null, frame: -1, ready: false, side: 'left' };
    const slider = el('input', 'h03cal-slider'); slider.type = 'range'; slider.min = '0'; slider.max = '0'; slider.value = '0';
    const timeLabel = el('span', 'h03cal-time', '—');
    const vbar = el('div', 'h03cal-bar'); vbar.append(slider, timeLabel);
    slider.hidden = true;     // no separate timeline: the frame follows the page playback (setTimeS)
    // wrist-tag timeline (01 delivery): one bar, one colour per camera, accepted solid / rejected hatched
    const tagBox = el('div', 'h03cal-tags');
    const tagCanvas = el('canvas'); tagCanvas.style.cssText = 'display:block;width:100%;height:46px;cursor:pointer;border-radius:4px';
    const tagLegend = el('p', 'h03cal-note', '');
    tagBox.append(tagCanvas, tagLegend);
    const legend = el('p', 'h03cal-note', '红色：按本录制档案计算的手；黄色（如有）：参照（旧流程手型，非真值）；坐标轴：ID1 标签 x 红、y 绿、z 蓝。左 cam0，中 cam1，右 EXO（01 有 EXO 时显示，标出该帧 EXO 是否识别到标签、腕位用了哪路）。');
    const metrics = el('div', 'h03cal-metrics');
    view.append(cams, vbar, tagBox, legend, metrics);
    body.append(params, view);
    const actions = el('div', 'h03cal-actions');
    const btnIssue = el('button', 'small primary', '标记问题…'); btnIssue.type = 'button';
    const btnReload = el('button', 'small', '重新读取'); btnReload.type = 'button';
    const issueNote = el('span', 'h03cal-note', '');
    actions.append(btnIssue, btnReload, issueNote);
    const issueList = el('div', 'h03cal-progress');
    const modal = el('div', 'h03cal-modal'); modal.hidden = true;
    root.append(head, scope, badges, body, actions, issueList, modal);
    container.replaceChildren(root);
    const setStatus = (t, kind) => { status.textContent = t; status.dataset.kind = kind || ''; };

    async function api(method, path, body) {
      if (!st.api || !st.token) throw Object.assign(Error('本地计算服务未连接'), { offline: true });
      const o = { method, headers: { Authorization: 'Bearer ' + st.token }, cache: 'no-store' };
      if (body) { o.headers['Content-Type'] = 'application/json'; o.body = JSON.stringify(body); }
      let res; try { res = await fetch(st.api + path, o); } catch (e) { throw Object.assign(Error('01 接口未就绪'), { offline: true }); }
      let data = null; try { data = await res.json(); } catch (_) { /* empty */ }
      if (res.status === 404 && data && data.error === 'route_not_found') throw Object.assign(Error('01 接口未就绪'), { offline: true });
      if (!res.ok) throw Object.assign(Error((data && data.error) || ('请求失败 ' + res.status)), { status: res.status, data });
      return data;
    }
    async function json(url) { const r = await fetch(new URL(url, document.baseURI), { cache: 'no-store' }); if (!r.ok) throw Error(url + ' ' + r.status); return r.json(); }
    async function loadTrace() {
      if (opts.traceUrl) return json(opts.traceUrl);
      for (const name of POINTERS) {
        let p = null; try { p = await json('viewer/computed/' + st.seg + '/' + name); } catch (_) { continue; }
        try { const t = await json(String(p.handCleanUrl).replace(/[^/]+$/, 'hand03-touch-trace.json')); t._method = name; return t; } catch (_) { /* next */ }
      }
      throw Error('no 03 hand trace');
    }

    async function reload() {
      setStatus('读取中…');
      try { st.trace = await loadTrace(); } catch (e) { st.trace = null; }
      const cal = st.trace && st.trace.handCameraCalibration;
      st.declared = cal && cal.declaredWristFromMarker;
      st.apiReady = false; st.profile = null; st.active = null; st.version = null; st.sha = null;
      try {
        const got = await api('GET', '/api/calibration/recordings/' + encodeURIComponent(st.rid) + '/profile');
        st.apiReady = true; st.active = got.activeProfileId; st.version = got.version; st.sha = got.sha256; st.profile = got.profile;
        setStatus('本录制档案 ' + st.active + ' · 版本 ' + st.version, 'ok');
      } catch (e) {
        setStatus(e.offline ? '01 档案接口未就绪：显示交付所用的声明安装' : '档案读取失败：' + e.message, e.offline ? 'warn' : 'error');
      }
      st.install = installOf(st.profile) || st.declared;
      await loadExo();
      const n = cal ? cal.frames.worldFromMarker.length : 0;
      slider.max = String(Math.max(0, n - 1)); if (st.frame >= n) st.frame = 0; slider.value = String(st.frame);
      if (Number.isFinite(st.wantTime) && st.trace && st.trace.frames && st.trace.frames.timeS) {   // follow the page's current time
        const ts = st.trace.frames.timeS; let best = 0;
        for (let i = 1; i < ts.length; i++) if (Math.abs(ts[i] - st.wantTime) < Math.abs(ts[best] - st.wantTime)) best = i;
        st.frame = Math.min(best, Math.max(0, n - 1)); slider.value = String(st.frame);
      }
      renderBadges(); renderParams(); renderMetrics(); resize();
      if (!cal) setStatus('该片段的 03 处理记录里还没有标定检查数据（需用新版 03 重算）', 'warn');
    }

    function renderBadges() {
      badges.replaceChildren();
      const cal = st.trace && st.trace.handCameraCalibration, dp = cal && cal.deliveryProfile, p = st.profile || {};
      const add = (t, kind) => { const b = el('span', 'h03cal-badge', t); b.dataset.kind = kind || ''; badges.append(b); };
      add(st.apiReady ? '本录制档案 ' + st.active + ' · v' + st.version + ' · ' + short(st.sha) + ' · ' + (STATUS_LABEL[p.status] || p.status || '—')
        : '本录制档案：01 接口未就绪（显示声明安装）', st.apiReady ? '' : 'warn');
      add('交付使用 ' + (dp ? dp.id + ' · v' + dp.version + ' · ' + short(dp.sha256) : '未注明（01 尚未提供 calibrationProfile）'));
      if (dp && st.apiReady && (dp.id !== st.active || dp.sha256 !== st.sha)) add('交付尚未更新：03 结果仍按旧档案计算', 'warn');
      if (cal) add('标签位姿来源：' + cal.markerSource.join('、'), cal.markerSource.includes('delivery_markers') ? '' : 'warn');
      const pc = cal && cal.profileConsistency;
      if (pc) add(pc.status === 'consistent' ? '交付腕与档案一致（' + pc.frames + ' 帧，最大 ' + pc.maxRotationDeg + '° / ' + pc.maxTranslationMm + ' mm）'
        : pc.status === 'inconsistent' ? '交付腕与档案不一致：最大 ' + pc.maxRotationDeg + '° / ' + pc.maxTranslationMm + ' mm，请回 01 检查'
        : '交付腕与档案一致性：无法核对（' + (pc.reason || '') + '）', pc.status === 'consistent' ? '' : pc.status === 'inconsistent' ? 'error' : 'warn');
    }
    function renderParams() {
      params.replaceChildren();
      const T = st.install;
      if (!T) { params.append(el('p', 'h03cal-note', '没有 ID1 的安装参数。')); return; }
      const R = Rof(T), t = [0, 1, 2].map(i => T[i][3]), e = M.RToEuler(R), q = M.RToQuatXYZW(R);
      const box = el('div', 'h03cal-group'); box.append(el('h4', null, 'ID1 · wrist_from_marker（标签在腕坐标系中的安装）'));
      const dl = el('dl', 'h03cal-dl');
      const rows = [['平移 x 手背 / y 拇指 / z 指尖', t.map(v => fmt(v * 1000)).join(' / ') + ' mm'],
        ['旋转（XYZ 外旋欧拉角）', e.map(v => fmt(v, 2)).join(' / ') + ' °'], ['四元数 xyzw', q.map(v => fmt(v, 4)).join(', ')]];
      if (st.declared && st.profile) {
        const Rd = Rof(st.declared);
        rows.push(['相对声明值', '旋转 ' + fmt(M.angleDeg(Rd, R), 2) + '°；平移 ' + [0, 1, 2].map(i => fmt((t[i] - st.declared[i][3]) * 1000)).join(' / ') + ' mm']);
      }
      const marker = st.profile && st.profile.markers && st.profile.markers.find(x => x.idx === 1);
      rows.push(['标签边长', ((marker && marker.sizeMm) || 58) + ' mm']);
      rows.push(['相机外参 cameraExtrinsics', st.profile && st.profile.cameraExtrinsics ? JSON.stringify(st.profile.cameraExtrinsics) : '由 01 提供']);
      const prov = st.profile && st.profile.provenance;
      if (prov && prov.method) rows.push(['来源', (st.profile.source || '') + '：' + prov.method]);
      if (prov && prov.errorOnNewDelivery) { const x = prov.errorOnNewDelivery; rows.push(['档案记录的误差', '方向中位 ' + x.directionDegMedian + '°，图像中位 ' + x.imagePxMedian + ' px（' + (x.reference || '') + '）']); }
      for (const [k, v] of rows) dl.append(el('dt', null, k), el('dd', null, v));
      box.append(dl); params.append(box);
      if (st.profile && st.profile.notes) params.append(el('p', 'h03cal-note', st.profile.notes));
    }
    function renderMetrics() {
      metrics.replaceChildren();
      const cal = st.trace && st.trace.handCameraCalibration, local = st.trace && st.trace.frames && st.trace.frames.localJoints;
      if (!cal || !cal.reference || !local) { metrics.append(el('p', 'h03cal-note', '该片段没有参照（旧流程手型或图像指尖点），请看画面叠加目视检查。')); return; }
      const a = M.referenceError(cal, local, st.install), f = M.frameError(cal, local, st.install, st.frame);
      const dl = el('dl', 'h03cal-dl');
      dl.append(el('dt', null, '整段方向误差'), el('dd', null, a ? '中位 ' + fmt(a.median, 2) + '°，P90 ' + fmt(a.p90, 2) + '°（' + a.frames + ' 帧）' : '—'),
        el('dt', null, '当前帧'), el('dd', null, Number.isFinite(f) ? fmt(f, 2) + '°' : '本帧无参照'));
      metrics.append(el('p', 'h03cal-note', '参照：' + (cal.reference.note || cal.reference.kind) + '（' + cal.reference.source + '）'), dl);
      if (a && a.median > WARN_MEDIAN_DEG) {
        const w = el('p', 'h03cal-warn', '误差偏大（中位 > ' + WARN_MEDIAN_DEG + '°），标定可能有问题，建议标记后回 01 处理。'); metrics.append(w);
      }
    }

    // ---------------------------------------------------------------- EXO (01 exoCamera + exoObservations + fusedWrists)
    const outFile = path => '/' + String(path).replace(/^outputs\//, '');
    async function loadExo() {
      exo.cam = null; exo.ready = false; exoCanvas.hidden = true; cams.style.gridTemplateColumns = '';
      let d = null; try { d = await json('viewer/computed/' + st.seg + '/manifest-01-delivery.json'); } catch (_) { drawTags(); return; }
      exo.grid = ((d.sampling && d.sampling.frames) || []).map(f => Number(f.time_s));
      exo.side = String(((d.ports || {}).handSamples || {}).side || 'left').toLowerCase();
      exo.fused = (((d.fusedWrists || {})[exo.side] || {}).frames) || null;
      exo.role = (d.exoCamera && d.exoCamera.role) || 'exo';
      const cam = d.exoCamera;
      if (!cam || !cam.present || !cam.video || !cam.intrinsics || !cam.extrinsics) { exo.obs = null; drawTags(); return; }
      exo.cam = cam;
      try {
        const ob = d.exoObservations && d.exoObservations.observations;
        exo.obs = ob && ob.path ? ((await json(outFile(ob.path))).frames || null) : null;
      } catch (_) { exo.obs = null; }
      try {     // media time of each EXO frame: video_pts (1/90000 s) in 01's timestamps csv
        const tsPath = d.exoObservations && d.exoObservations.timestamps && d.exoObservations.timestamps.path;
        if (tsPath) {
          const text = await (await fetch(outFile(tsPath), { cache: 'no-store' })).text();
          const rows = text.trim().split(/\r?\n/).slice(1).map(l => l.split(','));
          exo.pts = new Map(rows.map(r => [Number(r[0]), Number(r[1]) / 90000]));
        }
      } catch (_) { exo.pts = null; }
      exoVideo.onloadeddata = () => { exo.ready = true; exo.frame = -1; drawExo(); };
      exoVideo.onseeked = () => drawExo(true);
      exoVideo.src = outFile(cam.video.path);
      exoCanvas.hidden = false; exoCanvas.style.gridColumn = ''; cams.style.gridTemplateColumns = 'repeat(3,minmax(0,1fr))';   // cam0 · cam1 · EXO side by side
      drawTags();
    }
    // One bar over the segment: a sub-row per camera (head stereo, EXO), accepted = solid, rejected = hatched,
    // not seen = empty. Accepted / rejected: stereo = fusedWrists sources.stereo used / seen but excluded; EXO = 01 EXO
    // observation measured and used in the wrist, measured but not used (hatched light), fit rejected (hatched).
    const CAM_COLOR = { stereo: [60, 180, 90], exo: [60, 140, 240] };
    function hatch(ctx, rgb) {
      const c = document.createElement('canvas'); c.width = c.height = 6; const g = c.getContext('2d');
      g.strokeStyle = `rgb(${rgb})`; g.lineWidth = 1.6; g.beginPath(); g.moveTo(0, 6); g.lineTo(6, 0); g.stroke();
      return ctx.createPattern(c, 'repeat');
    }
    function tagRows() {
      const rows = [];
      if (exo.fused && exo.grid) rows.push({ key: 'stereo', label: '头戴双目', items: exo.fused.map((f, i) => {
        const s = (f.sources || {}).stereo || {};
        return { t: exo.grid[f.gridIndex != null ? f.gridIndex : i], w: 1 / 30, kind: s.used ? 'accepted' : (s.origin || s.excluded) ? 'rejected' : null,
                 why: s.excluded || null };
      }) });
      if (exo.cam) {
        const used = new Set((exo.fused || []).filter(f => ((f.sources || {}).exo || {}).used).map(f => f.sources.exo.exoFrame));
        rows.push({ key: 'exo', label: 'EXO（' + exo.role + '）', items: (exo.obs || []).map(f => {
          const h = (f.hands || {})[exo.side] || {};
          return { t: Number(f.hostTimeS), w: 0.064, kind: h.status === 'exo_mono_measured' ? (used.has(f.exoFrame) ? 'accepted' : 'measured') : h.status === 'fit_rejected' ? 'rejected' : null };
        }) });
      }
      return rows;
    }
    function drawTags() {
      const rows = tagRows(), dpr = devicePixelRatio || 1;
      tagBox.hidden = !rows.length || !exo.grid || !exo.grid.length; if (tagBox.hidden) return;
      const w = Math.max(200, tagCanvas.clientWidth || 600), rowH = 14, h = 8 + rows.length * (rowH + 3) + 12;
      tagCanvas.style.height = h + 'px'; tagCanvas.width = Math.round(w * dpr); tagCanvas.height = Math.round(h * dpr);
      const ctx = tagCanvas.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = '#0f1823'; ctx.fillRect(0, 0, w, h);
      const t0 = exo.grid[0], t1 = exo.grid[exo.grid.length - 1] + 1 / 30, x0 = 86, x1 = w - 6, X = t => x0 + (t - t0) / Math.max(t1 - t0, 1e-6) * (x1 - x0);
      ctx.font = '11px system-ui';
      rows.forEach((r, n) => {
        const y = 6 + n * (rowH + 3), rgb = CAM_COLOR[r.key];
        ctx.fillStyle = '#cfd8e3'; ctx.fillText(r.label, 4, y + 11);
        ctx.fillStyle = 'rgba(127,147,166,.14)'; ctx.fillRect(x0, y, x1 - x0, rowH);
        const solid = `rgb(${rgb})`, light = `rgba(${rgb},.45)`, pat = hatch(ctx, rgb);
        for (const it of r.items) {
          if (!it.kind || !(it.t + it.w >= t0 && it.t <= t1)) continue;
          const a = X(Math.max(it.t, t0)), b = Math.max(a + 1.5, X(Math.min(it.t + it.w, t1)));
          ctx.fillStyle = it.kind === 'accepted' ? solid : it.kind === 'measured' ? light : pat;
          ctx.fillRect(a, y, b - a, rowH);
          if (it.kind === 'rejected') { ctx.strokeStyle = '#e9a03c'; ctx.lineWidth = 1; ctx.strokeRect(a + .5, y + .5, b - a - 1, rowH - 1); }
        }
      });
      for (let s2 = Math.ceil(t0); s2 <= t1; s2++) { const x = X(s2); ctx.fillStyle = '#8ea3b3'; ctx.fillRect(x, h - 10, 1, 4); ctx.fillText(s2 + ' s', x + 2, h - 1); }
      const ts = st.trace && st.trace.frames && st.trace.frames.timeS, cur = ts ? ts[st.frame] : exo.grid[st.frame];
      if (Number.isFinite(cur)) { ctx.strokeStyle = '#ffd24a'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(X(cur), 2); ctx.lineTo(X(cur), h - 11); ctx.stroke(); }
      tagCanvas._geom = { x0, x1, t0, t1 };
      tagLegend.textContent = '腕标签识别（来自 01，与上面帧滑条同一时间）：每台相机一种颜色——绿 = 头戴双目，蓝 = EXO。' +
        '实心 = 识别到并采用（用于腕位）；斜线 + 橙框 = 识别到但被拒（双目：被排除；EXO：拟合被拒）；浅色 = EXO 测到但腕位没用上；空白 = 没识别到。三个画面跟随页面播放；点击这条跳到该时刻。';
    }
    tagCanvas.addEventListener('click', e => {
      const g = tagCanvas._geom; if (!g || !exo.grid) return;
      const b = tagCanvas.getBoundingClientRect(), t = g.t0 + (e.clientX - b.left - g.x0) / (g.x1 - g.x0) * (g.t1 - g.t0);
      if (typeof opts.onSeek === 'function') { opts.onSeek(t); return; }   // the page seeks; setTimeS follows
      let best = 0; for (let i = 1; i < exo.grid.length; i++) if (Math.abs(exo.grid[i] - t) < Math.abs(exo.grid[best] - t)) best = i;
      const n = st.trace && st.trace.handCameraCalibration ? st.trace.handCameraCalibration.frames.worldFromMarker.length : exo.grid.length;
      st.frame = Math.min(best, n - 1); slider.value = String(st.frame); drawAll(); renderMetrics();
    });
    function exoFrameAt(i) {      // nearest EXO frame (01 grid clock) to grid frame i, within 40 ms
      const T = exo.cam && exo.cam.frames && exo.cam.frames.timeS, t = exo.grid && exo.grid[i];
      if (!T || !T.length || !Number.isFinite(t)) return -1;
      let lo = 0, hi = T.length - 1;
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (T[m] <= t) lo = m; else hi = m; }
      const k = Math.abs(T[hi] - t) < Math.abs(T[lo] - t) ? hi : lo;
      return Math.abs(T[k] - t) <= 0.04 ? k : -1;
    }
    function exoProject(pc) {     // OpenCV pinhole + k1 k2 p1 p2 k3, EXO pixels
      if (!(pc[2] > 0.05)) return null;
      const K = exo.cam.intrinsics.K, D = exo.cam.intrinsics.D || [0, 0, 0, 0, 0];
      const x = pc[0] / pc[2], y = pc[1] / pc[2], r2 = x * x + y * y, rad = 1 + D[0] * r2 + D[1] * r2 * r2 + (D[4] || 0) * r2 * r2 * r2;
      const xd = x * rad + 2 * D[2] * x * y + D[3] * (r2 + 2 * x * x), yd = y * rad + D[2] * (r2 + 2 * y * y) + 2 * D[3] * x * y;
      return [K[0][0] * xd + K[0][2], K[1][1] * yd + K[1][2]];
    }
    function drawExo(fromSeek) {
      if (!exo.cam || exoCanvas.hidden) return;
      const ctx = exoCanvas.getContext('2d'), W = exoCanvas.width, H = exoCanvas.height; if (!W) return;
      const i = st.frame, k = exoFrameAt(i), dpr = devicePixelRatio || 1;
      if (!fromSeek && k >= 0 && k !== exo.frame && exo.ready) {
        exo.frame = k;
        const tm = exo.pts && exo.pts.has(k) ? exo.pts.get(k) : (k + 0.5) * (exoVideo.duration || 0) / (exo.cam.video.frames || 1);
        if (Number.isFinite(tm)) { try { exoVideo.currentTime = Math.max(0, tm + 0.001); } catch (_) { /* not seekable yet */ } }
      }
      ctx.fillStyle = '#0f1823'; ctx.fillRect(0, 0, W, H);
      const cw = exo.cam.intrinsics.width || 1280, chh = exo.cam.intrinsics.height || 720, sx = W / cw, sy = H / chh;
      if (k >= 0 && exo.ready && exo.frame === k && exoVideo.readyState >= 2) ctx.drawImage(exoVideo, 0, 0, W, H);
      const cal = st.trace && st.trace.handCameraCalibration;
      const local = st.trace && st.trace.frames && st.trace.frames.localJoints && st.trace.frames.localJoints[i];
      const wm = cal && M.from34(cal.frames.worldFromMarker[i]);
      const camFromWorldExo = M.inv(exo.cam.extrinsics.T_world_from_camera);
      const fromAxes = w => w && w.origin && w.axes ? M.fromRT([[w.axes[0][0], w.axes[1][0], w.axes[2][0]], [w.axes[0][1], w.axes[1][1], w.axes[2][1]], [w.axes[0][2], w.axes[1][2], w.axes[2][2]]], w.origin) : null;
      const fz = exo.fused && exo.fused[i];
      const ob = k >= 0 && exo.obs && exo.obs[k] && exo.obs[k].hands && exo.obs[k].hands[exo.side];
      // world <- wrist of the 03 result (tag pose x install), else 01's fused wrist (what tip_ik used)
      const worldFromWrist = wm && st.install ? M.mul(wm, M.inv(st.install)) : fromAxes(fz && fz.wrist);
      const drawHand = (Tw, color, width) => {
        if (!Tw || !local) return false;
        const T = M.mul(camFromWorldExo, Tw), pts = local.map(q => exoProject(M.apply(T, q)));
        ctx.strokeStyle = color; ctx.lineWidth = width * dpr; ctx.lineCap = 'round';
        for (const chn of CH) { ctx.beginPath(); let on = false; for (const j of chn) { const q = pts[j]; if (!q) { on = false; continue; } if (on) ctx.lineTo(q[0] * sx, q[1] * sy); else ctx.moveTo(q[0] * sx, q[1] * sy); on = true; } ctx.stroke(); }
        ctx.fillStyle = color; for (const q of pts) if (q) { ctx.beginPath(); ctx.arc(q[0] * sx, q[1] * sy, 2.2 * dpr, 0, Math.PI * 2); ctx.fill(); }
        const o = exoProject(M.apply(T, [0, 0, 0]));
        [[0.04, 0, 0, '#ff4d4d'], [0, 0.04, 0, '#4dff6a'], [0, 0, 0.04, '#4d8dff']].forEach(([x, y, z, c]) => {
          const q = exoProject(M.apply(T, [x, y, z])); if (!o || !q) return;
          ctx.strokeStyle = c; ctx.lineWidth = 2.5 * dpr; ctx.beginPath(); ctx.moveTo(o[0] * sx, o[1] * sy); ctx.lineTo(q[0] * sx, q[1] * sy); ctx.stroke();
        });
        return true;
      };
      const exoWrist = ob && ob.status === 'exo_mono_measured' ? fromAxes(ob.wrist) : null;
      const drewExo = drawHand(exoWrist, 'rgba(70,225,255,.95)', 2);          // EXO's own measured wrist
      const drewRes = drawHand(worldFromWrist, 'rgba(255,80,70,.95)', 2.5);   // the 03 result
      const lines = [k >= 0 ? 'EXO 帧 ' + k + '：' + (ob ? (EXO_STATUS[ob.status] || ob.status) + (ob.markerIds && ob.markerIds.length ? '（标签 ' + ob.markerIds.join('、') + '）' : '') : '无识别记录')
        : '该时刻没有 EXO 画面（±40 ms）', fz ? (FUSED[fz.method] || fz.method) : '',
        (drewRes ? '红 = 03 结果手' + (wm ? '' : '（01 融合腕位）') : '本帧没有腕位，画不出结果手') + (drewExo ? ' · 青 = EXO 自己测到的腕位' : '')];
      ctx.font = `${(W / dpr < 360 ? 9 : 11) * dpr}px system-ui`;
      const L = lines.filter(Boolean);
      L.forEach((t, n) => {     // bottom-left, so the labels do not cover the hand
        const y = H - (L.length - n) * 15 * dpr - 4 * dpr; ctx.fillStyle = 'rgba(0,0,0,.6)'; ctx.fillRect(6 * dpr, y - 12 * dpr, ctx.measureText(t).width + 8 * dpr, 15 * dpr);
        ctx.fillStyle = n === 0 && ob && ob.status === 'exo_mono_measured' ? '#7cf0a0' : '#fff'; ctx.fillText(t, 10 * dpr, y);
      });
      ctx.fillStyle = '#fff'; ctx.font = `${12 * dpr}px system-ui`; ctx.fillText('EXO', W - 40 * dpr, 18 * dpr);
    }

    // ---------------------------------------------------------------- overlay (cam0 + cam1)
    const imgs = [{}, {}];
    function frameImage(eye, i) {
      const cal = st.trace && st.trace.handCameraCalibration; if (!cal) return null;
      const slot = imgs[eye];
      if (slot.i !== i) { slot.i = i; slot.img = new Image(); slot.img.onload = () => drawEye(eye); slot.img.src = cal.frameUrl.replace('{eye}', String(eye)).replace('{index:06d}', String(i).padStart(6, '0')); }
      return slot.img && slot.img.complete && slot.img.naturalWidth ? slot.img : null;
    }
    function camFromWorld(eye, i) {
      const cal = st.trace.handCameraCalibration, cw = M.from34(cal.frames.cameraFromWorld[i]);
      if (!cw) return null;
      return eye === 0 ? cw : (cal.cam1FromCam0 ? M.mul(M.from34(cal.cam1FromCam0), cw) : null);
    }
    function drawEye(eye) {
      const canvas = canvases[eye], ctx = canvas.getContext('2d'), W = canvas.width, H = canvas.height; if (!W) return;
      ctx.fillStyle = '#0f1823'; ctx.fillRect(0, 0, W, H);
      const cal = st.trace && st.trace.handCameraCalibration;
      if (!cal) { ctx.fillStyle = '#9fb3c4'; ctx.font = `${13 * devicePixelRatio}px system-ui`; ctx.fillText('没有标定检查数据', 12, 24); return; }
      const cam = eye === 0 ? cal.cam0 : cal.cam1, i = st.frame, sx = W / cam.width, sy = H / cam.height, im = frameImage(eye, i);
      if (im) ctx.drawImage(im, 0, 0, W, H);
      const line = (pts, color, width) => {
        if (!pts) return; ctx.strokeStyle = color; ctx.lineWidth = width * devicePixelRatio;
        for (const ch of CH) { ctx.beginPath(); let on = false; for (const j of ch) { const p = pts[j]; if (!p) { on = false; continue; } const x = p[0] * sx, y = p[1] * sy; on ? ctx.lineTo(x, y) : ctx.moveTo(x, y); on = true; } ctx.stroke(); }
      };
      const local = st.trace.frames && st.trace.frames.localJoints && st.trace.frames.localJoints[i];
      const wm = M.from34(cal.frames.worldFromMarker[i]), cw = camFromWorld(eye, i);
      if (wm && cw && local && st.install) {
        const T = M.mul(cw, M.mul(wm, M.inv(st.install)));
        line(local.map(p => M.project(M.apply(T, p), cam)), 'rgba(255,80,70,.95)', 2);
      }
      const rays = cal.reference && cal.reference.rays[i];
      if (rays && eye === 0) {   // reference rays are cam0 directions
        const pts = new Array(25).fill(null); cal.reference.jointIndices.forEach((j, k) => { pts[j] = M.project(rays[k].map(v => v * 0.45), cam); });
        line(pts, 'rgba(255,215,0,.85)', 1.5);
      }
      if (wm && cw) {
        const T = M.mul(cw, wm), o = M.project(M.apply(T, [0, 0, 0]), cam);
        [[0.04, 0, 0, '#ff4d4d'], [0, 0.04, 0, '#4dff6a'], [0, 0, 0.04, '#4d8dff']].forEach(([x, y, z, c]) => {
          const p = M.project(M.apply(T, [x, y, z]), cam); if (!o || !p) return;
          ctx.strokeStyle = c; ctx.lineWidth = 3 * devicePixelRatio; ctx.beginPath(); ctx.moveTo(o[0] * sx, o[1] * sy); ctx.lineTo(p[0] * sx, p[1] * sy); ctx.stroke();
        });
      } else { ctx.fillStyle = '#e9c46a'; ctx.font = `${12 * devicePixelRatio}px system-ui`; ctx.fillText('该帧没有 ID1 标签位姿', 10, 20 * devicePixelRatio); }
      ctx.fillStyle = '#fff'; ctx.font = `${12 * devicePixelRatio}px system-ui`; ctx.fillText('cam' + eye, W - 48 * devicePixelRatio, 18 * devicePixelRatio);
    }
    function drawAll() {
      drawEye(0); drawEye(1); drawExo(); drawTags();
      const cal = st.trace && st.trace.handCameraCalibration, ts = st.trace && st.trace.frames && st.trace.frames.timeS;
      timeLabel.textContent = cal ? '帧 ' + (st.frame + 1) + '/' + cal.frames.worldFromMarker.length + (ts && Number.isFinite(ts[st.frame]) ? ' · ' + ts[st.frame].toFixed(3) + ' s' : '') : '—';
    }
    slider.oninput = () => { st.frame = Number(slider.value); drawAll(); renderMetrics(); };
    function resize() {
      if (st.destroyed) return;
      for (const c of [...canvases, exoCanvas]) { if (c.hidden) continue; const w = Math.max(200, c.clientWidth || 320), h = Math.round(w * 9 / 16); c.style.height = h + 'px'; c.width = Math.round(w * devicePixelRatio); c.height = Math.round(h * devicePixelRatio); }
      drawAll();
    }

    // ---------------------------------------------------------------- mark a problem (for 01)
    function issueBody(kind, scopeValue, note) {
      const cal = st.trace && st.trace.handCameraCalibration, local = st.trace && st.trace.frames && st.trace.frames.localJoints;
      const ts = st.trace && st.trace.frames && st.trace.frames.timeS, a = cal ? M.referenceError(cal, local, st.install) : null;
      return { schema: 'ego-03-calibration-issue-v1', recordingId: st.rid, seg: st.seg, frameIndex: st.frame,
        timeS: ts ? ts[st.frame] : null, scope: scopeValue, kind, note,
        profile: st.apiReady ? { id: st.active, version: st.version, sha256: st.sha } : null,
        deliveryProfile: cal ? cal.deliveryProfile : null, markerSource: cal ? cal.markerSource : null,
        referenceError: a, frameError: cal ? M.frameError(cal, local, st.install, st.frame) : null,
        createdAt: new Date().toISOString(), reporter: '03 calibration check' };
    }
    btnIssue.onclick = () => {
      modal.replaceChildren();
      const box = el('div', 'h03cal-modal-box'); box.setAttribute('role', 'dialog'); box.setAttribute('aria-modal', 'true');
      box.append(el('h4', null, '标记标定问题（提交给 01）'));
      const kind = el('select'); for (const [v, t] of ISSUE_KINDS) { const o = el('option', null, t); o.value = v; kind.append(o); }
      const scopeSel = el('select'); for (const [v, t] of [['frame', '当前帧'], ['segment', '当前片段'], ['recording', '整条录制']]) { const o = el('option', null, t); o.value = v; scopeSel.append(o); }
      scopeSel.value = 'segment';
      const note = el('textarea'); note.rows = 3; note.placeholder = '描述看到的问题，例如：手指整体偏向拇指侧约 1 cm';
      const ts = st.trace && st.trace.frames && st.trace.frames.timeS;
      const dl = el('dl', 'h03cal-dl');
      dl.append(el('dt', null, '录制 / 片段'), el('dd', null, st.rid + ' / ' + st.seg),
        el('dt', null, '帧'), el('dd', null, (st.frame + 1) + (ts ? ' · ' + fmt(ts[st.frame], 3) + ' s' : '')),
        el('dt', null, '档案'), el('dd', null, st.apiReady ? st.active + ' v' + st.version : '01 接口未就绪'));
      const field = (label, control) => { const l = el('label', 'h03cal-field h03cal-col'); l.append(el('span', null, label), control); return l; };
      const msg = el('p', 'h03cal-note', '');
      const ok = el('button', 'small primary', '提交'), cancel = el('button', 'small', '取消'); ok.type = cancel.type = 'button';
      const bar = el('div', 'h03cal-actions'); bar.append(ok, cancel);
      box.append(dl, field('问题类型', kind), field('范围', scopeSel), field('说明', note), bar, msg);
      modal.append(box); modal.hidden = false; kind.focus();
      cancel.onclick = () => { modal.hidden = true; };
      ok.onclick = async () => {
        const issue = issueBody(kind.value, scopeSel.value, note.value.trim());
        ok.disabled = true; msg.textContent = '提交中…';
        try {
          const res = await api('POST', '/api/calibration/recordings/' + encodeURIComponent(st.rid) + '/issues', { issue });
          st.issues.push(issue); modal.hidden = true; issueNote.textContent = '已提交给 01' + (res && res.id ? '（' + res.id + '）' : '');
          renderIssues();
        } catch (e) {
          if (!e.offline) { msg.textContent = '提交失败：' + e.message; ok.disabled = false; return; }
          // 01 issue API not available yet: keep the issue on the page and let the operator download or copy it.
          st.issues.push(issue); renderIssues();
          msg.replaceChildren(document.createTextNode('01 问题接口未就绪：已在本页记下，可下载或复制后交给 01。 '));
          const a = el('a', null, '下载 JSON'); a.href = URL.createObjectURL(new Blob([JSON.stringify(issue, null, 1)], { type: 'application/json' }));
          a.download = 'calibration-issue-' + st.rid + '-' + st.frame + '.json';
          const copy = el('button', 'small', '复制'); copy.type = 'button';
          copy.onclick = async () => { try { await navigator.clipboard.writeText(JSON.stringify(issue, null, 1)); copy.textContent = '已复制'; } catch (_) { copy.textContent = '复制失败'; } };
          msg.append(a, document.createTextNode(' '), copy);
          ok.disabled = false; ok.textContent = '重试提交';
        }
      };
    };
    function renderIssues() {
      issueList.replaceChildren(...st.issues.map(x => el('div', 'h03cal-step', '已标记：' + (ISSUE_KINDS.find(k => k[0] === x.kind) || ['', x.kind])[1] + ' · ' +
        ({ frame: '帧 ' + (x.frameIndex + 1), segment: '片段', recording: '整条录制' })[x.scope] + (x.note ? ' · ' + x.note : ''))));
    }

    btnReload.onclick = () => reload();
    const ro = typeof ResizeObserver === 'function' ? new ResizeObserver(resize) : null;
    if (ro) ro.observe(root);
    reload();
    return {
      reload, element: root, seg: st.seg, isDirty: () => false,
      setTimeS(time) {
        if (Number.isFinite(time)) st.wantTime = time;     // applied after the trace arrives when it is not loaded yet
        const ts = st.trace && st.trace.frames && st.trace.frames.timeS; if (!ts || !Number.isFinite(time)) return;
        let best = 0; for (let i = 1; i < ts.length; i++) if (Math.abs(ts[i] - time) < Math.abs(ts[best] - time)) best = i;
        if (best !== st.frame) { st.frame = best; slider.value = String(best); drawAll(); renderMetrics(); }
      },
      destroy() { st.destroyed = true; if (ro) ro.disconnect(); exoVideo.removeAttribute('src'); exoVideo.load(); root.remove(); },
    };
  }

  const api = { version: 4, readOnly: true, mount, math: M };
  if (typeof window !== 'undefined') window.EgoHand03Calibration = api;
  if (typeof module !== 'undefined') module.exports = api;
})();
