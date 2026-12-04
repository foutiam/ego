/* 03 node hand view: raw SDK hand | MANO hand with mapped touch pressure (read only; owner: 03).
 *
 * window.EgoHand03HandView.mount(container, {seg, computedBase}) -> {setTime(t), redraw(), destroy()}
 *
 * A display of the 03 node, not of one 03 method: every registered segment with a 01 delivery shows it.
 * Both panels look from the recording's cam0 at the current frame (01 camera port frames[].cameraFromWorld; CAM0
 * Kannala-Brandt lens from 01's headStereoCalibration: bound profile, else the recording calibration.json), zoomed onto the hand; dragging either panel orbits both together, the wheel zooms.
 *   * 原始 SDK (left, always): the glove SDK skeleton exactly as recorded (01 /ego-capture/api/recorded-tactile
 *     skeleton_pose.positions_local, wrist-local), placed with 01's wrist (delivery fusedWrists, else
 *     handSamples.wrists). Every pressure cell of the 01 glove map is a mini rect (as #handSkeletonCanvas): finger cells
 *     along their finger from the MCP joint to the tip at the map `along`, around the bone at the map `across`
 *     (radial -> palmar -> ulnar); palm cells on the palm quad at their map along / across.
 *   * 手部建模 (right): the MANO hand of the 03 method human_mano_pose, when this segment has it, coloured per face by
 *     the same cell values through 01's W (face = W-weighted mean of its cells); otherwise the panel says so.
 * Cell values = 01 touch.cells30 minus a rest level estimated in the page from the whole recording's raw 01 touch.cells
 * (quiet = lowest 20% of the summed finger cells, per-cell median); unfiltered. One colour scale 0..255. 03 touch_fast is
 * read only for the optional contact rings.
 * Nothing is computed into a result or written here.
 */
(function () {
  'use strict';
  const MANO_POINTER = 'manifest-03-human_mano_pose-30hz.json';
  const TOUCH_POINTER = 'manifest-03-hand03_touch_fast-30hz.json';
  const CHAINS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8, 9], [0, 10, 11, 12, 13, 14], [0, 15, 16, 17, 18, 19], [0, 20, 21, 22, 23, 24]];
  // finger -> SDK joints from the MCP joint to the tip (thumb: MCP 2 -> tip 4)
  const FINGER_CHAIN = { thumb: [2, 3, 4], index: [6, 7, 8, 9], middle: [11, 12, 13, 14], ring: [16, 17, 18, 19], little: [21, 22, 23, 24] };
  const FINGERS = ['拇', '食', '中', '无名', '小'];
  const SKIN = [196, 168, 146];
  const SCALE_MAX = 255;   // counts above rest, the glove's 8-bit range; one scale for both panels and every segment
  // pressure colour ramp (0 -> 1): skin -> amber -> orange-red -> deep red
  const RAMP = [[0, SKIN], [0.15, [236, 196, 90]], [0.45, [245, 130, 48]], [0.75, [222, 52, 40]], [1, [150, 16, 40]]];

  // ------------------------------------------------------------------ npz (zip of .npy) reader
  async function inflate(bytes) {
    const ds = new DecompressionStream('deflate-raw');
    const out = new Response(new Blob([bytes]).stream().pipeThrough(ds));
    return new Uint8Array(await out.arrayBuffer());
  }
  function parseNpy(b) {
    const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
    const major = b[6], hl = major === 1 ? dv.getUint16(8, true) : dv.getUint32(8, true), start = major === 1 ? 10 : 12;
    const header = new TextDecoder().decode(b.subarray(start, start + hl));
    const descr = /'descr':\s*'([^']+)'/.exec(header)[1];
    const shape = (/'shape':\s*\(([^)]*)\)/.exec(header)[1].match(/\d+/g) || []).map(Number);
    const raw = b.slice(start + hl);   // copy: aligned buffer for the typed array
    const n = shape.reduce((a, v) => a * v, 1);
    let data;
    if (descr === '<f4') data = new Float32Array(raw.buffer, 0, n);
    else if (descr === '<f8') data = new Float64Array(raw.buffer, 0, n);
    else if (descr === '|b1' || descr === '|u1') data = new Uint8Array(raw.buffer, 0, n);
    else if (descr === '|i1') data = new Int8Array(raw.buffer, 0, n);
    else if (descr === '<i4') data = new Int32Array(raw.buffer, 0, n);
    else if (descr === '<i2') data = new Int16Array(raw.buffer, 0, n);
    else if (descr === '<i8') data = Float64Array.from(new BigInt64Array(raw.buffer, 0, n), Number);
    else if (/^<U\d+$/.test(descr)) {
      const w = Number(descr.slice(2)), u = new Uint32Array(raw.buffer, 0, n * w);
      data = Array.from({ length: n }, (_, i) => String.fromCodePoint(...Array.from(u.subarray(i * w, i * w + w)).filter(c => c)));
    } else throw new Error('npy dtype ' + descr);
    return { shape, data };
  }
  // Stream one uint8 .npy entry and keep every `step`-th row (a whole recording's glove cells without holding it all).
  async function sampleNpy(body, method, target) {
    let stream = new Blob([body]).stream();
    if (method === 8) stream = stream.pipeThrough(new DecompressionStream('deflate-raw'));
    const reader = stream.getReader();
    let head = new Uint8Array(0), shape = null, rowBytes = 0, step = 1, row = 0, kept = [], pend = new Uint8Array(0);
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      let chunk = value;
      if (!shape) {
        const h = new Uint8Array(head.length + chunk.length); h.set(head); h.set(chunk, head.length); head = h;
        if (head.length < 12) continue;
        const dv = new DataView(head.buffer), major = head[6], hl = major === 1 ? dv.getUint16(8, true) : dv.getUint32(8, true), start = major === 1 ? 10 : 12;
        if (head.length < start + hl) continue;
        const header = new TextDecoder().decode(head.subarray(start, start + hl));
        if (!/'descr':\s*'\|u1'/.test(header)) throw new Error('glove cells: uint8 expected');
        shape = (/'shape':\s*\(([^)]*)\)/.exec(header)[1].match(/\d+/g) || []).map(Number);
        rowBytes = shape.slice(1).reduce((a, v) => a * v, 1); step = Math.max(1, Math.ceil(shape[0] / target));
        chunk = head.subarray(start + hl);
      }
      const all = new Uint8Array(pend.length + chunk.length); all.set(pend); all.set(chunk, pend.length);
      let o = 0;
      for (; o + rowBytes <= all.length; o += rowBytes, row++) if (row % step === 0) kept.push(all.slice(o, o + rowBytes));
      pend = all.slice(o);
    }
    const out = new Uint8Array(kept.length * rowBytes); kept.forEach((r, k) => out.set(r, k * rowBytes));
    return { shape: [kept.length, ...shape.slice(1)], data: out, step, totalRows: shape[0] };
  }

  // HTTP Range access to a .npz: the central directory from the file tail, then each wanted entry alone. null when the
  // server does not answer 206 (the caller downloads the whole file instead).
  function zipEntries(dv, at, size, count) {
    const out = new Map(); let p = at;
    for (let k = 0; k < count && p + 46 <= at + size; k++) {
      const method = dv.getUint16(p + 10, true), nameLen = dv.getUint16(p + 28, true), extraLen = dv.getUint16(p + 30, true), commentLen = dv.getUint16(p + 32, true);
      let csize = dv.getUint32(p + 20, true), lho = dv.getUint32(p + 42, true);
      const name = new TextDecoder().decode(new Uint8Array(dv.buffer, dv.byteOffset + p + 46, nameLen)).replace(/\.npy$/, '');
      if (csize === 0xffffffff || lho === 0xffffffff) {
        let q = p + 46 + nameLen; const end = q + extraLen;
        while (q < end) {
          const id = dv.getUint16(q, true), sz = dv.getUint16(q + 2, true);
          if (id === 1) { let r = q + 4; if (dv.getUint32(p + 24, true) === 0xffffffff) r += 8; if (csize === 0xffffffff) { csize = Number(dv.getBigUint64(r, true)); r += 8; } if (lho === 0xffffffff) lho = Number(dv.getBigUint64(r, true)); }
          q += 4 + sz;
        }
      }
      out.set(name, { method, csize, lho });
      p += 46 + nameLen + extraLen + commentLen;
    }
    return out;
  }
  async function rangeBytes(url, start, end) {
    const r = await fetch(url, { headers: { Range: `bytes=${start}-${end}` }, cache: 'no-store' });
    if (r.status !== 206) throw Object.assign(new Error('no range'), { noRange: true });
    return new Uint8Array(await r.arrayBuffer());
  }
  async function npzDirectory(url) {
    const r = await fetch(url, { headers: { Range: 'bytes=-66000' }, cache: 'no-store' });
    if (r.status !== 206) { try { await r.body?.cancel(); } catch (_) { /* ignore */ } return null; }
    const total = Number(String(r.headers.get('Content-Range') || '').split('/')[1]);
    const tail = new Uint8Array(await r.arrayBuffer()), base = total - tail.length;
    if (!Number.isFinite(total) || base < 0) return null;
    const dv = new DataView(tail.buffer);
    let e = tail.length - 22;
    while (e >= 0 && dv.getUint32(e, true) !== 0x06054b50) e--;
    if (e < 0) return null;
    let count = dv.getUint16(e + 10, true), cdSize = dv.getUint32(e + 12, true), cdOff = dv.getUint32(e + 16, true);
    if (count === 0xffff || cdSize === 0xffffffff || cdOff === 0xffffffff) {      // zip64 end record via its locator
      const l = e - 20; if (l < 0 || dv.getUint32(l, true) !== 0x07064b50) return null;
      const z = Number(dv.getBigUint64(l + 8, true));
      const rec = z >= base ? new DataView(tail.buffer, z - base, 56) : new DataView((await rangeBytes(url, z, z + 55)).buffer);
      count = Number(rec.getBigUint64(32, true)); cdSize = Number(rec.getBigUint64(40, true)); cdOff = Number(rec.getBigUint64(48, true));
    }
    const cd = cdOff >= base ? new DataView(tail.buffer, cdOff - base, cdSize) : new DataView((await rangeBytes(url, cdOff, cdOff + cdSize - 1)).buffer);
    return zipEntries(cd, 0, cdSize, count);
  }
  async function readNpz(url, names, sample) {
    let dir = null;
    try { dir = await npzDirectory(url); } catch (_) { dir = null; }
    if (dir) {
      try {
        const got = await Promise.all(names.filter(n => dir.has(n)).map(async n => {
          const e = dir.get(n), b = await rangeBytes(url, e.lho, e.lho + 30 + 1024 + e.csize - 1);
          const dv = new DataView(b.buffer), ds = 30 + dv.getUint16(26, true) + dv.getUint16(28, true), body = b.subarray(ds, ds + e.csize);
          return [n, sample && sample[n] ? await sampleNpy(body, e.method, sample[n]) : parseNpy(e.method === 8 ? await inflate(body) : body.slice())];
        }));
        return Object.fromEntries(got);
      } catch (err) { if (!err.noRange) throw err; }
    }
    return readNpzWhole(url, names, sample);
  }
  async function readNpzWhole(url, names, sample) {
    const res = await fetch(url, { cache: 'force-cache' });
    if (!res.ok) throw new Error('读取失败 ' + url);
    const buf = new Uint8Array(await res.arrayBuffer()), dv = new DataView(buf.buffer);
    let e = buf.length - 22;
    while (e >= 0 && dv.getUint32(e, true) !== 0x06054b50) e--;
    if (e < 0) throw new Error('不是 npz：' + url);
    const count = dv.getUint16(e + 10, true);
    let p = dv.getUint32(e + 16, true);
    const out = {}, want = new Set(names);
    for (let k = 0; k < count; k++) {
      const method = dv.getUint16(p + 10, true), nameLen = dv.getUint16(p + 28, true), extraLen = dv.getUint16(p + 30, true), commentLen = dv.getUint16(p + 32, true);
      let csize = dv.getUint32(p + 20, true), lho = dv.getUint32(p + 42, true);
      const name = new TextDecoder().decode(buf.subarray(p + 46, p + 46 + nameLen)).replace(/\.npy$/, '');
      if (csize === 0xffffffff || lho === 0xffffffff) {   // zip64 extra field
        let q = p + 46 + nameLen; const end = q + extraLen;
        while (q < end) {
          const id = dv.getUint16(q, true), sz = dv.getUint16(q + 2, true);
          if (id === 1) { let r = q + 4; if (dv.getUint32(p + 24, true) === 0xffffffff) r += 8; if (csize === 0xffffffff) { csize = Number(dv.getBigUint64(r, true)); r += 8; } if (lho === 0xffffffff) lho = Number(dv.getBigUint64(r, true)); }
          q += 4 + sz;
        }
      }
      if (want.has(name)) {
        const ds = lho + 30 + dv.getUint16(lho + 26, true) + dv.getUint16(lho + 28, true);
        const body = buf.subarray(ds, ds + csize);
        out[name] = sample && sample[name] ? await sampleNpy(body, method, sample[name])
          : parseNpy(method === 8 ? await inflate(body) : body.slice());
      }
      p += 46 + nameLen + extraLen + commentLen;
    }
    return out;
  }

  // ------------------------------------------------------------------ math
  const outFile = path => '/' + String(path).replace(/^outputs\//, '');
  function quatToR([x, y, z, w]) {
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]];
  }
  const mv = (R, p) => [R[0][0] * p[0] + R[0][1] * p[1] + R[0][2] * p[2], R[1][0] * p[0] + R[1][1] * p[1] + R[1][2] * p[2], R[2][0] * p[0] + R[2][1] * p[1] + R[2][2] * p[2]];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  function orbit(yaw, pitch) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    return [[cy, sy * sp, sy * cp], [0, cp, -sp], [-sy, cy * sp, cy * cp]];   // Ry(yaw) Rx(pitch)
  }
  function kbNormalized(p, D) {   // Kannala-Brandt, camera coordinates -> distorted normalized image point
    if (!(p[2] > 0.02)) return null;
    const x = p[0] / p[2], y = p[1] / p[2], r = Math.hypot(x, y), th = Math.atan(r), t2 = th * th;
    const thd = th * (1 + D[0] * t2 + D[1] * t2 * t2 + D[2] * t2 * t2 * t2 + D[3] * t2 * t2 * t2 * t2);
    const s = r > 1e-12 ? thd / r : 1;
    return [x * s, y * s];
  }

  function ramp(v) {
    v = Math.max(0, Math.min(1, v));
    for (let k = 1; k < RAMP.length; k++) if (v <= RAMP[k][0]) {
      const [a, ca] = RAMP[k - 1], [b, cb] = RAMP[k], u = (v - a) / (b - a);
      return [0, 1, 2].map(j => ca[j] + (cb[j] - ca[j]) * u);
    }
    return RAMP[RAMP.length - 1][1];
  }

  // ------------------------------------------------------------------ data
  const getJson = async (url, opt) => { const r = await fetch(url, { cache: 'no-store' }); if (!r.ok) { if (opt) return null; throw new Error('读取失败 ' + url); } return r.json(); };
  const nsKey = v => (v === undefined || v === null) ? null : String(v);

  const REST_CACHE = new Map();
  async function recordingRest(url, cells) {
    if (REST_CACHE.has(url)) return REST_CACHE.get(url);
    const job = (async () => {
      const z = await readNpz(url, ['cells'], { cells: 20000 });
      const n = z.cells.shape[0], data = z.cells.data;
      const finger = cells.filter(c => c.region !== 'palm').map(c => c.idx);
      const tot = new Float64Array(n);
      for (let k = 0; k < n; k++) { let s = 0; for (const j of finger) s += data[k * 460 + j]; tot[k] = s; }
      const lim = Float64Array.from(tot).sort()[Math.floor(0.2 * (n - 1))];
      const quiet = []; for (let k = 0; k < n; k++) if (tot[k] <= lim) quiet.push(k);
      const q = new Float32Array(460), col = new Uint8Array(quiet.length);
      for (let j = 0; j < 460; j++) { for (let m = 0; m < quiet.length; m++) col[m] = data[quiet[m] * 460 + j]; const sorted = Uint8Array.from(col).sort(); q[j] = sorted[sorted.length >> 1]; }
      return { q, quiet: quiet.length, rows: n, step: z.cells.step };
    })();
    REST_CACHE.set(url, job);
    try { return await job; } catch (e) { REST_CACHE.delete(url); throw e; }
  }

  async function loadAll(seg, base) {
    const dir = base + encodeURIComponent(seg) + '/';
    const delivery = await getJson(dir + 'manifest-01-delivery.json');
    const ports = delivery.ports || {}, cam = ports.camera, rec = ports.recording, touchPort = ports.touch || {};
    if (!cam || cam.status !== 'ready' || !rec) throw new Error('01 交付没有相机轨迹');
    const recDir = String(rec.path).replace(/\/[^/]*$/, ''), recordingId = delivery.recordingId || recDir.split('/').pop();
    const side = String((ports.handSamples || {}).side || 'left').toLowerCase();
    const frames = (delivery.sampling && delivery.sampling.frames) || [];
    const times = frames.map(f => Number(f.time_s));
    const [world, calib, glove, touchPtr, manoPtr] = await Promise.all([
      getJson(outFile(cam.path)), getJson(outFile(recDir + '/calibration.json')),
      getJson('/api/workflow/glove-map?recording=' + encodeURIComponent(recordingId)),
      getJson(dir + TOUCH_POINTER, true), getJson(dir + MANO_POINTER, true)]);
    // camera pose per grid frame (join on the left device stamp, else the time)
    const byNs = new Map(), byT = new Map();
    for (const f of world.frames || []) { if (!f.cameraFromWorld) continue; if (f.leftDeviceNs != null) byNs.set(nsKey(f.leftDeviceNs), f.cameraFromWorld); byT.set(Number(f.time_s).toFixed(3), f.cameraFromWorld); }
    const camPose = frames.map(f => byNs.get(nsKey(f.left_device_ns ?? f.leftDeviceNs)) || byT.get(Number(f.time_s).toFixed(3)) || null);
    // cam0 lens: the head-stereo calibration 01's delivery declares (headStereoCalibration, contract v1.1): a bound
    // profile -> its cam0 (profile file, sha checked against the delivery); factory / no block -> calibration.json
    let L = calib.reported['/ego/camera/0/intrinsics'], lensSource = '录制 calibration.json（设备值）';
    const hsBlock = delivery.headStereoCalibration;
    if (hsBlock && hsBlock.source === 'bound_profile' && hsBlock.profile) {
      const pr = hsBlock.profile;
      const prof = await getJson('/capture-station/calibration/head-stereo/' + encodeURIComponent(pr.serial) + '/v' + Number(pr.version) + '.json');
      if (prof.sha256 !== pr.sha256) throw new Error('01 交付的双目标定档 sha 与档案文件不一致');
      L = prof.cameras.cam0; lensSource = `双目标定档 ${pr.serial} v${pr.version}（01 交付）`;
    } else if (hsBlock) lensSource = '01 交付：设备出厂值';
    // 01 wrist per grid frame: fusedWrists (columns = axes), else handSamples.wrists worldFromWrist
    const fused = ((delivery.fusedWrists || {})[side] || {}).frames || [];
    const plain = (ports.handSamples || {}).wrists || [];
    const wrist = frames.map((f, i) => {
      const fw = fused[i] && fused[i].wrist;
      if (fw && fw.origin && fw.axes) { const A = fw.axes; return { R: [[A[0][0], A[1][0], A[2][0]], [A[0][1], A[1][1], A[2][1]], [A[0][2], A[1][2], A[2][2]]], t: fw.origin, src: 'fused' }; }
      const w = plain[i] && plain[i].worldFromWrist;
      return w ? { R: w.rotation, t: w.translationM, src: 'handSamples' } : null;
    });
    // map pressure cells (01 glove map): index r*20+c, region, along / across ranges
    const cells = [];
    for (const [rk, rows] of Object.entries(glove.cells || {})) {
      if (!rk.endsWith('/pressure')) continue;
      const region = rk.split('/')[0];
      for (const c of rows) cells.push({ idx: c.r * 20 + c.c, region, along: c.along, across: c.across, faces: c.faces || [], weights: c.weights || [] });
    }
    // cell values per grid frame (Float32Array(460), counts above rest, NaN = no reading)
    // Cell values = 01 raw readings above a rest level taken here from the raw readings themselves: over the whole
    // recording's 01 touch.cells (sampled to ~20k receipts), the quiet receipts are the lowest 20% by the summed finger
    // cells; rest per cell = median of the quiet receipts. Per grid frame: 01 touch.cells30 minus that rest (no filter).
    let values = times.map(() => new Float32Array(460).fill(NaN)), valueSource = '无 01 原始触觉', rest = null;
    // started together: MANO / contact states (right panel, not awaited here) and the recording rest + cells30
    const touchP = touchPtr && touchPtr.arraysUrl ? readNpz(touchPtr.arraysUrl, ['source_times_s', 'site_contact_state', 'site_layout_sha']).catch(() => null) : Promise.resolve(null);
    const manoP = manoPtr && manoPtr.arraysUrl ? readNpz(manoPtr.arraysUrl, ['source_times_s', 'mano_valid', 'mano_vertices_m', 'mano_faces', 'finger_residual_mm', 'site_mano_point_m', 'site_layout_sha']) : Promise.resolve(null);
    if (touchPort.cells30 && touchPort.cells30.path && touchPort.cells && touchPort.cells.path) {
      const [restGot, c30] = await Promise.all([recordingRest(outFile(touchPort.cells.path), cells), readNpz(outFile(touchPort.cells30.path), ['cells30', 'valid30'])]);
      rest = restGot;
      values = times.map((_, i) => {
        const v = new Float32Array(460).fill(NaN);
        if (i >= c30.valid30.shape[0] || !c30.valid30.data[i]) return v;
        for (let j = 0; j < 460; j++) v[j] = c30.cells30.data[i * 460 + j] - rest.q[j];
        return v;
      });
      valueSource = `01 原始读数 − 页面内静息（整条录制最低 20% 时段中位数，${rest.quiet}/${rest.rows} 个采样）`;
    }
    const data = { recordingId, side, times, frames, camPose, D: L.D, lensSource, wrist, cells, values, valueSource, rest, touch: null, mano: null,
      manoAt: null, faceTerms: null, sameSites: false, mapInfo: glove.info || {}, manoJob: manoPtr && manoPtr.jobId, nV: 0, nS: 0,
      manoLoading: Boolean(manoPtr && manoPtr.arraysUrl) };
    // the right panel fills in when the MANO arrays (and the optional 03 contact states) arrive
    data.manoReady = Promise.all([touchP, manoP]).then(([touch, mano]) => {
      if (touch) { const tIdx = new Map(Array.from(touch.source_times_s.data, (t, k) => [t.toFixed(3), k])); touch.atGrid = times.map(t => tIdx.has(t.toFixed(3)) ? tIdx.get(t.toFixed(3)) : -1); }
      data.touch = touch;
      if (mano) {
        const mIdx = new Map(Array.from(mano.source_times_s.data, (t, k) => [t.toFixed(3), k]));
        data.manoAt = times.map(t => mIdx.has(t.toFixed(3)) ? mIdx.get(t.toFixed(3)) : -1);
        const nF = mano.mano_faces.shape[0], faceTerms = Array.from({ length: nF }, () => []);
        for (const c of cells) c.faces.forEach((f, j) => { if (f >= 0 && f < nF) faceTerms[f].push([c.idx, Number(c.weights[j]) || 1]); });
        Object.assign(data, { mano, faceTerms, nV: mano.mano_vertices_m.shape[1], nS: mano.site_mano_point_m.shape[1] });
      }
      data.sameSites = Boolean(data.mano && touch && data.mano.site_layout_sha && touch.site_layout_sha && data.mano.site_layout_sha.data[0] === touch.site_layout_sha.data[0]);
    }).catch(err => { data.manoError = String(err && err.message || err); }).finally(() => { data.manoLoading = false; });
    return data;
  }

  // ------------------------------------------------------------------ view
  const CSS = `
#localHandSection.hand-view-active{display:block!important}
.h03hv{display:grid;gap:8px;color:#dbe7ef;font-size:12px}
.h03hv-head{display:flex;flex-wrap:wrap;align-items:center;gap:6px 14px}
.h03hv-head strong{font-size:14px}
.h03hv-head .h03hv-sub{color:#9fb3c2}
.h03hv-tools{display:flex;flex-wrap:wrap;align-items:center;gap:6px 12px;margin-left:auto}
.h03hv-tools label{display:inline-flex;gap:4px;align-items:center;cursor:pointer}
.h03hv-panels{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
.h03hv-panel{position:relative;border-radius:6px;background:#0d1722;overflow:hidden}
.h03hv-panel canvas{display:block;width:100%;aspect-ratio:16/10;touch-action:none;cursor:grab}
.h03hv-panel canvas:active{cursor:grabbing}
.h03hv-panel .h03hv-cap{position:absolute;left:10px;top:8px;pointer-events:none;display:grid;gap:2px}
.h03hv-panel .h03hv-cap b{font-size:13px;color:#e6f0f6}
.h03hv-panel .h03hv-cap small{color:#93a8b8}
.h03hv-bar[hidden]{display:none}
.h03hv-bar{position:absolute;right:10px;bottom:10px;display:flex;align-items:center;gap:6px;color:#a9bfcd;pointer-events:none}
.h03hv-bar i{display:block;width:120px;height:9px;border-radius:3px}
.h03hv-info{display:flex;flex-wrap:wrap;gap:4px 18px;color:#a9bfcd;line-height:1.5}
.h03hv-info b{color:#dbe7ef;font-weight:600}
.h03hv-note{color:#8ea3b3;margin:0;line-height:1.55}
@media (max-width:720px){.h03hv-panels{grid-template-columns:minmax(0,1fr)}}`;

  function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
  const norm = v => { const n = Math.hypot(...v) || 1; return v.map(x => x / n); };
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const scl = (a, k) => a.map(x => x * k);
  const vec = (arr, o) => [arr[o], arr[o + 1], arr[o + 2]];
  const mid = r => Array.isArray(r) && r.length === 2 ? (Number(r[0]) + Number(r[1])) / 2 : 0.5;

  function mount(container, opts) {
    opts = opts || {};
    if (!document.getElementById('h03hv-style')) { const s = el('style'); s.id = 'h03hv-style'; s.textContent = CSS; document.head.append(s); }
    const st = { data: null, index: 0, yaw: 0, pitch: 0, zoom: 1, drag: null, destroyed: false, time: null, sdk: new Map(), queue: null,
                 centerOffset: [], offsetSeen: new Set() };
    const root = el('div', 'h03hv');
    const head = el('div', 'h03hv-head');
    const title = el('div');
    title.append(el('strong', null, '原始 SDK 手 · 手部建模（MANO + 触觉压力）'), el('span', 'h03hv-sub', ' · 同一相机（cam0）视角'));
    const tools = el('div', 'h03hv-tools');
    const box = (label, on) => { const l = el('label'), c = el('input'); c.type = 'checkbox'; c.checked = on; c.onchange = draw; l.append(c, document.createTextNode(label)); tools.append(l); return c; };
    const cCells = box('触觉格（左）', true);
    const cSite = box('接触块状态', false);
    const flip = el('button', 'small', '翻面（看掌心 / 手背）'); flip.type = 'button';
    flip.onclick = () => { st.yaw += Math.PI; if (st.yaw > Math.PI * 1.5) st.yaw -= Math.PI * 2; draw(); };
    const reset = el('button', 'small', '回到相机视角'); reset.type = 'button';
    reset.onclick = () => { st.yaw = 0; st.pitch = 0; st.zoom = 1; draw(); };
    tools.append(flip, reset);
    head.append(title, tools);
    const panels = el('div', 'h03hv-panels');
    const gradient = 'linear-gradient(90deg,' + RAMP.map(([v, c]) => `rgb(${c.join(',')}) ${v * 100}%`).join(',') + ')';
    const mk = (name, sub) => { const b = el('div', 'h03hv-panel'), c = el('canvas'), cap = el('div', 'h03hv-cap'), s = el('small', null, sub); c.width = 800; c.height = 500;
      cap.append(el('b', null, name), s); const bar = el('div', 'h03hv-bar'), sw = el('i'); sw.style.background = gradient;
      bar.append(el('span', null, '0'), sw, el('span', null, SCALE_MAX + ' counts')); b.append(c, cap, bar); panels.append(b); return { c, sub: s, bar }; };
    const pRaw = mk('原始 SDK', '手套 SDK 骨架（腕局部，原样）按 01 腕位姿放入 · 映射里每个压力格一个小矩形');
    const pMano = mk('手部建模', 'MANO 手（03 human_mano_pose）· 压力按 01 映射与 W 落到手面');
    const info = el('div', 'h03hv-info', '读取中…');
    const note = el('p', 'h03hv-note', '这是 03 节点自带的显示，不依赖任何 03 方法：左侧只用 01 原始数据（手套 SDK 骨架、原始触觉读数、腕位姿、相机）加 01 映射；静息底值在页面内从整条录制的原始读数估计（手指格总和最低 20% 的时段，每格取中位数），格值 = 原始读数 − 静息，不滤波。右侧在本段有 03 human_mano_pose 时用同一格值画 MANO 压力，没有时提示未计算。色标 0–255 counts，所有段相同。');
    root.append(head, panels, info, note);
    container.replaceChildren(root);

    for (const c of [pRaw.c, pMano.c]) {
      c.onpointerdown = e => { st.drag = { x: e.clientX, y: e.clientY }; c.setPointerCapture(e.pointerId); };
      c.onpointermove = e => { if (!st.drag) return; st.yaw += (e.clientX - st.drag.x) * 0.008; st.pitch = Math.max(-1.5, Math.min(1.5, st.pitch - (e.clientY - st.drag.y) * 0.008)); st.drag = { x: e.clientX, y: e.clientY }; draw(); };
      c.onpointerup = c.onpointercancel = () => { st.drag = null; };
      c.addEventListener('wheel', e => { e.preventDefault(); st.zoom = Math.max(0.3, Math.min(5, st.zoom * Math.exp(-e.deltaY * 0.001))); draw(); }, { passive: false });
    }

    function frameAt(t) {
      const T = st.data.times; if (!Number.isFinite(t) || !T.length) return st.index;
      let lo = 0, hi = T.length - 1;
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (T[m] <= t) lo = m; else hi = m; }
      return Math.abs(T[hi] - t) < Math.abs(T[lo] - t) ? hi : lo;
    }

    // ---- 01 glove SDK skeleton per grid frame (fetched lazily, nearest first)
    async function fetchSdk(i) {
      const d = st.data; if (st.sdk.has(i)) return;
      st.sdk.set(i, { loading: true });
      try {
        const r = await fetch('/ego-capture/api/recorded-tactile?' + new URLSearchParams({ id: d.recordingId, time: String(d.times[i]) }), { cache: 'force-cache' });
        const j = r.ok ? await r.json() : null, pose = j && j.sample && j.sample.skeleton_pose;
        const ok = pose && Array.isArray(pose.positions_local) && pose.positions_local.length === 25 && Math.abs(Number(pose.deltaMs) || 0) <= 100
          && (!pose.hand_side || pose.hand_side === d.side);
        st.sdk.set(i, ok ? { pts: pose.positions_local.map(p => p.map(Number)), t: pose.timeS } : { none: true });
      } catch { st.sdk.set(i, { none: true }); }
      if (!st.destroyed && i === st.index) draw();
    }
    const PREFETCH = 15;    // SDK skeleton frames fetched around the current one (each is one 01 request)
    function prefetch() {
      if (st.queue || !st.data) return;
      st.queue = true;
      let running = 4;
      const run = async () => {
        while (!st.destroyed) {
          const n = st.data.times.length; let next = -1;
          for (let k = 0; k <= PREFETCH && next < 0; k++) for (const i of [st.index + k, st.index - k]) if (i >= 0 && i < n && !st.sdk.has(i)) { next = i; break; }
          if (next < 0) break;
          await fetchSdk(next);
        }
        if (--running === 0) st.queue = false;
      };
      for (let w = 0; w < 4; w++) run();
    }

    // world joints of the raw SDK hand at grid frame i (null when the skeleton or the 01 wrist is missing)
    function rawJoints(i) {
      const s = st.sdk.get(i), w = st.data.wrist[i];
      if (!s || !s.pts || !w) return null;
      return s.pts.map(p => add(mv(w.R, p), w.t));
    }

    // 01 wrist of each grid frame in cam0, averaged over +-0.5 s (15 frames each side at 30 Hz); null when none
    function steadyCenter(i) {
      const d = st.data;
      if (!d.steady) {
        const camW = d.wrist.map((w, k) => { const p = d.camPose[k]; return w && p ? add(mv(p.rotation, w.t), p.translationM) : null; });
        d.steady = camW.map((_, k) => {
          let s = [0, 0, 0], n = 0;
          for (let j = Math.max(0, k - 15); j <= Math.min(camW.length - 1, k + 15); j++) if (camW[j]) { s = add(s, camW[j]); n++; }
          return n ? s.map(v => v / n) : null;
        });
      }
      return d.steady[i];
    }
    function camera(i, W, H, raw) {
      const d = st.data, pose = d.camPose[i];
      if (!pose) return { error: '此帧无相机位姿' };
      const toCam = p => add(mv(pose.rotation, p), pose.translationM);
      const mi = d.mano ? d.manoAt[i] : -1, manoOk = mi >= 0 && Boolean(d.mano.mano_valid.data[mi]);
      const ref = raw || (manoOk ? Array.from({ length: 21 }, (_, k) => vec(d.mano.mano_vertices_m.data, (mi * d.nV + k * 37) * 3)) : null);
      if (!ref) return { error: st.sdk.get(i) && st.sdk.get(i).loading ? '正在读取手套骨架…' : (d.wrist[i] ? '此帧无手套骨架' : '此帧无 01 腕位姿') };
      const refC = ref.map(toCam).filter(p => p.every(Number.isFinite));
      if (!refC.length) return { error: '此帧无手' };
      const c0 = refC.reduce((a, p) => add(a, p), [0, 0, 0]).map(v => v / refC.length);
      // 2026-12-01 (owner: the view shook): frame on a steady point instead of re-centring on this frame's hand.
      // The 01 wrist in cam0, averaged over +-0.5 s, plus the median hand-centroid offset seen so far; the hand
      // then moves inside the view as it really does, and per-frame centring / zoom jumps are gone.
      const sc = steadyCenter(i), off = st.centerOffset;
      if (sc && !st.offsetSeen.has(i)) { st.offsetSeen.add(i); off.push(sub(c0, sc)); }
      const medOff = off.length ? [0, 1, 2].map(k => { const v = off.map(o => o[k]).sort((a, b) => a - b); return v[v.length >> 1]; }) : [0, 0, 0];
      const c = sc ? add(sc, medOff) : c0;
      if (!(c[2] > 0.05)) return { error: '手在相机后方' };
      const O = orbit(st.yaw, st.pitch), n0 = kbNormalized(c, d.D);
      const scale = st.zoom * 0.62 * H / (0.2 / c[2]);
      const view = p => add(mv(O, sub(toCam(p), c)), c);
      const project = pc => { const n = kbNormalized(pc, d.D); return n ? [W / 2 + (n[0] - n0[0]) * scale, H / 2 + (n[1] - n0[1]) * scale, pc[2]] : null; };
      return { view, project, proj: p => project(view(p)), manoOk, mi };
    }
    function badge(ctx) {
      ctx.fillStyle = '#8ea3b3'; ctx.font = '12px system-ui'; ctx.textAlign = 'right';
      ctx.fillText(st.yaw || st.pitch ? `旋转 ${Math.round(st.yaw * 57.3)}° / ${Math.round(st.pitch * 57.3)}°` : 'cam0 相机视角', ctx.canvas.width - 10, 18);
      ctx.textAlign = 'start';
    }
    function msg(ctx, text) { ctx.fillStyle = '#a9bfcd'; ctx.font = '15px system-ui'; ctx.textAlign = 'center'; ctx.fillText(text, ctx.canvas.width / 2, ctx.canvas.height / 2); ctx.textAlign = 'start'; }

    // mini rects of the map cells on the raw skeleton J (world)
    function cellQuads(J) {
      const d = st.data;
      const palm = norm(scl(cross(sub(J[6], J[0]), sub(J[21], J[0])), d.side === 'right' ? 1 : -1));   // palmar side
      const toLittle = sub(J[21], J[6]);
      const PQ = (u, v) => add(add(scl(add(scl(J[5], 1 - u), scl(J[20], u)), 1 - v), scl(add(scl(J[6], 1 - u), scl(J[21], u)), v)), scl(palm, 0.012));
      const chains = {};
      for (const [f, ch] of Object.entries(FINGER_CHAIN)) {
        const seg = []; let total = 0;
        for (let k = 1; k < ch.length; k++) { const len = Math.hypot(...sub(J[ch[k]], J[ch[k - 1]])); seg.push([J[ch[k - 1]], J[ch[k]], total, len]); total += len; }
        chains[f] = { seg, total };
      }
      const at = (f, v) => {   // point and bone axis at fraction v (0 MCP .. 1 tip)
        const c = chains[f], s = Math.max(0, Math.min(1, v)) * c.total;
        for (const [a, b, s0, len] of c.seg) if (s <= s0 + len + 1e-9) { const k = len > 0 ? (s - s0) / len : 0; return [add(a, scl(sub(b, a), k)), norm(sub(b, a))]; }
        const last = c.seg[c.seg.length - 1]; return [last[1], norm(sub(last[1], last[0]))];
      };
      const out = [];
      for (const c of d.cells) {
        const [v0, v1] = (c.along || [0, 1]).map(Number), [u0, u1] = (c.across || [0, 1]).map(Number);
        if (c.region === 'palm') {
          const sv = (v1 - v0) * 0.08, su = (u1 - u0) * 0.08;
          out.push({ idx: c.idx, q: [PQ(u0 + su, v0 + sv), PQ(u1 - su, v0 + sv), PQ(u1 - su, v1 - sv), PQ(u0 + su, v1 - sv)] });
          continue;
        }
        if (!chains[c.region]) continue;
        const pad = (v1 - v0) * 0.12, ang = (mid(c.across) - 0.5) * Math.PI, r = 0.009;
        const ring = (v) => {
          const [p, axis] = at(c.region, v);
          const pn = norm(sub(palm, scl(axis, dot(palm, axis))));
          let lat = sub(toLittle, add(scl(axis, dot(toLittle, axis)), scl(pn, dot(toLittle, pn))));
          lat = Math.hypot(...lat) > 1e-9 ? norm(lat) : norm(cross(axis, pn));
          const off = add(scl(pn, Math.cos(ang)), scl(lat, Math.sin(ang))), tan = add(scl(pn, -Math.sin(ang)), scl(lat, Math.cos(ang)));
          return [add(p, scl(off, r)), scl(tan, Math.max(0.0012, (u1 - u0) * Math.PI * r * 0.4))];
        };
        const [a, sa] = ring(v0 + pad), [b, sb] = ring(v1 - pad);
        out.push({ idx: c.idx, q: [add(a, sa), add(b, sb), sub(b, sb), sub(a, sa)] });
      }
      return out;
    }

    function drawRaw(i) {
      const ctx = pRaw.c.getContext('2d'), W = pRaw.c.width, H = pRaw.c.height;
      ctx.fillStyle = '#0d1722'; ctx.fillRect(0, 0, W, H);
      const J = rawJoints(i), cam = camera(i, W, H, J);
      if (cam.error || !J) { msg(ctx, cam.error || (st.sdk.get(i) && st.sdk.get(i).loading ? '正在读取手套骨架…' : (st.data.wrist[i] ? '此帧无手套骨架' : '此帧无 01 腕位姿'))); return null; }
      const d = st.data, q = J.map(cam.proj), vals = d.values[i];
      const items = [];
      const fingerColor = ['#ff9f6e', '#6fb8ff', '#7fe0b0', '#c99bff', '#ffd36e'];
      CHAINS.forEach((ch, f) => { for (let k = 1; k < ch.length; k++) { const a = q[ch[k - 1]], b = q[ch[k]]; if (a && b) items.push([(a[2] + b[2]) / 2, 'bone', a, b, fingerColor[f]]); } });
      let peak = 0, lit = 0;
      if (cCells.checked) for (const r of cellQuads(J)) {
        const P = r.q.map(cam.proj); if (P.some(p => !p)) continue;
        const v = vals[r.idx]; const val = Number.isFinite(v) ? Math.max(0, v) : NaN;
        if (val > peak) peak = val; if (val > 0) lit++;
        items.push([(P[0][2] + P[1][2] + P[2][2] + P[3][2]) / 4, 'cell', P, val]);
      }
      items.sort((x, y) => y[0] - x[0]);
      ctx.lineCap = 'round';
      for (const it of items) {
        if (it[1] === 'bone') { ctx.strokeStyle = it[4]; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(it[2][0], it[2][1]); ctx.lineTo(it[3][0], it[3][1]); ctx.stroke(); continue; }
        const [, , P, v] = it, rgb = Number.isFinite(v) ? ramp(v / SCALE_MAX) : [90, 100, 112];
        ctx.beginPath(); ctx.moveTo(P[0][0], P[0][1]); for (let k = 1; k < 4; k++) ctx.lineTo(P[k][0], P[k][1]); ctx.closePath();
        ctx.fillStyle = `rgba(${rgb[0] | 0},${rgb[1] | 0},${rgb[2] | 0},${v > 0 ? 0.95 : 0.5})`; ctx.fill();
        ctx.strokeStyle = 'rgba(13,23,34,.85)'; ctx.lineWidth = 0.8; ctx.stroke();
      }
      ctx.fillStyle = '#e6f0f6';
      for (const j of [0, 1, 5, 10, 15, 20]) if (q[j]) { ctx.beginPath(); ctx.arc(q[j][0], q[j][1], j ? 2.5 : 5, 0, Math.PI * 2); ctx.fill(); }
      badge(ctx);
      return { peak, lit };
    }

    function drawMano(i) {
      const d = st.data, ctx = pMano.c.getContext('2d'), W = pMano.c.width, H = pMano.c.height;
      ctx.fillStyle = '#0d1722'; ctx.fillRect(0, 0, W, H);
      pMano.bar.hidden = !d.mano;
      if (!d.mano) { msg(ctx, d.manoLoading ? '正在读取 MANO 手…' : d.manoError ? 'MANO 读取失败：' + d.manoError : '本段还没有 03 human_mano_pose（手部建模）结果'); return null; }
      const cam = camera(i, W, H, rawJoints(i));
      if (cam.error) { msg(ctx, cam.error); return null; }
      if (!cam.manoOk) { msg(ctx, '此帧无 MANO 手'); return null; }
      const mi = cam.mi, nV = d.nV, V = d.mano.mano_vertices_m.data, F = d.mano.mano_faces.data, nF = d.mano.mano_faces.shape[0], vals = d.values[i];
      const Pc = new Array(nV), P = new Array(nV);
      for (let v = 0; v < nV; v++) { Pc[v] = cam.view(vec(V, (mi * nV + v) * 3)); P[v] = cam.project(Pc[v]); }
      const tris = [];
      for (let f = 0; f < nF; f++) {
        const a = F[f * 3], b = F[f * 3 + 1], e = F[f * 3 + 2];
        if (!P[a] || !P[b] || !P[e]) continue;
        const u = sub(Pc[b], Pc[a]), w = sub(Pc[e], Pc[a]), nrm = cross(u, w), len = Math.hypot(...nrm) || 1;
        const m = [(Pc[a][0] + Pc[b][0] + Pc[e][0]) / 3, (Pc[a][1] + Pc[b][1] + Pc[e][1]) / 3, (Pc[a][2] + Pc[b][2] + Pc[e][2]) / 3], ml = Math.hypot(...m) || 1;
        const lit = Math.abs(dot(nrm, m) / len / ml);
        let p = -1;
        const terms = d.faceTerms[f];
        if (terms.length) { let s = 0, ws = 0; for (const [k, wt] of terms) { const x = vals[k]; if (Number.isFinite(x)) { s += wt * Math.max(0, x); ws += wt; } } if (ws > 0) p = s / ws; }
        tris.push([m[2], a, b, e, lit, p]);
      }
      tris.sort((x, y) => y[0] - x[0]);
      for (const [, a, b, e, lit, p] of tris) {
        const k = 0.45 + 0.55 * lit, rgb = p > 0 ? ramp(p / SCALE_MAX) : SKIN;
        ctx.fillStyle = `rgb(${rgb[0] * k | 0},${rgb[1] * k | 0},${rgb[2] * k | 0})`;
        ctx.beginPath(); ctx.moveTo(P[a][0], P[a][1]); ctx.lineTo(P[b][0], P[b][1]); ctx.lineTo(P[e][0], P[e][1]); ctx.closePath(); ctx.fill();
        ctx.strokeStyle = ctx.fillStyle; ctx.lineWidth = 0.6; ctx.stroke();
      }
      let contacts = 0, unsure = 0;
      const ti = d.touch ? d.touch.atGrid[i] : -1;
      if (d.sameSites && ti >= 0) {
        const S = d.mano.site_mano_point_m.data, state = d.touch.site_contact_state.data;
        for (let s = 0; s < d.nS; s++) { const v = state[ti * d.nS + s]; if (v === 1) contacts++; else if (v === -1) unsure++; }
        if (cSite.checked) for (let s = 0; s < d.nS; s++) {
          const v = state[ti * d.nS + s]; if (v === 0) continue;
          const q = cam.proj(vec(S, (mi * d.nS + s) * 3)); if (!q) continue;
          ctx.beginPath(); ctx.arc(q[0], q[1], 6, 0, Math.PI * 2);
          ctx.strokeStyle = v === 1 ? '#ffffff' : '#ffd166'; ctx.lineWidth = 2; ctx.setLineDash(v === 1 ? [] : [3, 2]); ctx.stroke(); ctx.setLineDash([]);
        }
      }
      badge(ctx);
      return { contacts, unsure, mi };
    }

    function draw() {
      if (st.destroyed || !st.data) return;
      const i = st.index, d = st.data;
      const r = drawRaw(i), m = drawMano(i);
      const parts = [`<span>帧 <b>${i + 1}</b>/${d.times.length} · ${d.times[i].toFixed(3)} s</span>`];
      const vals = d.values[i]; let peak = 0, any = false;
      for (const c of d.cells) { const v = vals[c.idx]; if (Number.isFinite(v)) { any = true; if (v > peak) peak = v; } }
      parts.push(any ? `<span>触觉 最高 <b>${peak.toFixed(0)}</b> counts（${d.valueSource}）</span>` : `<span>此帧无触觉（${d.valueSource}）</span>`);
      if (m && d.sameSites) parts.push(`<span>接触块 接触 <b>${m.contacts}</b> · 不确定 <b>${m.unsure}</b> / ${d.nS}</span>`);
      if (m) { const res = d.mano.finger_residual_mm.data; parts.push(`<span>MANO 拟合残差 ${FINGERS.map((f, k) => `${f} <b>${res[m.mi * 5 + k].toFixed(1)}</b>`).join(' ')} mm</span>`); }
      const w = d.wrist[i];
      parts.push(`<span>腕：${w ? (w.src === 'fused' ? '01 融合腕位' : '01 手样本腕位') : '无'} · 相机：${d.lensSource}</span>`);
      const mi = d.mapInfo;
      parts.push(`<span>${d.side === 'right' ? '右手' : '左手'} · 映射 ${mi.name || mi.id || '—'} v${mi.version ?? '—'}（${String(mi.sha256 || '').slice(0, 8)}）· ${d.cells.length} 格</span>`);
      info.innerHTML = parts.join('');
    }

    // Load only once the view is actually visible (its folded part opened): the whole recording's raw glove cells
    // (tens of MB for long recordings) and the MANO arrays must not slow down every 03 page load.
    let started = false;
    const start = () => {
      if (started || st.destroyed) return; started = true;
      loadAll(opts.seg, opts.computedBase || 'viewer/computed/').then(data => {
        if (st.destroyed) return;
        st.data = data; st.centerOffset = []; st.offsetSeen = new Set(); st.index = frameAt(st.time); draw(); prefetch();
        data.manoReady.then(() => { if (!st.destroyed) draw(); });
      }).catch(err => { if (!st.destroyed) info.textContent = '未能读取：' + (err && err.message || err); });
    };
    info.textContent = '展开后读取…';
    const io = typeof IntersectionObserver === 'function'
      ? new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); start(); } }) : null;
    if (io) io.observe(root); else start();
    const prevDestroy = () => { if (io) io.disconnect(); };

    return {
      setTime(t) { st.time = t; if (!st.data) return; const i = frameAt(t); if (i !== st.index) { st.index = i; if (!st.sdk.has(i)) fetchSdk(i); prefetch(); draw(); } },
      redraw: draw,
      destroy() { st.destroyed = true; prevDestroy(); container.replaceChildren(); },
    };
  }

  window.EgoHand03HandView = { mount, _readNpz: readNpz };
})();
