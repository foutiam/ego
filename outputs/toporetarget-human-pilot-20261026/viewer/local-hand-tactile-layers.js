window.LocalTactileLayers=(()=>{let state={};const clamp01=v=>Math.max(0,Math.min(1,v));
const HAND_CHAINS = [
  ['thumb', ['thumb_metacarpal', 'thumb_proximal', 'thumb_distal', 'thumb_tip']],
  ['index', ['index_metacarpal', 'index_proximal', 'index_intermediate', 'index_distal', 'index_tip']],
  ['middle', ['middle_metacarpal', 'middle_proximal', 'middle_intermediate', 'middle_distal', 'middle_tip']],
  ['ring', ['ring_metacarpal', 'ring_proximal', 'ring_intermediate', 'ring_distal', 'ring_tip']],
  ['little', ['little_metacarpal', 'little_proximal', 'little_intermediate', 'little_distal', 'little_tip']],
];

const HAND_TACTILE_SITE = { thumb: 'thumb', index: 'index', middle: 'middle', ring: 'ring', little: 'pinky' };
/* ---- pressure layer: one pad per taxel, placed on the pose (2026-09-23) ----
   The glove reports one 23x20 uint8 pressure grid per frame. Its region partition is
   vendor-documented (docs/transparent-depth/EMF_PROTOCOL_FACTS.md, evidence class A): rows 0-16
   are the palm at full width, rows 17-22 are the finger strip, the strip's columns are partitioned
   four per finger, and the two hands mirror each other (right-hand column c is left-hand column
   19 - c). Nothing here is inferred from correlation.

   What the vendor does NOT document: per-taxel metric coordinates, taxel pitch, and which end of
   the strip is the fingertip. The load is therefore drawn at taxel resolution but every position
   is derived from the pose's own measured geometry, and the two display conventions are printed on
   the canvas instead of being assumed away:

   1. finger strip. Taxel (row r, column c) becomes one pad on that finger's own knuckle-to-tip
      path, at u = (r - 17 + 0.5) / 6 of the path length (the six documented rows tile the finger
      uniformly, row 17 at the knuckle), offset across the finger by (c - (c0 + 1.5)) x column
      pitch. That pitch is measured, not assumed: the strip's 20 columns span the hand at the
      knuckle line in the documented little->thumb order, so pitch = |little knuckle - thumb
      knuckle| / 19, and the across-finger direction is that same measured axis made perpendicular
      to the bone. Several taxels of one row are therefore several pads across the finger, and the
      six rows are six pads along it: an entire finger is never merged into one cylinder.
   2. palm. The vendor documents rows 0-16 as ONE block with no internal partition, so the lattice
      below is a display lattice, not a documented one: 4 row bands x 5 column bands, each pad
      placed in the measured palm plane (wrist -> middle knuckle for rows, little -> thumb knuckle
      for columns) at its band centre and carrying its band's maximum.

   Only taxels at or above a threshold are drawn, and the threshold is applied to the *residual*:
   raw count minus the resting baseline the operator saved with 「采集静置基线 · 3 秒」, clamped at
   zero. A worn glove that touches nothing is not a clean zero: measured on the recorded 2026-09-19
   rest capture its raw grid reached 59 with 35 cells at or above 5, and on the rest_pose trial six
   seconds later the residual still reached 4 on single cells (while a hard thumb press reaches 20+
   and a fist 200+). So the floor is 5 residual counts and never below 15% of the residual's own
   maximum, and the residual, the threshold and the number of cells they dropped are all printed:
   the layer never hides what it did not draw. Units stay raw counts: the vendor documents no unit,
   no calibration curve and no zero definition, so this is never labelled a force. */
const HAND_PRESSURE_GRID = [23, 20];
const HAND_PRESSURE_PALM_ROWS = [0, 14];
const HAND_PRESSURE_PALM_COLS = 16;
const HAND_PRESSURE_STRIP_ROWS = [17, 22];
const HAND_PRESSURE_COLS = { thumb: [16, 19], index: [12, 15], middle: [8, 11], ring: [4, 7], little: [0, 3] };
/* The palm block has no documented internal partition, so this lattice is ours and is named as
   such on the canvas. 20 columns / 5 bands = 4 documented columns per band. */
const HAND_PRESSURE_PALM_BANDS = { rows: 4, cols: 5 };
/* The residual floor. Not 2: a worn glove's own drift above its saved baseline reaches 4 counts on
   single cells (2026-09-19 rest_pose trial, 793 frames, versus a baseline captured 6 s earlier), and
   a floor of 2 drew ~8 pads on that resting hand. 5 clears the measured drift (0 cells at or above
   5 in all 793 resting frames) while every real contact stays well above it (hard thumb press:
   residual 20+, 11 pads; palm press: 33 pads; fist: 200+). */
const HAND_PRESSURE_RESIDUAL_MIN_COUNT = 5;
const HAND_PRESSURE_PAD_MIN_FRACTION = 0.15;
/* A frame can have every cell above the threshold; the cap keeps the drawing readable and the
   number of pads it suppressed is printed. */
const HAND_PRESSURE_PAD_MAX = 160;
/* Numbers are printed on the strongest pads only: a taxel map can carry dozens of pads and a label
   on each one covers the pose. The colour scale and the read-out carry the rest. */
const HAND_PRESSURE_LABEL_MAX = 12;
/* Metric radius bounds, scaled by the raw count and capped at half the local taxel pitch, so two
   neighbouring taxels stay two pads instead of merging into one blob. */
const HAND_PRESSURE_PAD_RADIUS_M = { finger: [0.0018, 0.0030], palm: [0.0025, 0.0075] };
const HAND_PRESSURE_PAD_PITCH_FRACTION = 0.5;
/* The cells the 2026-09-17 channel-localisation probe found responding, transcribed from
   station_config.json contact_sites (pressure index = frame byte - 6, row = index // 20, col =
   index % 20) and kept in the raw frame the probe measured (a left-hand glove). role=bend is the
   index bend sensor, not contact, and is never cited as contact evidence. The coverage is what the
   probe pressed, not the whole strip: ring only columns 14-15, pinky_3 only column 16. Rows 0-18
   have no site at all, so a palm pad carries no probe evidence either way. */
const HAND_PRESSURE_SITES = [
  { id: 'index_1', finger: 'index', row: 21, cols: [4, 7], role: 'touch' },
  { id: 'index_2', finger: 'index', row: 22, cols: [4, 7], role: 'touch' },
  { id: 'index_3', finger: 'index', row: 20, cols: [4, 7], role: 'touch' },
  { id: 'index_bend', finger: 'index', row: 19, cols: [4, 7], role: 'bend' },
  { id: 'middle_1', finger: 'middle', row: 22, cols: [8, 11], role: 'touch' },
  { id: 'middle_2', finger: 'middle', row: 21, cols: [8, 11], role: 'touch' },
  { id: 'middle_3', finger: 'middle', row: 20, cols: [8, 11], role: 'touch' },
  { id: 'ring_1', finger: 'ring', row: 22, cols: [14, 15], role: 'touch' },
  { id: 'ring_2', finger: 'ring', row: 21, cols: [14, 15], role: 'touch' },
  { id: 'ring_3', finger: 'ring', row: 20, cols: [14, 15], role: 'touch' },
  { id: 'pinky_1', finger: 'pinky', row: 22, cols: [16, 19], role: 'touch' },
  { id: 'pinky_2', finger: 'pinky', row: 21, cols: [16, 18], role: 'touch' },
  { id: 'pinky_3', finger: 'pinky', row: 20, cols: [16, 16], role: 'touch' },
  { id: 'thumb_1', finger: 'thumb', row: 20, cols: [0, 3], role: 'touch' },
  { id: 'thumb_2', finger: 'thumb', row: 21, cols: [0, 3], role: 'touch' },
  { id: 'thumb_3', finger: 'thumb', row: 22, cols: [0, 3], role: 'touch' },
];

/* Small vector helpers for the pad geometry. A point is [x, y, z] in metres in the model frame.
   They are module-level because both the placement (handPressurePadGeometry) and the pad builder
   (handPressurePads) need them, and a second private copy is how two mappings drift apart. */
const padSub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const padAdd = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const padScale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const padDot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const padNorm = (a) => Math.hypot(a[0], a[1], a[2]);
const padUnit = (a) => {
  const length = padNorm(a);
  return length > 1e-9 ? padScale(a, 1 / length) : null;
};
const padLerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t];
/* The part of b perpendicular to the unit vector a: the only direction a column offset may use,
   because it is the measured hand-width axis read in the bone's own frame. */
const padPerp = (b, a) => padUnit(padSub(b, padScale(a, padDot(b, a))));

/* Even split of a documented index range into display bands: 17 palm rows into 4, 20 columns into
   5. Kept as index ranges so a band's value is a max over the documented cells it covers. */
function handPressureBands(total, count) {
  const bands = [];
  for (let i = 0; i < count; i++) {
    const start = Math.floor(i * total / count);
    const end = Math.floor((i + 1) * total / count) - 1;
    if (end >= start) bands.push([start, end]);
  }
  return bands;
}

/* Where a taxel's pad sits on the pose, in metres in the model frame. Everything here is measured
   from the same node positions the wireframe uses; the only conventions are the ones the canvas
   prints (uniform tiling of the six documented rows, row 17 at the knuckle, and the palm's own
   display lattice). A finger or the palm whose nodes are missing gets no geometry and no pad. */
function handPressurePadGeometry(names, positions) {
  const index = new Map(names.map((name, i) => [name, i]));
  const at3 = (name) => {
    const i = index.get(name);
    if (i == null) return null;
    const row = positions[i];
    if (!Array.isArray(row) || row.length < 3) return null;
    const point = [Number(row[0]), Number(row[1]), Number(row[2])];
    return point.every((value) => isFinite(value)) ? point : null;
  };
  const sub = padSub, plus = padAdd, times = padScale, norm = padNorm, unit = padUnit;
  const lerp3 = padLerp, perpendicular = padPerp;

  /* The strip's column axis: the measured knuckle-to-knuckle span of the whole hand, which is what
     the documented 20 columns are ordered across (little -> thumb in the right-hand frame). */
  const littleKnuckle = at3('little_proximal'), thumbKnuckle = at3('thumb_proximal');
  const stripSpanM = littleKnuckle && thumbKnuckle ? norm(sub(thumbKnuckle, littleKnuckle)) : null;
  const stripAxis = littleKnuckle && thumbKnuckle ? unit(sub(thumbKnuckle, littleKnuckle)) : null;
  const columnPitchM = stripSpanM ? stripSpanM / (HAND_PRESSURE_GRID[1] - 1) : null;

  /* One path per finger, from its knuckle node to its tip. The metacarpal node sits at the wrist in
     this model (measured: wrist -> middle metacarpal 17.9 mm, middle metacarpal -> middle proximal
     73.8 mm), so the strip's rows belong on the phalanges and not on the palm bone. */
  const fingers = {};
  for (const [finger, chain] of HAND_CHAINS) {
    const path = chain.slice(1).map(at3);
    if (path.some((point) => !point)) { fingers[finger] = null; continue; }
    const segments = [];
    let lengthM = 0;
    for (let i = 0; i + 1 < path.length; i++) {
      const length = norm(sub(path[i + 1], path[i]));
      segments.push({ from: path[i], to: path[i + 1], length, start: lengthM });
      lengthM += length;
    }
    const bone = unit(sub(path[path.length - 1], path[0]));
    fingers[finger] = lengthM > 0 ? {
      lengthM, path,
      rowPitchM: lengthM / (HAND_PRESSURE_STRIP_ROWS[1] - HAND_PRESSURE_STRIP_ROWS[0] + 1),
      columnPitchM,
      lateral: stripAxis && bone ? perpendicular(stripAxis, bone) : null,
      pointAt(u) {
        const target = Math.min(1, Math.max(0, u)) * lengthM;
        let segment = segments[segments.length - 1];
        for (const candidate of segments) {
          if (target <= candidate.start + candidate.length) { segment = candidate; break; }
        }
        const t = segment.length > 0
          ? Math.min(1, Math.max(0, (target - segment.start) / segment.length)) : 0;
        return { point: lerp3(segment.from, segment.to, t), tangent: unit(sub(segment.to, segment.from)) };
      },
    } : null;
  }

  /* The palm plane: rows from the wrist to the middle knuckle (the palm bone measured on this
     pose), columns from the little to the thumb knuckle made perpendicular to the row axis. */
  const wrist = at3('wrist'), middleKnuckle = at3('middle_proximal');
  const palm = (() => {
    if (!wrist || !middleKnuckle || !stripAxis || !columnPitchM) return null;
    const rowVector = sub(middleKnuckle, wrist);
    const rowAxis = unit(rowVector);
    const colAxis = rowAxis ? perpendicular(stripAxis, rowAxis) : null;
    if (!rowAxis || !colAxis) return null;
    const lengthM = norm(rowVector);
    return {
      lengthM, rowAxis, columnPitchM, origin: wrist,
      rowBandPitchM: lengthM / HAND_PRESSURE_PALM_BANDS.rows,
      colBandPitchM: columnPitchM * (HAND_PRESSURE_GRID[1] / HAND_PRESSURE_PALM_BANDS.cols),
      /* uRow: cell row as a fraction of the block, row 0 at the wrist and row 16 at the knuckles.
         vCol: cell column in the documented little -> thumb order, 0 at the strip's own centre. */
      pointAt(uRow, vCol) {
        return plus(plus(wrist, times(rowAxis, lengthM * uRow)),
          times(colAxis, (vCol - (HAND_PRESSURE_GRID[1] - 1) / 2) * columnPitchM));
      },
    };
  })();
  return { fingers, palm, columnPitchM, stripSpanM, available: !!(columnPitchM && palm) };
}
/* Every taxel at or above the threshold as one pad. Returns null only when the grid itself is
   absent; a frame with nothing above the threshold returns an empty pad list plus the numbers the
   read-out needs to say so, so an empty layer is never silently empty. */
function handPressurePads(names, positions, side, {rawCounts=false} = {}) {
  const plus = padAdd, times = padScale, sub = padSub;
  const rawGrid = handPressureGrid();
  if (!rawGrid) return null;
  const baseline = handPressureBaseline();
  const geometry = handPressurePadGeometry(names, positions);
  const left = side === 'left';
  const rawColumn = (c) => (left ? HAND_PRESSURE_GRID[1] - 1 - c : c);
  const cells = 15 * HAND_PRESSURE_PALM_COLS + 6 * HAND_PRESSURE_GRID[1];
  const rawMax = handPressureGridMax(rawGrid);
  /* No saved rest baseline means this grid has no zero reference at all, so nothing may be called
     contact: the raw counts are still reported in words (the layer never hides load it can see), but
     no pad is drawn. A worn glove by itself reaches counts that a raw threshold reads as contact --
     measured on the 2026-09-19 rest capture, that was 21 taxels at threshold 9 with nothing touched. */
  if (!baseline && !rawCounts) {
    return { pads: [], available: false, baseline_ready: false, cells, raw_max: rawMax,
             baseline_max: null, max: 0, threshold: null, side: side || null, above: 0, drawn: 0,
             suppressed: 0, unplaceable: 0, palmMax: 0, palmBandsAbove: 0, palmPads: 0,
             fingerCounts: {}, top: null, labelled: 0 };
  }
  const residual = rawCounts ? rawGrid : handPressureResidualGrid();
  const cell = (row, c) => {
    const value = Number(residual[row][rawColumn(c)]);
    return isFinite(value) ? value : 0;
  };
  const palmMaxMapped = residual.slice(0, 15).reduce((max, row) =>
    Math.max(max, ...row.slice(left ? 4 : 0, left ? 20 : 16)), 0);
  const max = Math.max(palmMaxMapped, handPressureGridMax(residual.slice(17)));
  const threshold = rawCounts ? 1 : Math.max(HAND_PRESSURE_RESIDUAL_MIN_COUNT,
    Math.ceil(max * HAND_PRESSURE_PAD_MIN_FRACTION));
  const siteOf = (row, rawCol) => HAND_PRESSURE_SITES.find(
    (site) => site.row === row && rawCol >= site.cols[0] && rawCol <= site.cols[1]) || null;
  /* Metric radius scaled by the raw count, capped by the local taxel pitch so two neighbouring
     taxels stay two pads. */
  const radiusOf = (region, value, pitchM) => {
    const bounds = HAND_PRESSURE_PAD_RADIUS_M[region];
    const level = max > 0 ? Math.min(1, Math.max(0, value / max)) : 0;
    const cap = pitchM ? pitchM * HAND_PRESSURE_PAD_PITCH_FRACTION : bounds[1];
    return Math.min(bounds[0] + (bounds[1] - bounds[0]) * level, cap);
  };
  const mid = (bounds) => bounds[0] + (bounds[1] - bounds[0]) / 2;
  const candidates = [];
  let above = 0, unplaceable = 0;
  const stripRows = HAND_PRESSURE_STRIP_ROWS[1] - HAND_PRESSURE_STRIP_ROWS[0] + 1;
  for (const [finger, columns] of Object.entries(HAND_PRESSURE_COLS)) {
    const fingerGeometry = geometry.fingers[finger];
    for (let row = HAND_PRESSURE_STRIP_ROWS[0]; row <= HAND_PRESSURE_STRIP_ROWS[1]; row++) {
      for (let c = columns[0]; c <= columns[1]; c++) {
        const value = cell(row, c);
        if (value < threshold) continue;
        above += 1;
        if (!fingerGeometry) { unplaceable += 1; continue; }
        const at = fingerGeometry.pointAt((row - HAND_PRESSURE_STRIP_ROWS[0] + 0.5) / stripRows);
        const centre = fingerGeometry.lateral
          ? plus(at.point, times(fingerGeometry.lateral,
              (c - mid(columns)) * fingerGeometry.columnPitchM))
          : at.point;
        const half = fingerGeometry.rowPitchM * 0.45;
        candidates.push({
          region: 'finger', finger, row, column: c, rawColumn: rawColumn(c), value,
          site: siteOf(row, rawColumn(c)), centre,
          axis: [sub(centre, times(at.tangent, half)), plus(centre, times(at.tangent, half))],
          radiusM: radiusOf('finger', value,
            Math.min(fingerGeometry.columnPitchM || Infinity, fingerGeometry.rowPitchM)),
        });
      }
    }
  }
  /* The palm's own display lattice: one pad per band, carrying that band's maximum. */
  const rowBands = handPressureBands(HAND_PRESSURE_PALM_ROWS[1] - HAND_PRESSURE_PALM_ROWS[0] + 1,
    HAND_PRESSURE_PALM_BANDS.rows);
  const colBands = handPressureBands(HAND_PRESSURE_PALM_COLS, HAND_PRESSURE_PALM_BANDS.cols);
  const palmRowCount = HAND_PRESSURE_PALM_ROWS[1] - HAND_PRESSURE_PALM_ROWS[0] + 1;
  let palmMax = 0, palmBandsAbove = 0;
  for (const [r0, r1] of rowBands) {
    for (const [c0, c1] of colBands) {
      let value = 0;
      for (let row = r0; row <= r1; row++) {
        for (let c = c0; c <= c1; c++) value = Math.max(value, cell(HAND_PRESSURE_PALM_ROWS[0] + row, c));
      }
      if (value > palmMax) palmMax = value;
      if (value < threshold) continue;
      palmBandsAbove += 1;
      above += 1;
      if (!geometry.palm) { unplaceable += 1; continue; }
      const centre = geometry.palm.pointAt(mid([r0, r1]) / palmRowCount + 0.5 / palmRowCount,
        mid([c0, c1]));
      const half = geometry.palm.rowBandPitchM * 0.45;
      candidates.push({
        region: 'palm', finger: 'wrist', row: null, column: null, rawColumn: null,
        band: { rows: [r0 + HAND_PRESSURE_PALM_ROWS[0], r1 + HAND_PRESSURE_PALM_ROWS[0]], cols: [c0, c1] },
        value, site: null, centre,
        axis: [sub(centre, times(geometry.palm.rowAxis, half)),
               plus(centre, times(geometry.palm.rowAxis, half))],
        radiusM: radiusOf('palm', value,
          Math.min(geometry.palm.rowBandPitchM, geometry.palm.colBandPitchM)),
      });
    }
  }
  /* Strongest first: the cap keeps the strongest pads, and the number it dropped is reported
     instead of disappearing silently. */
  const ranked = candidates.slice().sort((a, b) => b.value - a.value);
  const pads = ranked.slice(0, HAND_PRESSURE_PAD_MAX);
  pads.forEach((pad, i) => { pad.label = i < HAND_PRESSURE_LABEL_MAX; });
  const fingerCounts = {};
  let palmPads = 0;
  for (const pad of pads) {
    if (pad.region === 'palm') { palmPads += 1; continue; }
    fingerCounts[pad.finger] = (fingerCounts[pad.finger] || 0) + 1;
  }
  return {
    pads, max, threshold, side: side || null, available: true, baseline_ready: Boolean(baseline),
    raw_max: rawMax, baseline_max: baseline ? handPressureGridMax(baseline) : null,
    cells, above, drawn: pads.length, suppressed: Math.max(0, ranked.length - pads.length),
    unplaceable, palmMax, palmBandsAbove, palmPads, fingerCounts,
    top: pads.length ? pads[0] : null,
    labelled: pads.filter((pad) => pad.label).length,
  };
}


function handTactileScores() {
  const glove = (state && state.glove) || {};
  const scores = glove.finger_scores;
  if (!scores) return null;
  const rows = {};
  let max = 0;
  for (const [chain, site] of Object.entries(HAND_TACTILE_SITE)) {
    const value = Number(scores[site]);
    if (!isFinite(value)) continue;
    rows[chain] = value;
    if (value > max) max = value;
  }
  if (!Object.keys(rows).length) return null;
  return { rows, max, baseline_ready: !!glove.baseline_ready,
           site_source: glove.touch_sites_source || null };
}
function handPressureGrid() {
  const grid = (state && state.glove && state.glove.pressure) || null;
  if (!Array.isArray(grid) || grid.length !== HAND_PRESSURE_GRID[0]) return null;
  if (!Array.isArray(grid[0]) || grid[0].length !== HAND_PRESSURE_GRID[1]) return null;
  return grid;
}
function handPressureBaseline() {
  const baseline = (state && state.glove && state.glove.pressure_baseline) || null;
  if (!Array.isArray(baseline) || baseline.length !== HAND_PRESSURE_GRID[0]) return null;
  if (!Array.isArray(baseline[0]) || baseline[0].length !== HAND_PRESSURE_GRID[1]) return null;
  return baseline;
}
function handPressureResidualGrid() {
  const grid = handPressureGrid(), baseline = handPressureBaseline();
  if (!grid || !baseline) return null;
  return grid.map((row, r) => row.map(
    (value, c) => Math.max(0, (Number(value) || 0) - (Number(baseline[r][c]) || 0))));
}
function handPressureGridMax(grid) {
  let maximum = 0;
  for (const row of grid) {
    for (const value of row) {
      const number = Number(value);
      if (isFinite(number) && number > maximum) maximum = number;
    }
  }
  return maximum;
}
function tactileColor(value, max) {
  const t = max > 0 ? clamp01(value / max) : 0;
  const r = Math.round(64 + 191 * t), g = Math.round(140 - 78 * t), b = Math.round(228 - 186 * t);
  return 'rgb(' + r + ',' + g + ',' + b + ')';
}
function drawPressureCylinder(ctx, a, b, lengthM, radiusPx, color, alpha) {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const lengthPx = Math.hypot(dx, dy);
  const scale = (Math.abs(a[3]) + Math.abs(b[3])) / 2 || 1;
  const sin = lengthM > 0 ? Math.min(1, lengthPx / (lengthM * scale)) : 1;
  const squash = Math.sqrt(Math.max(0, 1 - sin * sin));
  const angle = lengthPx > 0.01 ? Math.atan2(dy, dx) : 0;
  const perp = lengthPx > 0.01 ? [-dy / lengthPx, dx / lengthPx] : [0, 1];
  ctx.save();
  // body: the silhouette between the two caps
  ctx.globalAlpha = alpha;
  ctx.beginPath();
  ctx.moveTo(a[0] + perp[0] * radiusPx, a[1] + perp[1] * radiusPx);
  ctx.lineTo(b[0] + perp[0] * radiusPx, b[1] + perp[1] * radiusPx);
  ctx.lineTo(b[0] - perp[0] * radiusPx, b[1] - perp[1] * radiusPx);
  ctx.lineTo(a[0] - perp[0] * radiusPx, a[1] - perp[1] * radiusPx);
  ctx.closePath();
  ctx.fillStyle = color; ctx.fill();
  ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.stroke();
  // far cap first, near cap over it, so the tube reads as a body with a direction
  for (const [end, cap] of [[a, 0.55], [b, 1]]) {
    ctx.globalAlpha = Math.min(1, alpha * cap);
    ctx.beginPath();
    ctx.ellipse(end[0], end[1], radiusPx, radiusPx * squash, angle, 0, Math.PI * 2);
    ctx.fillStyle = color; ctx.fill();
  }
  // a highlight along one side: the shading that makes a flat silhouette read as a tube
  ctx.globalAlpha = Math.min(1, alpha * 0.45);
  ctx.strokeStyle = '#ffffff';
  ctx.lineCap = 'round';
  ctx.lineWidth = Math.max(1, radiusPx * 0.45);
  ctx.beginPath();
  ctx.moveTo(a[0] + perp[0] * radiusPx * 0.35, a[1] + perp[1] * radiusPx * 0.35);
  ctx.lineTo(b[0] + perp[0] * radiusPx * 0.35, b[1] + perp[1] * radiusPx * 0.35);
  ctx.stroke();
  ctx.restore();
}
function drawPressurePadLayer(ctx, field, geometry) {
  const span = Math.max(1, field.max);
  const project = geometry.project;
  ctx.save();
  ctx.font = '10px sans-serif';
  const drawn = field.pads.map((pad) => {
    const a = project(pad.axis[0][0], pad.axis[0][1], pad.axis[0][2]);
    const b = project(pad.axis[1][0], pad.axis[1][1], pad.axis[1][2]);
    const centre = project(pad.centre[0], pad.centre[1], pad.centre[2]);
    return { pad, a, b, centre, depth: centre[2] };
  }).sort((one, two) => two.depth - one.depth);
  for (const item of drawn) {
    const { pad, a, b, centre } = item;
    const level = clamp01(pad.value / span);
    const lengthM = Math.hypot(pad.axis[1][0] - pad.axis[0][0], pad.axis[1][1] - pad.axis[0][1],
      pad.axis[1][2] - pad.axis[0][2]);
    const scale = (Math.abs(a[3]) + Math.abs(b[3])) / 2 || 1;
    const near = 1 - clamp01((centre[2] + 0.05) / 0.10);
    drawPressureCylinder(ctx, a, b, lengthM, Math.max(1.4, pad.radiusM * scale),
      tactileColor(pad.value, span), Math.min(0.95, 0.34 + 0.44 * level + 0.14 * near));
    if (!pad.label) continue;
    ctx.globalAlpha = 0.95;
    ctx.fillStyle = '#e7edf2';
    ctx.fillText(String(Math.round(pad.value)), centre[0] + 6, centre[1] - 6);
  }
  ctx.restore();
}
return {setGlove(glove){state={glove};},handTactileScores,handPressurePads,drawPressurePadLayer,tactileColor};})();
