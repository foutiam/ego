# 03 hand node → 04 interface (v1, 2026-11-27)

> Registration status (updated 2026-12-01): the default 03 hand method for registered `seg-` segments is
> **`human_emf_tip_ik`**, the same as `segmentDefaults.skeleton` in `viewer/workflow-methods.json` (owner
> 2026-11-30). Code `viewer/compute/hand03_emf_tip_ik.py`; runner `scripts/workflow_03_seg.py` (8796 queue, stage
> `skeleton`); pointer `viewer/computed/<seg>/manifest-03-human_emf_tip_ik-30hz.json` (index schema
> `ego-03-hand-emf-tip-ik-index-v1`, arrays `hand-clean-30hz.{npz,json}`). It keeps the clean_v2 field set (so the v2
> field table below applies) and adds joint angles / limits / violations (`joint_angles_deg`, `joint_limit_*_deg`,
> `joint_violation_deg`), IK residuals (`ik_tip_error_mm`, `ik_direction_error_deg`), `finger_position_error_cm` and
> the wrist anchor source (`wrist_anchor_source`: none / stereo_only / exo_only / fused_ivw). It reads 01
> `handSamples` (incl. per-frame `wristSigma` and `fusedWrists`) and `touch`. Derived 03 outputs built on it:
> `human_mano_pose` (MANO hand), plus the touch methods `hand03_touch_fast` / `hand03_touch_atlas`.
>
> **`human_emf_clean_v2`** (section v2 below) stays registered as an **optional comparison method**: still selectable
> in the 03 node and in 04, results and reader unchanged, but not the default. `human_emf_clean_v1` is history only:
> its results and reader are kept, but it is not offered in the web workflow and 04 does not accept it as a new input.

Owner: 03 (hand). Method id: `human_emf_clean_v1`. Code: `viewer/compute/hand03_clean.py`
(tests: `viewer/compute/test_hand03_clean.py`). Existing 03 outputs (`human_emf`, `emf-hand-*-30hz.json`)
are read only and never rewritten; this method is an additional, switchable 03 method.

## What 03 owns, and what it does not

| Error source | Done in 03 | Not in 03 |
|---|---|---|
| Wrist label (AprilTag) | per-source tag offset (cam1 vs cam0) removed, tag spikes removed, occlusion gaps ≤ 0.5 s filled between good anchors, per-frame wrist σ | wrist-to-object offset (04, from contacts) |
| Tactile noise | per-finger baseline, hysteresis, min duration 0.10 s, gap close 0.10 s, multi-finger consistency, trusted contact intervals and grasp windows | contact location on the object (04) |
| EMF finger interference | temporal spikes (Hampel on bend angles and tip), joint-limit and bone-length checks per finger, refill from good neighbours with constant bone lengths (≤ 0.5 s), else edge hold or flagged | — |

## Files (per clip)

* Pointer: `viewer/computed/<clip>/manifest-03-hand-clean-30hz.json`
  `schema=ego-03-hand-clean-index-v1`, `owner=03`, `methodId`, `clip`, `jobId`, `outputHz=30`,
  `samplingIdentitySha256`, `targetRevision`, `handCleanUrl`/`handCleanSha256`, `arraysUrl`/`arraysSha256`,
  `handReferenceSha256` (the 03 `human_emf` reference it was computed from).
* Receipt: `versions/<job>-30-hand-clean/hand-clean-30hz.json` (`schema=ego-03-hand-clean-30hz-v1`):
  inputs with sha256, code sha256, `parameters`, `flagBits`, `report` (counts, wrist source bias,
  label switches, tactile baselines/thresholds, **contact `intervals`**, **`grasps`**),
  `wristMountSystematicSigma` (uncalibrated prior).
* Arrays: `versions/<job>-30-hand-clean/hand-clean-30hz.npz` (allow_pickle=False).

Reader for 04: `hand03_clean.load_hand_clean(clip) -> (arrays, receipt)`; it re-checks hashes and refuses a
result whose 30 Hz sampling identity or 03 reference no longer matches `manifest-30hz.json`.

## Arrays (N = 30 Hz grid frames of `manifest-30hz.json`; frame `reference`, metres)

Same names as the 04 source snapshot, so 04 can swap them in before its own 120 Hz qpos fit:

| field | shape | meaning |
|---|---|---|
| `source_times_s` | N | absolute source seconds, the common 30 Hz grid |
| `source_joints_reference_m` | N×25×3 | clean hand joints = R·local + t (NaN where `source_hand_valid` is false) |
| `source_hand_valid` | N | local hand usable and wrist observed/filled |
| `selected_hand_xyz_local_m` | N×25×3 | clean wrist-local hand (joint 0 = origin), constant bone lengths in repaired frames |
| `selected_hand_local_point_valid` | N×25 | |
| `source_wrist_position_reference_m` | N×3 | clean wrist translation |
| `source_wrist_rotation_reference` | N×3×3 | clean R_reference_from_wrist |
| `source_wrist_valid` | N | |
| `finger_names`, `finger_joint_chains` | 5 | thumb…pinky, joint chains as in the snapshot |

Quality, flags and contacts:

| field | shape | meaning |
|---|---|---|
| `wrist_state` | N | `observed` / `filled` / `missing` |
| `wrist_sigma_position_m`, `wrist_sigma_rotation_deg` | N | per-frame wrist 1σ prior (by tag source, corner RMS, distance to nearest good anchor); not calibrated |
| `finger_state` | N×5 | `observed` / `repaired` / `held` / `unrepaired` / `missing` |
| `finger_flags`, `frame_flags` | N×5, N | bitmask, see below; `frame_flags` = OR over fingers + wrist bits |
| `bad_frame` | N | spike / joint limit / bone length / EMF sensor invalid / wrist spike detected (before repair) |
| `finger_quality`, `hand_quality`, `wrist_quality`, `frame_quality` | N×5, N, N, N | 1 observed, 0.7 repaired, 0.6 wrist filled, 0.4 held, 0.1 unrepaired, 0 missing; `frame_quality = hand × wrist` |
| `contact_active` | N×5 | **trusted** contact per finger (use this) |
| `contact_raw_active` | N×5 | hysteresis only, before duration/consistency filtering |
| `contact_score` | N×5 | (counts − baseline) / enter threshold |
| `grasp_active` | N | thumb + ≥1 other trusted finger, ≥ 0.20 s |
| `tactile_valid` | N | tactile sample within one frame |
| `raw_hand_xyz_local_m`, `raw_local_valid` | | unmodified 03 input, for comparison |
| `source_exposure_index` | N | nearest source exposure |

`flagBits`: joint_spike 1, joint_limit 2, bone_length 4, emf_sensor_invalid 8, finger_repaired 16,
finger_held 32, finger_unrepaired 64, wrist_spike 128, wrist_filled 256, wrist_missing 512,
local_missing 1024, wrist_label_switch 2048.

Contact intervals (`report.tactile.intervals[]`): `finger`, `startS`, `endS`, `startIndex`, `endIndex`,
`peakCountsAboveBaseline`, `otherFingerOverlap`, `trusted`, `confidence`, `reason`
(`strong`, `multi_finger`, `strong+multi_finger`, `isolated_weak`). Grasp windows (`report.tactile.grasps[]`):
`startS`, `endS`, `startIndex`, `endIndex`, `fingers`.

## What 04 can remove

`source04_geometry_c2f.repair_emf_spikes()` and `clean_tactile()` are replaced by `selected_hand_xyz_local_m` /
`source_wrist_*` and `contact_active` / `report.tactile.intervals`. 04 keeps its frame transform to the scene
world and its own 120 Hz `reference_hand_qpos` fit (that representation depends on 04's scene frame and hand
proxy), now fed with the clean arrays. The 03 grid is the 30 Hz grid, not the irregular exposure clock.

## Known limits

* In marker-missing exposures the current 03 `human_emf` has no local hand either; 03 fills ≤ 0.5 s gaps only.
  Recovering the local hand from raw EMF independently of the AprilTag would be a separate 03 upgrade.
* σ values and the tag-mount prior are stated priors, not calibration; the 36 mm start offset seen by 04 is
  larger than the 03 wrist σ (≈ 5–13 mm), so most of it is unlikely to be wrist-label noise alone.
* Tactile timing uses per-exposure counts (≈ 30 Hz); the raw ~200 Hz glove stream is not yet a 03 input.

---

# v2: `human_emf_clean_v2` (optional comparison method; the default is `human_emf_tip_ik`, see the top)

Code: `viewer/compute/hand03_clean_v2.py` (reuses the v1 detectors; v1 file and v1 results unchanged).
Pointer: `viewer/computed/<clip>/manifest-03-human_emf_clean_v2-30hz.json`;
results: `versions/<job>-30-hand-clean-v2/hand-clean-30hz.{npz,json}`.
Reader: `hand03_clean_v2.load_hand_clean(clip, method='human_emf_clean_v2')` (also accepts `human_emf_clean_v1`).

Every 30 Hz frame now has a value: interior gaps of any length are interpolated between good anchors and clip
edges are held, so `source_hand_valid` / `source_wrist_valid` are true wherever any good sample exists; how much
to trust a frame is given by the kind, the anchor gaps and the confidence/σ below.

Kinds (`kind_names`): 0 missing, 1 observed, 2 interpolated (no usable sample, between good anchors),
3 repaired (sample present but detected bad, refilled), 4 held (clip edge, nearest good anchor kept).

| field | shape | meaning |
|---|---|---|
| `wrist_kind` | N | kind of the wrist sample (observed = bracketing good exposures ≤ 0.10 s apart) |
| `wrist_gap_left_s`, `wrist_gap_right_s` | N | time to the nearest good wrist anchor on each side (inf if none) |
| `wrist_sigma_position_m`, `wrist_sigma_rotation_deg` | N | σ: tag-source base × corner RMS; + 0.08 m/s, 40°/s × distance to nearest anchor when interpolated; + 0.20 m/s, 90°/s when held |
| `wrist_confidence` | N | min(4 mm / σ_pos, 1.5° / σ_rot), 0–1 |
| `finger_kind` | N×5 | kind per finger chain |
| `finger_gap_left_s`, `finger_gap_right_s` | N×5 | time to nearest good sample of that finger |
| `finger_confidence` | N×5 | 1 observed; 0.9·exp(−d/0.25 s) interpolated/repaired; 0.6·exp(−d/0.25 s) held |
| `finger_sigma_local_m` | N×5 | wrist-local σ: 3 mm + 0.05 m/s·d (held 0.12 m/s·d) |
| `joint_confidence_local` | N×25 | finger confidence on that finger's joints (joint 0 = 1) |
| `joint_confidence` | N×25 | `joint_confidence_local × wrist_confidence` (for reference-frame joints) |
| `joint_sigma_m` | N×25 | √(σ_wrist,pos² + (lever·σ_wrist,rot)² + σ_local²), reference frame |
| `hand_confidence`, `frame_confidence` | N | min finger confidence; × wrist confidence |
| `tactile_counts` | N×5 | per-finger counts linearly interpolated in time onto the grid (gap ≤ 0.10 s) |
| `tactile_signal_counts` | N×5 | counts − per-finger baseline |
| `contact_level_probability` | N×5 | logistic of the signal around (enter+leave)/2, width max(noise, (enter−leave)/4) |
| `contact_confidence` | N×5 | **continuous 0–1 contact confidence**: level probability, ≥ 0.6 in closed gaps, × 0.4 in isolated weak intervals, × 0.3 for activity removed by the 0.10 s minimum duration, 0 when tactile is invalid |
| `contact_evidence_bits` | N×5 | why: above_enter 1, hysteresis_hold 2, gap_closed 4, short_removed 8, isolated_weak 16, multi_finger_support 32, strong 64, tactile_invalid 128 (`contactEvidenceBits` in the receipt) |
| `contact_active`, `grasp_active`, `grasp_confidence` | | trusted binary contact / grasp, and min(thumb, best other finger) confidence in a grasp |

The per-finger basis (baseline, noise, enter/leave thresholds) is in `report.tactile.fingers`; intervals and
grasps as in v1. All other v1 fields (`source_*`, `frame_flags`, `finger_flags`, `bad_frame`, raw inputs) remain.
