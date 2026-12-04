"""Image-supported cup observations for complete recordings.

Importing this module performs no I/O or model loading. Old masks are search
proposals, never segmentation truth. No object trajectory, clip identifier,
frame-specific prompt, pressure-derived pose, or fitted scale is consumed.
SAM2 is the default segmentation backend; color only supplies automatic prompts.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

from pathlib import Path
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np


DEFAULTS = {
    "stereo_max_gap_ms": 5.0,
    "min_seed_radius_px": 2.5,
    "min_cup_pixels": 60,
    "max_cup_image_fraction": 0.10,
    "max_marker_overlap_fraction": 0.025,
    "min_sam_score": 0.35,
    "white_min_value": 140,
    "white_max_saturation": 105,
    "flow_fb_max_px": 1.5,
    "flow_min_inliers": 6,
    "sam2_device": "cpu",
    "cpu_threads": 4,
    "max_output_bytes": 9_000_000,
}


def _resolve(root, name):
    path = Path(name)
    return path if path.is_absolute() else root / path


def _disk(radius):
    radius = max(1, int(round(radius)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


def _bbox(mask, margin=0):
    y, x = np.where(mask)
    if not len(x):
        return None
    h, w = mask.shape
    return [max(0, int(x.min()) - margin), max(0, int(y.min()) - margin),
            min(w - 1, int(x.max()) + margin), min(h - 1, int(y.max()) + margin)]


def _center(mask):
    y, x = np.where(mask)
    return None if not len(x) else np.array([x.mean(), y.mean()])


def _component_at(mask, point):
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), 8)
    x, y = np.rint(point).astype(int)
    value = labels[y, x]
    return labels == value if value else np.zeros(mask.shape, bool)


def _flow(old_image, image, mask, cfg):
    """Transport only image-supported features, with forward/backward checks."""
    info = {"valid": False, "inliers": 0, "reason": "insufficient_features"}
    old_gray = cv2.cvtColor(old_image, cv2.COLOR_BGR2GRAY)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    points = cv2.goodFeaturesToTrack(old_gray, 100, .005, 3,
                                   mask=mask.astype(np.uint8) * 255)
    if points is None or len(points) < cfg["flow_min_inliers"]:
        return None, info
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(old_gray, gray, points, None)
    if nxt is None:
        return None, info
    back, bok, _ = cv2.calcOpticalFlowPyrLK(gray, old_gray, nxt, None)
    if back is None:
        return None, info
    fb = np.linalg.norm(points.reshape(-1, 2) - back.reshape(-1, 2), axis=1)
    keep = ok.ravel().astype(bool) & bok.ravel().astype(bool)
    keep &= np.isfinite(fb) & (fb <= cfg["flow_fb_max_px"])
    if keep.sum() < cfg["flow_min_inliers"]:
        return None, info
    affine, inliers = cv2.estimateAffinePartial2D(
        points.reshape(-1, 2)[keep], nxt.reshape(-1, 2)[keep],
        method=cv2.RANSAC, ransacReprojThreshold=2.0)
    count = 0 if inliers is None else int(inliers.sum())
    if affine is None or count < cfg["flow_min_inliers"]:
        return None, info
    scale = float(np.sqrt(np.linalg.det(affine[:, :2])))
    if not np.isfinite(scale) or not .5 < scale < 2.0:
        return None, {**info, "reason": "implausible_image_warp"}
    transported = cv2.warpAffine(mask.astype(np.uint8), affine,
                                 (gray.shape[1], gray.shape[0]),
                                 flags=cv2.INTER_NEAREST).astype(bool)
    return transported, {"valid": True, "inliers": count,
                         "median_fb_px": float(np.median(fb[keep])),
                         "image_scale_ratio": scale,
                         "reason": "current_image_features"}


def _markers(image, detector):
    corners, ids, _ = detector.detectMarkers(image)
    exclusion = np.zeros(image.shape[:2], np.uint8)
    records = []
    if ids is not None:
        for polygon, ident in zip(corners, ids.ravel()):
            p = polygon.reshape(4, 2).astype(float)
            cv2.fillConvexPoly(exclusion, np.rint(p).astype(np.int32), 1)
            records.append({"id": int(ident), "corners": p,
                            "center": p.mean(axis=0)})
    return exclusion.astype(bool), records


class _PinnedSAM2:
    def __init__(self, root, cfg):
        vendor = root / "outputs/retarget-cup-motion-20261018/vendor"
        receipt = json.loads((vendor / "sam2-source.json").read_text(encoding="utf8"))
        checkpoint = vendor / "sam2.1_hiera_tiny.pt"
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest != receipt["checkpoint_sha256"]:
            raise ValueError("Existing SAM2 checkpoint hash does not match provenance")
        for item in (vendor / "python", vendor / "sam2-source"):
            if str(item) not in sys.path:
                sys.path.insert(0, str(item))
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        torch.set_num_threads(int(cfg["cpu_threads"]))
        self.torch = torch
        self.predictor = SAM2ImagePredictor(build_sam2(
            "configs/sam2.1/sam2.1_hiera_t.yaml", str(checkpoint),
            device=cfg["sam2_device"], apply_postprocessing=False))
        self.provenance = {"backend": "pinned_local_SAM2_tiny",
                           "checkpoint": str(checkpoint), "sha256": digest,
                           "device": cfg["sam2_device"],
                           "torch_threads": torch.get_num_threads(),
                           "torch_interop_threads": torch.get_num_interop_threads(),
                           "parameter_dtype": str(next(model_parameter for model_parameter in self.predictor.model.parameters()).dtype),
                           "inference_mode": True}

    def set_image(self, image):
        with self.torch.inference_mode():
            self.predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    def predict(self, points, labels, box=None):
        with self.torch.inference_mode():
            masks, scores, _ = self.predictor.predict(
                point_coords=np.asarray(points, np.float32),
                point_labels=np.asarray(labels, np.int32),
                box=None if box is None else np.asarray(box, np.float32),
                multimask_output=True)
        return np.asarray(masks, bool), np.asarray(scores, float)


def _automatic_prompts(image, proposal, prior, marker_mask, marker_records, cfg):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 1] < cfg["white_max_saturation"])
    white &= hsv[:, :, 2] > cfg["white_min_value"]
    white &= ~cv2.dilate(marker_mask.astype(np.uint8), _disk(2)).astype(bool)
    anchor = prior if prior is not None and prior.any() else proposal
    bounds = _bbox(anchor)
    if bounds is None:
        return None, "no_target_search_proposal"
    diameter = max(bounds[2] - bounds[0], bounds[3] - bounds[1], 12)
    # A prior is an image-warp search constraint, not a pose or foreground label.
    search = cv2.dilate(anchor.astype(np.uint8), _disk(.35 * diameter)).astype(bool)
    candidate = white & search
    distance = cv2.distanceTransform(candidate.astype(np.uint8), cv2.DIST_L2, 3)
    # Prior overlap separates disconnected tape/pad alternatives without a pose.
    if prior is not None and prior.any():
        distance *= .3 + .7 * cv2.dilate(prior.astype(np.uint8), _disk(3))
    y, x = np.unravel_index(int(np.argmax(distance)), distance.shape)
    if float(distance[y, x]) < cfg["min_seed_radius_px"]:
        return None, "no_image_supported_cup_body_seed"
    positive = [int(x), int(y)]
    connected = _component_at(candidate, positive)
    positives = [positive]
    # Use a second thick interior point when available. Thin annular tape and
    # disconnected white fingertip pads are not additional positive prompts.
    yy, xx = np.indices(candidate.shape)
    seed_distance = np.hypot(xx - x, yy - y)
    radius = float(distance[y, x])
    # A narrow bright bridge can connect the cup to a tape ring. Stay in the
    # same thick interior basin, rather than adding a point on another lobe.
    interior = _component_at(connected & (distance >= .50 * radius), positive)
    interior &= (seed_distance >= .65 * radius) & (seed_distance <= 2.5 * radius)
    if interior.any():
        merit = seed_distance * np.sqrt(np.maximum(distance, 0))
        merit[~interior] = -1
        py, px = np.unravel_index(int(np.argmax(merit)), merit.shape)
        positives.append([int(px), int(py)])
    negative = [r["center"].tolist() for r in marker_records]
    # Other white connected components are competing instances, not cup pixels.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), 8)
    competitors = []
    withheld = []
    # Compute this large search dilation once, not once per white component.
    nearby_search = cv2.dilate(search.astype(np.uint8), _disk(diameter)).astype(bool)
    protected_target = cv2.dilate(anchor.astype(np.uint8), _disk(radius)).astype(bool)
    for lab in range(1, n):
        if stats[lab, cv2.CC_STAT_AREA] < 25 or labels[y, x] == lab:
            continue
        region = labels == lab
        if not (region & nearby_search).any():
            continue
        # A shadow, glove or a one-pixel threshold gap can split ONE cup into
        # multiple white components. Proposal/prior-supported fragments are
        # ambiguous foreground, never automatic negative prompts. This does
        # not promote the proposal to a verified cup mask.
        anchor_pixels = int((region & protected_target).sum())
        if anchor_pixels >= 3:
            withheld.append({"component": int(lab), "anchor_pixels": anchor_pixels,
                             "reason": "target_or_near_boundary_ambiguous_foreground"})
            continue
        d = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
        yy, xx = np.unravel_index(int(np.argmax(d)), d.shape)
        if d[yy, xx] >= 2:
            competitors.append([int(xx), int(yy)])
    competitors.sort(key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)
    negative.extend(competitors[:12])
    # Dark holes in a bright component provide a tape-ring rejection cue only;
    # they are not used to infer a cup's three-dimensional opening or axis.
    box = _bbox(search)
    return {"positive": positives, "negative": negative,
            "competitor_negative": competitors[:12], "box": box,
            "negative_withheld": withheld,
            "seed_radius_px": float(distance[y, x]),
            "white": white, "search": search, "connected": connected,
            "anchor": anchor, "search_diameter_px": float(diameter)}, None


def _isolate_thick_body(mask, seed, seed_radius, additional_seeds=()):
    """Separate a seed-supported body from thin bridges and annular appendages.

    This is a source-mask qualification step, not a reconstructed full cup.
    Newly cut boundaries are returned as unknown and must not constrain a rim.
    """
    mask = np.asarray(mask, bool)
    x, y = map(int, seed)
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    # The image-supported interior radius is independent of a SAM candidate's
    # accidental slit at the prompt. A slit must not weaken bridge separation.
    radius = max(2, int(round(.35 * float(seed_radius))))
    core = distance > radius
    supported_seeds = [seed, *additional_seeds]
    main_core = np.zeros_like(core)
    for point in supported_seeds:
        main_core |= _component_at(core, point)
    if not main_core.any():
        return mask, np.zeros_like(mask), {"body_core_pixels": 0}, "no_thick_seed_supported_body"
    restored = cv2.dilate(main_core.astype(np.uint8), _disk(radius + 1)).astype(bool)
    clean = mask & restored
    removed = mask & ~clean
    unknown_boundary = cv2.dilate(removed.astype(np.uint8), _disk(3)).astype(bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), 8)
    main_labels = {int(labels[int(p[1]), int(p[0])]) for p in supported_seeds} - {0}
    other_core_sizes = [int(stats[j, cv2.CC_STAT_AREA]) for j in range(1, n) if j not in main_labels]
    metrics = {"body_core_pixels": int(main_core.sum()),
               "separation_radius_px": radius, "raw_pixels": int(mask.sum()),
               "removed_thin_or_disconnected_pixels": int(removed.sum()),
               "retained_fraction": float(clean.sum() / max(1, mask.sum())),
               "other_core_pixels": other_core_sizes}
    # A second comparably thick lobe is a competing instance, not an appendage
    # that can safely be discarded while claiming a single identified object.
    if other_core_sizes and max(other_core_sizes) > .4 * main_core.sum():
        return clean, unknown_boundary, metrics, "multiple_thick_instance_lobes"
    if metrics["retained_fraction"] < .45:
        return clean, unknown_boundary, metrics, "source_instance_too_ambiguous_after_separation"
    return clean, unknown_boundary, metrics, None


def _black_white_pattern(image, mask):
    """Detect a plate-like high-contrast source contradiction without decoding."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    interior = cv2.erode(mask.astype(np.uint8), _disk(2)).astype(bool)
    count = max(1, int(interior.sum()))
    dark = (gray < 80) & interior
    bright = (gray > 170) & interior
    edges = cv2.Canny(gray, 50, 120) > 0
    edge_fraction = float((edges & interior).sum() / count)
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), 8)
    dark_islands = sum(int(stats[j, cv2.CC_STAT_AREA]) >= 4 for j in range(1, n))
    dark_fraction, bright_fraction = float(dark.sum() / count), float(bright.sum() / count)
    contradiction = dark_fraction >= .15 and bright_fraction >= .25 and (edge_fraction >= .08 or dark_islands >= 3)
    return bool(contradiction), {"dark_fraction": dark_fraction,
                                 "bright_fraction": bright_fraction,
                                 "internal_edge_fraction": edge_fraction,
                                 "dark_islands": int(dark_islands),
                                 "decoded_marker_required": False}


def _score_cup(mask, score, prompts, marker_mask, geometry, cfg):
    area = int(mask.sum())
    metrics = {"sam_score": float(score), "pixels": area}
    if area < cfg["min_cup_pixels"] or area > mask.size * cfg["max_cup_image_fraction"]:
        return False, "candidate_area", metrics
    positive = all(mask[y, x] for x, y in prompts["positive"])
    violations = [[float(x), float(y)] for x, y in prompts["negative"]
                  if mask[int(round(y)), int(round(x))]]
    negative = not violations
    overlap = float((mask & marker_mask).sum() / area)
    white_fraction = float((mask & prompts["white"]).sum() / area)
    anchor_overlap = float((mask & prompts["anchor"]).sum() / area)
    b = _bbox(mask)
    aspect = max((b[2] - b[0] + 1) / (b[3] - b[1] + 1),
                 (b[3] - b[1] + 1) / (b[2] - b[0] + 1))
    shape_ratio = max(geometry["height_m"] / geometry["rim_diameter_m"],
                      geometry["rim_diameter_m"] / geometry["height_m"])
    metrics.update(marker_fraction=overlap, white_fraction=white_fraction,
                   anchor_overlap=anchor_overlap, bbox_aspect=float(aspect),
                   positive_agreement=bool(positive), negative_agreement=bool(negative),
                   negative_violations=violations)
    if not positive or not negative:
        return False, "automatic_prompt_disagreement", metrics
    if overlap > cfg["max_marker_overlap_fraction"]:
        return False, "decoded_marker_identity_contradiction", metrics
    if score < cfg["min_sam_score"] or white_fraction < .45:
        return False, "weak_segmentation_or_material_support", metrics
    if aspect > 3 * shape_ratio or anchor_overlap < .08:
        return False, "shape_or_target_continuity_contradiction", metrics
    return True, "image_supported_target_candidate_not_identity_truth", metrics


def _glove_prompt(image, cup_point, cup_mask, marker_records):
    hand = [r for r in marker_records if r["id"] in (1, 2)]
    if not hand:
        return None
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray_material = (hsv[:, :, 1] < 125) & (hsv[:, :, 2] > 45) & (hsv[:, :, 2] < 165)
    region = np.zeros(image.shape[:2], np.uint8)
    for r in hand:
        center = r["center"]
        polygon = center + 2.2 * (r["corners"] - center)
        cv2.fillConvexPoly(region, np.rint(polygon).astype(np.int32), 1)
    seed_region = gray_material & (region > 0) & ~cup_mask
    d = cv2.distanceTransform(seed_region.astype(np.uint8), cv2.DIST_L2, 3)
    y, x = np.unravel_index(int(np.argmax(d)), d.shape)
    if d[y, x] < 1.5:
        return None
    return {"positive": [[int(x), int(y)], hand[0]["center"].tolist()],
            "negative": [cup_point], "gray_seed": [int(x), int(y)]}


def build_observations(rows, evidence, fixed_geometry, output_dir, *,
                       progress=None, check=None, config=None):
    """Return source-bound observations; caller owns pose fitting and publication.

    Configuration may inject a resident ``sam2_backend`` implementing
    ``set_image(BGR)`` and ``predict(points, labels, box=None)->(masks,scores)``.
    Otherwise the existing hash-pinned local CPU SAM2 is actually loaded and used.
    All arrays and masks are in the original source image pixel grid. Geometry
    fields in input rows are deliberately ignored except image/camera timestamps.
    """
    started = time.monotonic()
    cfg = {**DEFAULTS, **(config or {})}
    root = Path(cfg.get("project_root", Path(__file__).resolve().parents[4]))
    dest = Path(output_dir)
    if not _data_root.within(dest.resolve(), root.resolve()):
        raise ValueError("Observation output must stay in the project workspace")
    geometry = {k: fixed_geometry[k] for k in
                ("object_id", "height_m", "rim_diameter_m", "bottom_diameter_m")}
    if not all(np.isfinite(geometry[k]) and geometry[k] > 0 for k in geometry if k != "object_id"):
        raise ValueError("Fixed metric geometry must contain positive finite dimensions")
    if geometry["bottom_diameter_m"] > geometry["rim_diameter_m"]:
        raise ValueError("This builder supports the declared expanding-rim cup profile")
    receipt_path = dest / "observations.json"
    if receipt_path.exists():
        raise FileExistsError("Preserve an existing observation run")
    dest.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(
        cv2.aruco.DICT_APRILTAG_36h11), cv2.aruco.DetectorParameters())
    backend = cfg.get("sam2_backend")
    states = [None, None]
    calls = {"images_read": 0, "sam2_image_embeddings": 0,
             "sam2_cup_decodes": 0, "sam2_glove_decodes": 0}
    frames, written = [], 0

    def save_mask(name, mask):
        nonlocal written
        path = dest / name
        if path.exists():
            raise FileExistsError(str(path))
        ok, data = cv2.imencode(".png", mask.astype(np.uint8) * 255,
                                [cv2.IMWRITE_PNG_COMPRESSION, 9])
        if not ok:
            raise RuntimeError("PNG encoding failed")
        if written + data.nbytes > cfg["max_output_bytes"]:
            raise RuntimeError("Observation mask output byte cap exceeded")
        path.write_bytes(data.tobytes())
        written += data.nbytes
        return str(path)

    for i, row in enumerate(rows):
        if check:
            check()
        frame = {"index": i, "time_s": float(row["time_s"]), "eyes": []}
        devices = [int(Path(p).stem) for p in row["source_paths"]]
        gap = abs(devices[1] - devices[0]) / 1e6 if len(devices) > 1 else None
        for eye, source in enumerate(row["source_paths"][:2]):
            eye_started = time.monotonic()
            if check:
                check()
            source_path = _resolve(root, source)
            rec = {"eye": eye, "source_image": str(source_path),
                   "device_ns": devices[eye], "device_gap_ms": gap,
                   "host_time_s": float(row.get("camera_times_s", [row["time_s"]] * 2)[eye]),
                   "mask_path": None, "occluder_path": None,
                   "known_background_path": None, "marker_exclusion_path": None,
                   "valid": False, "quality": "unknown", "manual_reviewed": False,
                   "mask_origin": "automatic_SAM2_from_image_prompts",
                   "identity_reason": "unprocessed", "coordinate_space": "source_image_pixels",
                   "fixed_geometry": geometry, "scale_optimized": False}
            frame["eyes"].append(rec)
            if eye == 1 and (gap is None or gap > cfg["stereo_max_gap_ms"]):
                rec["identity_reason"] = "device_pair_gap_exceeds_gate"
                continue
            image = cv2.imread(str(source_path))
            calls["images_read"] += 1
            if image is None:
                rec["identity_reason"] = "missing_source_image"
                continue
            rec["source_sha256"] = hashlib.sha256(source_path.read_bytes()).hexdigest()
            rec["image_size"] = [image.shape[1], image.shape[0]]
            marker_mask, markers = _markers(image, detector)
            rec["current_marker_ids"] = [r["id"] for r in markers]
            mask_name = row.get("source_masks", [None, None])[eye]
            proposal = None if mask_name is None else cv2.imread(str(_resolve(root, mask_name)), 0)
            if proposal is None:
                proposal = np.zeros(image.shape[:2], bool)
            else:
                proposal = cv2.resize(proposal, (image.shape[1], image.shape[0]),
                                      interpolation=cv2.INTER_NEAREST) > 0
            rec["proposal_mask"] = None if mask_name is None else str(_resolve(root, mask_name))
            rec["proposal_is_identity_truth"] = False
            prior, flow_info = None, {"valid": False, "reason": "first_target_initialization"}
            if states[eye] is not None:
                previous = states[eye]
                prior, flow_info = _flow(previous["image"], image, previous["mask"], cfg)
                if prior is None:
                    # An observed marker displacement moves a SEARCH region only.
                    old_hand = previous["hand_centers"]
                    match = next((m for m in markers if m["id"] in old_hand), None)
                    prior = previous["mask"].copy()
                    if match is not None:
                        shift = match["center"] - old_hand[match["id"]]
                        affine = np.array([[1, 0, shift[0]], [0, 1, shift[1]]], float)
                        shifted = cv2.warpAffine(prior.astype(np.uint8), affine,
                                                (image.shape[1], image.shape[0])).astype(bool)
                        prior |= shifted
                        flow_info["search_only_marker_shift_px"] = shift.tolist()
                    flow_info["fallback"] = "last_visible_and_observed_hand_search_only"
            rec["image_transport"] = flow_info
            prompt_started = time.monotonic()
            prompts, reason = _automatic_prompts(image, proposal, prior, marker_mask, markers, cfg)
            rec["prompt_seconds"] = time.monotonic() - prompt_started
            if prompts is None:
                rec["identity_reason"] = reason
                continue
            rec["automatic_prompts"] = {k: prompts[k] for k in
                                        ("positive", "negative", "competitor_negative", "negative_withheld", "box", "seed_radius_px")}
            if backend is None:
                backend = _PinnedSAM2(root, cfg)
            embedding_started = time.monotonic()
            backend.set_image(image)
            rec["embedding_seconds"] = time.monotonic() - embedding_started
            calls["sam2_image_embeddings"] += 1
            points = prompts["positive"] + prompts["negative"]
            labels = [1] * len(prompts["positive"]) + [0] * len(prompts["negative"])
            decode_started = time.monotonic()
            masks, scores = backend.predict(points, labels, box=prompts["box"])
            rec["cup_decode_seconds"] = time.monotonic() - decode_started
            calls["sam2_cup_decodes"] += 1
            trials, qualified_masks, cut_boundaries = [], [], []
            for j, (m, s) in enumerate(zip(masks, scores)):
                clean, cut, separation, separation_reason = _isolate_thick_body(
                    m, prompts["positive"][0], prompts["seed_radius_px"], prompts["positive"][1:])
                pattern, texture = _black_white_pattern(image, clean)
                valid, why, metrics = _score_cup(clean, s, prompts, marker_mask, geometry, cfg)
                if separation_reason:
                    valid, why = False, separation_reason
                if pattern:
                    valid, why = False, "undecoded_black_white_plate_pattern"
                qualified_masks.append(clean)
                cut_boundaries.append(cut)
                trials.append({"candidate": j, "valid": valid, "reason": why,
                               **metrics, "body_separation": separation,
                               "source_texture": texture})
            rec["candidates"] = trials
            allowed = [t for t in trials if t["valid"]]
            if not allowed:
                rec.update(quality="identity_rejected", identity_reason="no_candidate_passed_source_gates")
                rec["wall_seconds"] = time.monotonic() - eye_started
                continue
            chosen = max(allowed, key=lambda t: t["sam_score"] + .15 * t["anchor_overlap"])
            cup = qualified_masks[chosen["candidate"]] & ~marker_mask
            cut_boundary = cut_boundaries[chosen["candidate"]]
            glove = np.zeros(cup.shape, bool)
            gp = _glove_prompt(image, prompts["positive"][0], cup, markers)
            rec["occluder_qualification"] = "unknown_no_current_hand_seed"
            if gp is not None:
                gm, gs = backend.predict(gp["positive"] + gp["negative"], [1, 1, 0])
                calls["sam2_glove_decodes"] += 1
                options = []
                for j, (m, s) in enumerate(zip(gm, gs)):
                    agrees = all(m[int(round(y)), int(round(x))] for x, y in gp["positive"])
                    agrees &= all(not m[int(round(y)), int(round(x))] for x, y in gp["negative"])
                    if agrees and 100 < m.sum() < m.size * .35 and s >= cfg["min_sam_score"]:
                        options.append(j)
                rec["glove_prompts"] = gp
                rec["glove_scores"] = np.asarray(gs).tolist()
                if options:
                    j = max(options, key=lambda n: float(gs[n]))
                    glove = gm[j].astype(bool) & ~cup
                    rec["occluder_qualification"] = "current_gray_hand_and_decoded_marker_supported_candidate"
            boundary = cup & ~cv2.erode(cup.astype(np.uint8), _disk(1)).astype(bool)
            near_hand = cv2.dilate((glove | marker_mask).astype(np.uint8), _disk(3)).astype(bool)
            visible_boundary = boundary & ~near_hand & ~cut_boundary
            is_partial = bool((boundary & (near_hand | cut_boundary)).any()) or not glove.any()
            rec.update(valid=True,
                       quality="partial_visible" if is_partial else "full_visible_candidate",
                       identity_reason=chosen["reason"], chosen_candidate=chosen["candidate"],
                       visible_boundary_pixels=int(visible_boundary.sum()),
                       uncertainty_note="SAM2, shape and continuity gates are not independent identity or pose accuracy")
            prefix = f"{i:05d}-eye{eye}"
            rec["mask_path"] = save_mask(prefix + "-cup.png", cup)
            rec["raw_selected_candidate_path"] = save_mask(
                prefix + "-sam2-raw.png", masks[chosen["candidate"]])
            rec["unknown_cut_boundary_path"] = save_mask(prefix + "-unknown-cut.png", cut_boundary)
            rec["marker_exclusion_path"] = save_mask(prefix + "-markers.png", marker_mask)
            rec["visible_boundary_path"] = save_mask(prefix + "-visible-boundary.png", visible_boundary)
            if glove.any():
                rec["occluder_path"] = save_mask(prefix + "-occluder.png", glove)
            states[eye] = {"image": image, "mask": cup,
                           "hand_centers": {m["id"]: m["center"] for m in markers if m["id"] in (1, 2)}}
            rec["wall_seconds"] = time.monotonic() - eye_started
        frames.append(frame)
        if progress:
            progress({"stage": "generic_cup_observations", "completed": i + 1,
                      "total": len(rows), "sam2_calls": calls["sam2_image_embeddings"]})
    result = {"frames": frames, "provenance": {
        "schema": "generic-cup-observations-v1", "calls": calls,
        "wall_seconds": time.monotonic() - started, "mask_bytes": written,
        "fixed_geometry": geometry, "scale_optimized": False,
        "backend": getattr(backend, "provenance", {"backend": "injected_resident_backend"}),
        "config": {k: cfg[k] for k in DEFAULTS},
        "manual_frame_prompts_used": False, "old_object_poses_read": False,
        "source_masks_are_proposals": True, "unknown_is_not_background": True,
        "qualification": "Automatic image candidates; not calibrated identity, pose or anatomy",
        "source_module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}}
    encoded = json.dumps(result, indent=2, allow_nan=False).encode("utf8")
    if written + len(encoded) > cfg["max_output_bytes"]:
        raise RuntimeError("Observation receipt exceeds output byte cap")
    receipt_path.write_bytes(encoded)
    return result
