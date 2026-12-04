"""One-initialization SAM2 video-memory observations for complete recordings.

No model, filesystem, GPU or environment action occurs on import. The only
target-selection input is ``config.initial_target``. Per-frame old object poses
and segmentation corrections are never read. Empty propagation stays unknown.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path
import hashlib
import json
import os
import shutil
import sys
import time

import cv2
import numpy as np

import generic_cup_observations as image_observer


DEFAULTS = {
    **image_observer.DEFAULTS,
    "device": "cuda",
    "gpu_memory_fraction": .16,
    "min_gpu_free_bytes": 3 * 1024**3,
    "reverse_from_anchor": True,
    "glove_mode": "sam2",
    "wall_cap_seconds": 1200.0,
    "max_output_bytes": 9_000_000,
    # Finite per-job total, including both eyes even after transient copies
    # are removed.  Long captured clips can require more than 96 MiB: e.g.
    # sync-4 has 387 frame pairs totalling about 122 MiB.  The separate 10-GiB
    # free-disk floor and per-copy checks remain enforced.
    "max_source_copy_bytes": 256 * 1024**2,
    "min_free_disk_bytes": 10 * 1024**3,
}


def _root(config):
    return Path(config.get("project_root", Path(__file__).resolve().parents[4]))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _detector():
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(
        cv2.aruco.DICT_APRILTAG_36h11), cv2.aruco.DetectorParameters())


class _SharedImageBackend:
    """Image seed/glove inference sharing the video predictor's exact weights."""
    def __init__(self, video):
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.video = video
        self.predictor = SAM2ImagePredictor(video.predictor)

    def set_image(self, image):
        with self.video.torch.inference_mode():
            self.predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    def predict(self, points, labels, box=None):
        with self.video.torch.inference_mode():
            masks, scores, _ = self.predictor.predict(
                point_coords=np.asarray(points, np.float32),
                point_labels=np.asarray(labels, np.int32),
                box=None if box is None else np.asarray(box, np.float32),
                multimask_output=True)
        return np.asarray(masks, bool), np.asarray(scores, float)


class _OfficialVideoBackend:
    def __init__(self, root, cfg):
        vendor = root / "outputs/retarget-cup-motion-20261018/vendor"
        provenance = json.loads((vendor / "sam2-source.json").read_text(encoding="utf8"))
        checkpoint = vendor / "sam2.1_hiera_tiny.pt"
        if _sha(checkpoint) != provenance["checkpoint_sha256"]:
            raise ValueError("Pinned local SAM2 checkpoint hash mismatch")
        for directory in (vendor / "python", vendor / "sam2-source"):
            if str(directory) not in sys.path:
                sys.path.insert(0, str(directory))
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        import torch
        from sam2.build_sam import build_sam2_video_predictor
        scripts=str(root/'scripts')
        if scripts not in sys.path:
            sys.path.insert(0,scripts)
        from gpu_inference_policy import require_torch_gpu, reject_cpu_inference
        if not str(cfg['device']).startswith('cuda'):
            reject_cpu_inference()
        torch.set_num_threads(int(cfg["cpu_threads"]))
        if str(cfg["device"]).startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError("Requested CUDA backend unavailable; no silent fallback")
            if torch.cuda.mem_get_info(0)[0] < int(cfg["min_gpu_free_bytes"]):
                raise RuntimeError("CUDA free memory is below the measured observer requirement")
            torch.cuda.set_per_process_memory_fraction(float(cfg["gpu_memory_fraction"]), 0)
        self.torch = torch
        self.predictor = build_sam2_video_predictor(
            "configs/sam2.1/sam2.1_hiera_t.yaml", str(checkpoint),
            device=cfg["device"], apply_postprocessing=False, vos_optimized=False).float()
        if next(self.predictor.parameters()).dtype != torch.float32:
            raise ValueError("Video observer requires the validated float32 configuration")
        placement=require_torch_gpu(torch,self.predictor)
        self.image_backend = _SharedImageBackend(self)
        self.provenance = {"backend": "official_pinned_SAM2_video_memory",
                           "upstream": provenance, "device": cfg["device"],
                           "dtype": "float32", "autocast": False,
                           "gpu_memory_fraction": cfg["gpu_memory_fraction"],
                           "offload_video_to_cpu": True, "offload_state_to_cpu": True,
                           "async_loading_frames": False, "image_weights_shared": True,
                           "actual_parameter_placement":placement,"GPU_encoder_input_checks":0}
        def verify_encoder_input(module,args):
            require_torch_gpu(torch,tensors=args)
            self.provenance['GPU_encoder_input_checks']+=1
            self.provenance['last_encoder_input_device']=str(args[0].device)
        self.predictor.image_encoder.register_forward_pre_hook(verify_encoder_input)

    def propagate(self, sequence_dir, anchor_index, mask, *, reverse=False, check=None):
        with self.torch.inference_mode():
            state = self.predictor.init_state(
                str(sequence_dir), offload_video_to_cpu=True,
                offload_state_to_cpu=True, async_loading_frames=False)
            self.predictor.add_new_mask(state, frame_idx=anchor_index, obj_id=1, mask=mask)
            for backwards in ([False, True] if reverse and anchor_index > 0 else [False]):
                for index, _, logits in self.predictor.propagate_in_video(
                        state, start_frame_idx=anchor_index, reverse=backwards):
                    if check:
                        check()
                    if backwards and index == anchor_index:
                        continue
                    # No new prompt, fallback white-object search or mask filling.
                    yield int(index), (logits[0, 0] > 0).cpu().numpy().astype(bool)
            del state


def build_target_seed(image_bgr, proposal_mask, fixed_geometry, *,
                      positive_points=None, negative_points=None, box=None,
                      backend=None, config=None):
    """Single-image preview/initialization; returns a mask array plus provenance.

    Points and optional box use the raw source image pixel grid. A user-selected
    target is not a reviewed mask or 3D ground truth. No seed is written here.
    ``backend`` follows set_image(BGR), predict(points, labels, box=None).
    """
    cfg = {**DEFAULTS, **(config or {})}
    image = np.asarray(image_bgr)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Seed image must be a BGR HxWx3 array")
    known, markers = image_observer._markers(image, _detector())
    explicit = positive_points is not None and len(positive_points) > 0
    if explicit:
        positives = np.asarray(positive_points, float).reshape(-1, 2)
        negatives = np.asarray([] if negative_points is None else negative_points,
                               float).reshape(-1, 2)
        for points in (positives, negatives):
            if not np.isfinite(points).all() or (points < 0).any() or (
                    points >= np.array([image.shape[1], image.shape[0]])).any():
                raise ValueError("Raw seed points lie outside the source image")
        # SAM accepts subpixel prompts, while the shared source gates sample
        # pixel arrays. Use one documented nearest-pixel convention for both.
        limit = np.array([image.shape[1] - 1, image.shape[0] - 1])
        positives = np.clip(np.rint(positives), 0, limit).astype(int)
        negatives = np.clip(np.rint(negatives), 0, limit).astype(int)
        if box is not None:
            box_array = np.asarray(box, float)
            if (box_array.shape != (4,) or not np.isfinite(box_array).all()
                    or (box_array[:2] < 0).any()
                    or (box_array[2:] >= np.array([image.shape[1], image.shape[0]])).any()
                    or (box_array[2:] <= box_array[:2]).any()):
                raise ValueError("Raw seed box is outside the source image")
            box = box_array.tolist()
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        prompts = {"positive": positives.tolist(), "negative": negatives.tolist(),
                   "box": box, "white": (hsv[:, :, 1] < cfg["white_max_saturation"]) &
                   (hsv[:, :, 2] > cfg["white_min_value"]),
                   "anchor": np.ones(image.shape[:2], bool)}
    else:
        proposal = np.zeros(image.shape[:2], bool) if proposal_mask is None else np.asarray(proposal_mask) > 0
        if proposal.shape != image.shape[:2]:
            proposal = cv2.resize(proposal.astype(np.uint8), (image.shape[1], image.shape[0]),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
        prompts, reason = image_observer._automatic_prompts(
            image, proposal, None, known, markers, cfg)
        if prompts is None:
            return {"valid": False, "mask": None, "identity_reason": reason,
                    "status": "needs_target_seed", "manual_reviewed": False}
    if backend is None:
        backend = _OfficialVideoBackend(_root(cfg), cfg).image_backend
    backend.set_image(image)
    masks, scores = backend.predict(
        prompts["positive"] + prompts["negative"],
        [1] * len(prompts["positive"]) + [0] * len(prompts["negative"]), box=prompts["box"])
    candidates = []
    for j, (mask, score) in enumerate(zip(masks, scores)):
        valid, reason, metrics = image_observer._score_cup(
            mask, score, prompts, known, fixed_geometry, cfg)
        texture_bad, texture = image_observer._black_white_pattern(image, mask)
        if texture_bad:
            valid, reason = False, "undecoded_black_white_plate_pattern"
        candidates.append({"candidate": j, "valid": valid, "reason": reason,
                           **metrics, "source_texture": texture})
    eligible = [r for r in candidates if r["valid"]]
    if not eligible:
        return {"valid": False, "mask": None, "status": "needs_target_seed",
                "identity_reason": "seed_segmentation_failed_source_gates",
                "candidates": candidates, "manual_reviewed": False}
    selected = max(eligible, key=lambda r: r["sam_score"])
    mask = masks[selected["candidate"]].astype(bool) & ~known
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = max(contours, key=cv2.contourArea).reshape(-1, 2) if contours else np.empty((0, 2), int)
    outline = outline[::max(1, len(outline) // 100)]
    return {"valid": True, "mask": mask, "status": "target_seed_candidate",
            "positive": prompts["positive"], "negative": prompts["negative"],
            "box": prompts["box"], "outline_raw_px": outline.tolist(),
            "candidate": selected["candidate"], "candidates": candidates,
            "mask_origin": "user_point_image_SAM2" if explicit else "first_visible_proposal_image_SAM2",
            "user_target_selected": explicit, "manual_reviewed": False,
            "identity_reason": "user_selected_target" if explicit else "default_target_candidate",
            "qualification": "Target initialization only; mask and metric pose are not ground truth"}


def build_default_seed(image_bgr, proposal_mask, fixed_geometry, *, backend=None, config=None):
    return build_target_seed(image_bgr, proposal_mask, fixed_geometry,
                             backend=backend, config=config)


def _normalize_initial_target(config, rows):
    if "seeds" in config:
        raise ValueError("Use the single config.initial_target contract; seeds is unsupported")
    target = config.get("initial_target")
    if target is None:
        return None
    if not isinstance(target, dict):
        raise ValueError("initial_target must be a source-bound object")
    if target.get("source") not in ("user_click", "default_proposal"):
        raise ValueError("initial_target.source must identify user_click or default_proposal")
    requested_anchor = target.get("anchor_index", 0)
    if isinstance(requested_anchor, bool) or not isinstance(requested_anchor, int):
        raise ValueError("Target anchor index must be an integer")
    anchor = requested_anchor
    resolution = "index"
    if target.get("source_device_ns") is not None:
        if isinstance(target["source_device_ns"], bool):
            raise ValueError("Target source device timestamp must be an integer")
        try:
            timestamp = int(target["source_device_ns"])
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("Target source device timestamp must be an integer") from exc
        if isinstance(target["source_device_ns"], float) and target["source_device_ns"] != timestamp:
            raise ValueError("Target source device timestamp must be an integer")
        matches = [i for i, row in enumerate(rows)
                   if row.get("source_paths") and int(Path(row["source_paths"][0]).stem) == timestamp]
        if len(matches) != 1:
            raise ValueError("Target source device frame is absent or duplicated in this recording")
        anchor, resolution = matches[0], "source_device_ns"
    elif "anchor_time_s" in target:
        clock = float(target["anchor_time_s"])
        matches = [i for i, row in enumerate(rows)
                   if np.isfinite(clock) and abs(float(row["time_s"]) - clock) <= 1e-6]
        if len(matches) != 1:
            raise ValueError("Target source time is absent or duplicated in this recording")
        anchor, resolution = matches[0], "source_time"
    if not 0 <= anchor < len(rows):
        raise ValueError("Target anchor is outside the requested recording")
    if "anchor_time_s" in target:
        clock = float(target["anchor_time_s"])
        if not np.isfinite(clock) or abs(clock - float(rows[anchor]["time_s"])) > 1e-6:
            raise ValueError("Target anchor source clock does not match the recording")
    eyes = target.get("eyes", {})
    if not isinstance(eyes, dict) or any(key not in ("0", "1") or not isinstance(value, dict)
                                         for key, value in eyes.items()):
        raise ValueError("Target eyes must contain source-bound eye 0/1 objects")
    if target["source"] == "user_click" and not eyes:
        raise ValueError("User target selection has no source eye seed")
    if target["source"] == "user_click" and any(
            not spec.get("positive") and not spec.get("mask_path") for spec in eyes.values()):
        raise ValueError("User target eyes require a clicked point or source-bound mask")
    return {**target, "anchor_index": anchor, "eyes": eyes,
            "requested_anchor_index": requested_anchor, "anchor_resolved_by": resolution}


def build_observations(rows, evidence, fixed_geometry, output_dir, *,
                       progress=None, check=None, config=None):
    """Whole-sequence temporal masks, same observation contract as image baseline.

    config.initial_target = {anchor_index, eyes:{'0':{positive,negative,box?,
    source_image?,source_sha256?,mask_path?},'1':...}, source, anchor_time_s?}.
    With an explicit user target, an unseeded eye remains unknown. Reverse
    propagation is offline and every earlier row declares future initialization.
    The caller may inject ``video_backend`` and ``image_backend`` for reuse/tests.
    """
    cfg = {**DEFAULTS, **(config or {})}
    root, dest = _root(cfg), Path(output_dir)
    if not _data_root.within(dest.resolve(), root.resolve()):
        raise ValueError("Video output must stay inside the project workspace")
    if (dest / "observations.json").exists():
        raise FileExistsError("Preserve existing video-memory evidence")
    if shutil.disk_usage(root).free < cfg["min_free_disk_bytes"]:
        raise RuntimeError("Disk free space below the declared operational floor")
    initial = _normalize_initial_target(cfg, rows)
    for key in ("height_m", "rim_diameter_m", "bottom_diameter_m"):
        if not np.isfinite(fixed_geometry[key]) or fixed_geometry[key] <= 0:
            raise ValueError("Fixed object dimensions must be positive and finite")
    dest.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    backend = cfg.get("video_backend")
    image_backend = cfg.get("image_backend")
    detector = _detector()
    frames, source_paths = [], [[], []]
    calls = {"target_seed_images": 0, "video_initializations": 0,
             "video_masks": 0, "glove_image_embeddings": 0, "glove_decodes": 0}
    written, source_copy_bytes = 0, 0
    seed_receipts = {}
    source_sequences = {}

    def bounded():
        if check:
            check()
        if time.monotonic() - started > cfg["wall_cap_seconds"]:
            raise TimeoutError("Video observation wall-time cap exceeded")

    def save(name, mask):
        nonlocal written
        path = dest / name
        if path.exists():
            raise FileExistsError(str(path))
        ok, data = cv2.imencode(".png", np.asarray(mask, np.uint8) * 255,
                                [cv2.IMWRITE_PNG_COMPRESSION, 9])
        if not ok or written + data.nbytes > cfg["max_output_bytes"]:
            raise RuntimeError("Video observation output cap/encoding failure")
        path.write_bytes(data.tobytes())
        written += data.nbytes
        return str(path)

    def ensure_backend():
        nonlocal backend, image_backend
        if backend is None:
            backend = _OfficialVideoBackend(root, cfg)
        if image_backend is None:
            image_backend = backend.image_backend

    def save_json(name, value):
        nonlocal written
        encoded = json.dumps(value, indent=2, allow_nan=False).encode("utf8")
        if written + len(encoded) > cfg["max_output_bytes"]:
            raise RuntimeError("Video source manifest exceeds its output cap")
        path = dest / name
        path.write_bytes(encoded)
        written += len(encoded)
        return path

    for i, row in enumerate(rows):
        frame = {"index": i, "time_s": float(row["time_s"]), "eyes": []}
        devices = [int(Path(p).stem) for p in row["source_paths"][:2]]
        gap = abs(devices[0] - devices[1]) / 1e6 if len(devices) == 2 else None
        for eye, raw in enumerate(row["source_paths"][:2]):
            path = image_observer._resolve(root, raw)
            if not _data_root.within(path.resolve(), root.resolve()):
                raise ValueError("Video source is outside the project workspace")
            exists = path.is_file()
            frame["eyes"].append({"eye": eye, "source_image": str(path),
                "device_ns": devices[eye], "device_gap_ms": gap,
                "host_time_s": float(row.get("camera_times_s", [row["time_s"]] * 2)[eye]),
                "mask_path": None, "occluder_path": None, "known_background_path": None,
                "marker_exclusion_path": None, "valid": False, "quality": "unknown",
                "identity_reason": "not_initialized" if exists else "missing_source_image",
                "mask_origin": "single_seed_official_SAM2_video_memory",
                "manual_reviewed": False, "coordinate_space": "source_image_pixels",
                "uses_future_initialization": False, "scale_optimized": False})
            if exists:
                source_paths[eye].append((i, path))
        frames.append(frame)

    for eye in (0, 1):
        bounded()
        available = source_paths[eye]
        if not available:
            continue
        seed_spec = None if initial is None else initial["eyes"].get(str(eye))
        if initial and initial["source"] == "user_click" and seed_spec is None:
            for i, _ in available:
                frames[i]["eyes"][eye]["identity_reason"] = "eye_has_no_user_target_seed"
            continue
        candidate_indices = [initial["anchor_index"]] if initial else [i for i, _ in available]
        seed = None
        for anchor in candidate_indices:
            rec = next((record for record in frames[anchor]["eyes"]
                        if record["eye"] == eye), None)
            if rec is None or not _data_root.resolve(rec["source_image"]).is_file():
                continue
            if eye == 1 and (rec["device_gap_ms"] is None or rec["device_gap_ms"] > cfg["stereo_max_gap_ms"]):
                continue
            image = cv2.imread(rec["source_image"])
            if image is None:
                continue
            names = rows[anchor].get("source_masks", [])
            proposal = cv2.imread(str(image_observer._resolve(root, names[eye])), 0) if eye < len(names) and names[eye] else None
            if initial is None and (proposal is None or np.count_nonzero(proposal) < cfg["min_cup_pixels"]):
                continue
            spec = seed_spec or {}
            source_hash = _sha(rec["source_image"])
            selection_image = None
            selection_hash = None
            if spec.get("source_image"):
                bound_image = image_observer._resolve(root, spec["source_image"]).resolve()
                if not _data_root.within(bound_image, root.resolve()) or not bound_image.is_file():
                    raise ValueError("Target seed source image does not match its recording anchor")
                selection_image, selection_hash = str(bound_image), _sha(bound_image)
                if spec.get("source_identity") == "same_exposure_recorded_preview":
                    # A displayed downsampled frame and the prepared raw image
                    # need not have identical bytes. Bind both files, the exact
                    # exposure/time and the shared analysis pixel grid instead.
                    stamp = spec.get("source_device_ns", initial.get("source_device_ns") if eye == 0 else None)
                    clock = spec.get("source_time_s", initial.get("anchor_time_s"))
                    if (stamp is None or int(stamp) != rec["device_ns"] or clock is None
                            or not np.isfinite(float(clock))
                            or abs(float(clock) - float(rows[anchor]["time_s"])) > 1e-6
                            or spec.get("seed_coordinate_grid", initial.get("seed_coordinate_grid"))
                            != [image.shape[1], image.shape[0]]
                            or spec.get("source_sha256") != selection_hash):
                        raise ValueError("Recorded preview seed lacks a matching exposure, clock, hash or pixel grid")
                    preview = cv2.imread(str(bound_image))
                    if preview is None or (spec.get("source_image_size") is not None
                            and spec["source_image_size"] != [preview.shape[1], preview.shape[0]]):
                        raise ValueError("Recorded preview seed image dimensions differ")
                elif selection_hash != source_hash:
                    raise ValueError("Target seed source image does not match its recording anchor")
            if (spec.get("source_sha256") and spec["source_sha256"] != source_hash
                    and spec.get("source_identity") != "same_exposure_recorded_preview"):
                raise ValueError("Target seed source hash mismatch")
            if initial and initial.get("source_device_ns") is not None and eye == 0 and int(initial["source_device_ns"]) != rec["device_ns"]:
                raise ValueError("Target seed device timestamp mismatch")
            if spec.get("mask_path"):
                # Only an explicitly source-bound initialization mask is accepted.
                if not spec.get("source_image") or not spec.get("source_sha256"):
                    raise ValueError("Seed mask requires its source image and hash")
                mask = cv2.imread(str(image_observer._resolve(root, spec["mask_path"])), 0)
                if mask is None or mask.shape != image.shape[:2] or not mask.any():
                    raise ValueError("Seed mask is absent, empty or in a different pixel grid")
                seed = {"valid": True, "mask": mask > 0, "mask_origin": "source_bound_initial_mask",
                        "manual_reviewed": bool(spec.get("manual_reviewed", False))}
            else:
                ensure_backend()
                seed = build_target_seed(image, proposal, fixed_geometry,
                    positive_points=spec.get("positive"), negative_points=spec.get("negative"),
                    box=spec.get("box"), backend=image_backend, config=cfg)
                calls["target_seed_images"] += 1
            if seed.get("valid"):
                seed_path = save(f"eye{eye}-initial-target.png", seed["mask"])
                seed_receipts[str(eye)] = {k: v for k, v in seed.items() if k != "mask"}
                seed_receipts[str(eye)].update(anchor_index=anchor, time_s=float(rows[anchor]["time_s"]),
                    source_image=rec["source_image"], source_sha256=source_hash,
                    selection_source_image=selection_image, selection_source_sha256=selection_hash,
                    selection_source_identity=spec.get("source_identity", "same_image_bytes"),
                    seed_coordinate_grid=[image.shape[1], image.shape[0]],
                    mask_path=seed_path, mask_sha256=_sha(seed_path),
                    initial_target_source=initial["source"] if initial else "default_proposal")
                if progress:
                    progress({"stage": "target_initialization", "targetPreview": {
                        "eye": eye, "anchor_index": anchor, "time_s": rows[anchor]["time_s"],
                        "source_image": rec["source_image"], "mask_path": seed_path,
                        "outline_raw_px": seed.get("outline_raw_px", []),
                        "source": initial["source"] if initial else "default_proposal"}})
            # Exactly the first eligible visible proposal, not repeated identity guesses.
            break
        if seed is None or not seed.get("valid"):
            for i, _ in available:
                frames[i]["eyes"][eye]["identity_reason"] = "needs_target_seed"
            continue
        # Check the complete next sequence before producing any numbered
        # copies.  This avoids running an expensive eye's propagation and
        # then failing partway through the other eye's copy operation.
        planned_bytes = sum(path.stat().st_size for _, path in available)
        if source_copy_bytes + planned_bytes > cfg["max_source_copy_bytes"]:
            raise RuntimeError(
                "Numbered video source copies exceed their byte cap "
                f"(cumulative {source_copy_bytes + planned_bytes} bytes; "
                f"cap {cfg['max_source_copy_bytes']} bytes)")
        if shutil.disk_usage(root).free - planned_bytes < cfg["min_free_disk_bytes"]:
            raise RuntimeError("Numbered video source sequence would exceed the disk floor")
        ensure_backend()
        sequence = dest / f"eye{eye}-source-sequence"
        sequence.mkdir(exist_ok=False)
        local_to_source = []
        source_manifest = []
        copies = []
        for local, (i, path) in enumerate(available):
            bounded()
            # The official video loader requires numbered JPEG filenames.
            # Byte-identical owned copies avoid unsupported Windows hardlinks;
            # their real disk use is separate from newly generated mask bytes.
            size = path.stat().st_size
            if source_copy_bytes + size > cfg["max_source_copy_bytes"]:
                raise RuntimeError("Numbered video source copies exceed their byte cap")
            if shutil.disk_usage(root).free - size < cfg["min_free_disk_bytes"]:
                raise RuntimeError("Numbered video source copy would exceed the disk floor")
            copy = sequence / f"{local:06d}.jpg"
            original_hash = _sha(path)
            shutil.copyfile(path, copy)
            if copy.stat().st_size != size or _sha(copy) != original_hash:
                raise RuntimeError("Numbered source copy differs from the original image")
            source_copy_bytes += size
            copies.append(copy)
            source_manifest.append(dict(local_index=local, source_index=i,
                source_image=str(path), source_sha256=original_hash,
                sequence_filename=copy.name, bytes=size))
            local_to_source.append(i)
        manifest_path = save_json(f"eye{eye}-source-manifest.json", source_manifest)
        source_sequences[str(eye)] = dict(manifest_path=str(manifest_path),
            manifest_sha256=_sha(manifest_path), images=len(source_manifest),
            copied_bytes=sum(record["bytes"] for record in source_manifest),
            generated_copies_removed=False)
        anchor_local = local_to_source.index(anchor)
        calls["video_initializations"] += 1
        for local, memory_mask in backend.propagate(sequence, anchor_local, seed["mask"],
                reverse=bool(cfg["reverse_from_anchor"]), check=bounded):
            bounded()
            i = local_to_source[int(local)]
            rec = frames[i]["eyes"][eye]
            rec["anchor_index"] = anchor
            rec["uses_future_initialization"] = bool(i < anchor)
            rec["temporal_direction"] = "reverse_offline" if i < anchor else "forward_from_anchor"
            calls["video_masks"] += 1
            if progress:
                progress({"stage": "target_video_memory", "eye": eye, "index": i,
                          "completed_masks": calls["video_masks"], "total_source_frames": len(rows)})
            if eye == 1 and (rec["device_gap_ms"] is None or rec["device_gap_ms"] > cfg["stereo_max_gap_ms"]):
                rec["identity_reason"] = "device_pair_gap_exceeds_gate"
                continue
            image = cv2.imread(rec["source_image"])
            mask = np.asarray(memory_mask, bool)
            if image is None or mask.shape != image.shape[:2]:
                rec["identity_reason"] = "missing_image_or_memory_pixel_grid_mismatch"
                continue
            rec["source_sha256"] = _sha(rec["source_image"])
            rec["memory_pixels"] = int(mask.sum())
            if mask.sum() < cfg["min_cup_pixels"]:
                rec["identity_reason"] = "empty_or_insufficient_memory_mask_no_reidentification"
                continue
            known, markers = image_observer._markers(image, detector)
            pattern, texture = image_observer._black_white_pattern(image, mask)
            overlap = float((mask & known).sum() / max(1, mask.sum()))
            rec.update(source_texture=texture, marker_fraction=overlap,
                       current_marker_ids=[r["id"] for r in markers])
            if pattern or overlap > cfg["max_marker_overlap_fraction"]:
                rec.update(quality="identity_rejected", identity_reason=
                    "undecoded_black_white_plate_pattern" if pattern else "decoded_marker_identity_contradiction")
                continue
            # Current color supports visibility, but never changes target identity.
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            white = mask & (hsv[:, :, 1] < cfg["white_max_saturation"]) & (hsv[:, :, 2] > cfg["white_min_value"])
            distance = cv2.distanceTransform(white.astype(np.uint8), cv2.DIST_L2, 3)
            y, x = np.unravel_index(int(np.argmax(distance)), distance.shape)
            if distance[y, x] < cfg["min_seed_radius_px"]:
                rec["identity_reason"] = "memory_mask_without_current_visible_body_support"
                continue
            cup, cut, separation, reason = image_observer._isolate_thick_body(mask, [x, y], distance[y, x])
            rec["body_separation"] = separation
            if reason:
                rec.update(quality="identity_rejected", identity_reason=reason)
                continue
            glove = np.zeros(mask.shape, bool)
            gp = image_observer._glove_prompt(image, [int(x), int(y)], cup, markers)
            if cfg["glove_mode"] == "sam2" and gp is not None:
                image_backend.set_image(image)
                calls["glove_image_embeddings"] += 1
                gm, gs = image_backend.predict(gp["positive"] + gp["negative"], [1, 1, 0])
                calls["glove_decodes"] += 1
                eligible = [j for j, (m, s) in enumerate(zip(gm, gs))
                    if all(m[int(round(py)), int(round(px))] for px, py in gp["positive"])
                    and all(not m[int(round(py)), int(round(px))] for px, py in gp["negative"])
                    and 100 < m.sum() < m.size * .35 and s >= cfg["min_sam_score"]]
                if eligible:
                    glove = gm[max(eligible, key=lambda j: float(gs[j]))].astype(bool) & ~cup
            boundary = cup & ~cv2.erode(cup.astype(np.uint8), image_observer._disk(1)).astype(bool)
            hidden = cv2.dilate((known | glove).astype(np.uint8), image_observer._disk(3)).astype(bool)
            visible = boundary & ~hidden & ~cut
            prefix = f"{i:05d}-eye{eye}"
            rec.update(valid=True, quality="partial_visible" if (boundary & (hidden | cut)).any() or not glove.any() else "full_visible_candidate",
                identity_reason="initialized_target_video_memory_current_pixels_candidate",
                mask_path=save(prefix + "-cup.png", cup),
                raw_selected_candidate_path=save(prefix + "-memory.png", mask),
                marker_exclusion_path=save(prefix + "-markers.png", known),
                visible_boundary_path=save(prefix + "-visible-boundary.png", visible),
                unknown_cut_boundary_path=save(prefix + "-unknown-cut.png", cut),
                occluder_path=save(prefix + "-occluder.png", glove) if glove.any() else None,
                visible_boundary_pixels=int(visible.sum()),
                occluder_qualification="current_image_SAM2_hand_candidate" if glove.any() else "unknown",
                fixed_geometry=fixed_geometry)
        # Only the exact files created above are removable. Originals are
        # independent immutable inputs and the manifest keeps their hashes.
        resolved_sequence = sequence.resolve()
        if not _data_root.within(resolved_sequence, dest.resolve()) or sequence.is_symlink():
            raise ValueError("Generated source sequence escaped this run output")
        for copy in copies:
            if copy.is_symlink() or copy.resolve().parent != resolved_sequence:
                raise ValueError("Generated source copy escaped its sequence directory")
            copy.unlink()
        sequence.rmdir()
        source_sequences[str(eye)]["generated_copies_removed"] = True
        for i, _ in available:
            rec = frames[i]["eyes"][eye]
            if rec["identity_reason"] == "not_initialized":
                rec["identity_reason"] = "before_target_initialization" if i < anchor else "not_returned_by_video_memory"
    result = {"frames": frames, "provenance": {
        "schema": "generic-single-target-video-memory-v1", "calls": calls,
        "wall_seconds": time.monotonic() - started, "seeds": seed_receipts,
        "initial_target": initial, "reverse_from_anchor": cfg["reverse_from_anchor"],
        "future_initialization_explicit_per_frame": True, "post_initialization_target_prompts": 0,
        "empty_mask_policy": "unknown_no_alternative_white_object_search",
        "old_object_poses_read": False, "source_sdk_modified": False,
        "fixed_geometry": fixed_geometry, "scale_optimized": False,
        "unknown_is_not_background": True, "new_mask_bytes": written,
        "source_hardlink_logical_bytes": 0, "source_bytes_copied": source_copy_bytes,
        "source_copy_byte_cap": cfg["max_source_copy_bytes"],
        "source_sequences": source_sequences,
        "sequence_source_policy": "byte_identical_numbered_local_copies_no_reencoding",
        "original_source_images_modified": False,
        "backend": getattr(backend, "provenance", {"backend": "injected_test_or_resident"}),
        "source_module_sha256": _sha(__file__),
        "qualification": "User/default initialized pixel identity, not object pose/contact/force truth"}}
    # Record every raw mask before later appearance filtering or visual
    # recovery can replace individual eye observations.  The observations
    # receipt itself is bound by the producer manifest.
    mask_hashes={}
    for frame in frames:
        for eye in frame['eyes']:
            for key in ('mask_path','occluder_path','marker_exclusion_path','known_background_path','visible_boundary_path','unknown_cut_boundary_path','raw_selected_candidate_path'):
                if eye.get(key):
                    p=Path(eye[key]).resolve(strict=True)
                    mask_hashes[str(p)]=_sha(p)
    result['provenance']['raw_mask_sha256']=mask_hashes
    encoded = json.dumps(result, indent=2, allow_nan=False).encode("utf8")
    if written + len(encoded) > cfg["max_output_bytes"]:
        raise RuntimeError("Video observation receipt exceeds output cap")
    (dest / "observations.json").write_bytes(encoded)
    return result
