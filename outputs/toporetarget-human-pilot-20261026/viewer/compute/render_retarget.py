"""Reusable CAM0 renderer for saved retarget results.

Importing this module does no file I/O, runtime setup, solving, or rendering.
All paths and source camera transforms are supplied by the caller. Source images
must already be CAM0 virtual120 views at 960x540; raw fisheye is not accepted.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path


def render_retarget_frames(clip_id, source_rows, diagnostics_by_arm, output_dir,
                           frame_indices=None, progress_callback=None):
    """Render saved kinematic poses and return a classic-JS-compatible payload.

    source_rows is an ordered list of dicts containing index, time_s,
    camera_image_path, R_cam0_from_reference (3x3), and
    t_cam0_from_reference_m (3). Optional supportLines2d contains polylines in
    the same 960x540 camera. Each row describes one actual source camera frame.

    diagnostics_by_arm maps an arm ID (e.g. robot_direction) to a dict with:
      diagnostics: NPZ path or in-memory array mapping;
      hand_config_path: existing HandSpec JSON;
      object_mesh_paths: existing object mesh paths, in object_pose_w order.
    A diagnostics list is also accepted for disjoint runs. Required arrays:
    qpos_solver, input_wrist_pose_w, object_pose_w, link_pos_w, tips_world,
    reference_qpos. source_frame_indices binds compact rows to source rows;
    it can be omitted only for a full result in exact source_rows order.
    source_times_s is checked if present. No gaps are filled or interpolated.

    frame_indices optionally selects source indices without renumbering them.
    progress_callback receives a dict after each completed source frame.
    Returned backgroundUrl values are relative to output_dir. Point projection
    coordinates use 960x540; mesh images are 560x315 with identical aspect/FOV.
    The caller owns time/resource caps, source qualification, and publication.
    """
    import os
    import re
    import sys
    import time
    from urllib.parse import quote

    started = time.perf_counter()
    project = Path(__file__).resolve().parents[4]
    dependency_root = project / "src/downloads/toporetarget-039c540"
    packages = _data_root.data_dir(project) / "outputs/toporetarget-pilot-20261026/packages"
    for path in (packages, dependency_root):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import cv2
    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation
    from toporetarget.config import load_config
    from toporetarget.solver.hand import HandSpec
    from toporetarget.solver.materialize import FloatingSceneFK

    cv2.setNumThreads(1)
    width, height = 560, 315
    focal = width / (2 * np.tan(np.deg2rad(120) / 2))
    output_dir = Path(output_dir).resolve()
    if not _data_root.within(output_dir, _data_root.data_workspace()):
        raise ValueError("Render output must remain within the data workspace")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", str(clip_id)):
        raise ValueError("clip_id must be a simple identifier")
    source_rows = list(source_rows)
    sources = {int(row["index"]): row for row in source_rows}
    if len(sources) != len(source_rows) or any(i < 0 for i in sources):
        raise ValueError("Source indices must be distinct nonnegative integers")
    chosen = list(sources) if frame_indices is None else [int(i) for i in frame_indices]
    if len(set(chosen)) != len(chosen) or any(i not in sources for i in chosen):
        raise ValueError("Requested frame indices are duplicated or absent")
    if not diagnostics_by_arm:
        raise ValueError("At least one saved retarget arm is required")
    output_dir.mkdir(parents=True, exist_ok=True)
    scenes, arms, renderers = {}, {}, []
    max_error = 0.0
    mesh_frames = 0

    def existing_path(value):
        path = Path(value).resolve()
        if not _data_root.within(path, _data_root.data_workspace()) or not path.is_file():
            raise ValueError("Expected an existing asset in the data workspace")
        return path

    def load_arrays(value):
        if isinstance(value, (str, os.PathLike)):
            path = existing_path(value)
            with np.load(path, allow_pickle=False) as arrays:
                return {key: arrays[key].copy() for key in arrays.files}, str(path)
        return {key: np.asarray(array) for key, array in value.items()}, None

    def transform_pose(translation, quaternion, rotation, offset):
        matrix = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
        return rotation @ translation + offset, Rotation.from_matrix(rotation @ matrix).as_quat()[[3, 0, 1, 2]]

    try:
        for arm_id, spec in diagnostics_by_arm.items():
            if not re.fullmatch(r"[A-Za-z0-9_-]+", arm_id):
                raise ValueError("Arm identifiers must be simple filenames")
            hand_path = existing_path(spec["hand_config_path"])
            mesh_paths = [existing_path(path) for path in spec["object_mesh_paths"]]
            scene_key = (str(hand_path), *(str(path) for path in mesh_paths))
            if scene_key not in scenes:
                hand = HandSpec.from_config(load_config(hand_path))
                fk = FloatingSceneFK(hand, mesh_paths)
                floor = mujoco.mj_name2id(fk.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
                if floor >= 0:
                    fk.model.geom_rgba[floor, 3] = 0
                for geom in fk.object_geom_ids:
                    fk.model.geom_rgba[geom] = [.95, .95, .93, 1.]
                fk.model.vis.headlight.ambient[:] = [.45, .45, .45]
                options = mujoco.MjvOption()
                options.geomgroup[3] = 0
                renderer = mujoco.Renderer(fk.model, height=height, width=width)
                renderers.append(renderer)
                geoms = [g for g in range(fk.model.ngeom) if g != floor and fk.model.geom_group[g] != 3 and fk.model.geom_rgba[g, 3] > 0]
                tips = [mujoco.mj_name2id(fk.model, mujoco.mjtObj.mjOBJ_SITE, finger.tip_site) for finger in hand.fingers]
                if any(tip < 0 for tip in tips):
                    raise ValueError("Hand model is missing a configured fingertip site")
                scenes[scene_key] = (fk, renderer, options, geoms, tips)
            fk, _, _, _, _ = scenes[scene_key]
            # This helper exposes the verified 21 links + 5 tip-site topology.
            if len(fk.link_ids) != 21 or len(scenes[scene_key][4]) != 5:
                raise ValueError("Expected the verified Wuji 21-link and 5-tip model")
            edges = [[a, b] for finger in range(5) for a, b in zip(
                [0, 1+4*finger, 2+4*finger, 3+4*finger, 4+4*finger],
                [1+4*finger, 2+4*finger, 3+4*finger, 4+4*finger, 21+finger])]
            runs = spec["diagnostics"]
            runs = runs if isinstance(runs, (tuple, list)) else [runs]
            positions = {}
            for run_index, run in enumerate(runs):
                data, diagnostics_path = load_arrays(run)
                count = len(data["qpos_solver"])
                ids = data.get("source_frame_indices", data.get("frame_indices"))
                if ids is None:
                    if count != len(source_rows):
                        raise ValueError("Compacted diagnostics need source_frame_indices")
                    ids = list(sources)
                ids = np.asarray(ids, dtype=int)
                if ids.shape != (count,) or len(set(ids.tolist())) != count:
                    raise ValueError("Invalid saved source frame indices")
                if data["qpos_solver"].shape != (count, 26) or data["object_pose_w"].shape != (count, len(mesh_paths), 7):
                    raise ValueError("Saved qpos/object dimensions do not match the scene")
                for key in ("qpos_solver", "input_wrist_pose_w", "object_pose_w", "link_pos_w", "tips_world", "reference_qpos"):
                    if len(data[key]) != count or not np.isfinite(data[key]).all():
                        raise ValueError(f"Nonfinite or inconsistent saved data: {key}")
                lifted = FloatingSceneFK.lift_wrist_to_world(data["qpos_solver"], data["input_wrist_pose_w"])
                for j, index in enumerate(ids.tolist()):
                    if index not in sources or index in positions:
                        raise ValueError("Saved source index is absent or duplicated across runs")
                    if "source_times_s" in data and abs(float(data["source_times_s"][j])-float(sources[index]["time_s"])) > 1e-6:
                        raise ValueError("Saved time differs from the actual source frame")
                    positions[index] = (data, lifted, j, run_index, diagnostics_path)
            arms[arm_id] = (scene_key, positions, edges)

        frames = []
        for completed, index in enumerate(chosen, 1):
            source = sources[index]
            if not np.isfinite(float(source["time_s"])):
                raise ValueError("Source camera time must be finite")
            rotation = np.asarray(source["R_cam0_from_reference"], dtype=float)
            offset = np.asarray(source["t_cam0_from_reference_m"], dtype=float)
            if rotation.shape != (3, 3) or offset.shape != (3,) or not np.isfinite(rotation).all() or not np.isfinite(offset).all():
                raise ValueError("Invalid reference-to-CAM0 transform")
            if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or abs(np.linalg.det(rotation)-1) > 1e-5:
                raise ValueError("Reference-to-CAM0 rotation is not proper orthonormal")
            image_path = existing_path(source["camera_image_path"])
            image = cv2.imread(str(image_path))
            if image is None or image.shape[:2] != (540, 960):
                raise ValueError("Expected a 960x540 CAM0 virtual120 source image")
            background = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            for line in source.get("supportLines2d", []):
                for a, b in zip(line[:-1], line[1:]):
                    if a is None or b is None:
                        continue
                    a, b = np.rint(np.asarray(a)*width/960).astype(int), np.rint(np.asarray(b)*width/960).astype(int)
                    visible, a, b = cv2.clipLine((0, 0, width, height), tuple(a), tuple(b))
                    if visible:
                        cv2.line(background, a, b, (90, 170, 105), 1, cv2.LINE_AA)
            row = {"index": index, "time_s": float(source["time_s"]), "overlays": {}}
            for arm_id, (scene_key, positions, edges) in arms.items():
                if index not in positions:
                    row["overlays"][arm_id] = {"available": True, "valid": False,
                        "status": "no_saved_retarget_for_source_frame", "backgroundUrl": None,
                        "robotPoints2d": [], "robotEdges": edges, "stalePoseReused": False}
                    continue
                data, lifted, j, run_index, diagnostics_path = positions[index]
                fk, renderer, options, geom_ids, tip_ids = scenes[scene_key]
                wrist_t, wrist_q = transform_pose(lifted[0][j], lifted[1][j], rotation, offset)
                objects = data["object_pose_w"][j].astype(float).copy()
                for k, pose in enumerate(objects):
                    objects[k, :3], objects[k, 3:] = transform_pose(pose[:3], pose[3:], rotation, offset)
                fk.set_frame(wrist_t, wrist_q, lifted[2][j], objects)
                saved_points = np.vstack([data["link_pos_w"][j], data["tips_world"][j]]) @ rotation.T + offset
                actual_points = np.vstack([fk.data.xpos[fk.link_ids], fk.data.site_xpos[tip_ids]])
                error = float(np.max(np.abs(saved_points-actual_points)))
                if error > 2e-5:
                    raise ValueError(f"Rendered FK differs from saved diagnostics by {error} m")
                max_error = max(max_error, error)
                renderer.update_scene(fk.data, scene_option=options)
                for camera in renderer.scene.camera:
                    camera.pos[:] = 0
                    camera.forward[:] = [0, 0, 1]
                    camera.up[:] = [0, -1, 0]
                    camera.orthographic = 0
                    camera.frustum_center = 0
                    camera.frustum_near, camera.frustum_far = .01, 5.
                    camera.frustum_top = .01*height/(2*focal)
                    camera.frustum_bottom = -camera.frustum_top
                    camera.frustum_width = .01*width/(2*focal)
                rgb = renderer.render()
                renderer.enable_segmentation_rendering()
                segmentation = renderer.render()
                renderer.disable_segmentation_rendering()
                mask = (segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(segmentation[..., 0], geom_ids)
                composed = background.copy()
                composed[mask] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)[mask]
                target = output_dir / f"{arm_id}-{index:06d}.jpg"
                if target.exists():
                    raise FileExistsError(f"Refusing to replace a published mesh image: {target}")
                if not cv2.imwrite(str(target), composed, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                    raise OSError(f"Could not write mesh image: {target}")
                points = [np.round(p[:2]/p[2]*(focal*960/width)+[480, 270], 3).tolist()
                          if np.isfinite(p).all() and p[2] > .02 else None for p in saved_points]
                row["overlays"][arm_id] = {"available": True, "valid": True,
                    "status": "saved_retarget_rendered" if mask.any() else "saved_retarget_outside_view",
                    "backgroundUrl": quote(target.name), "backgroundSize": [width, height],
                    "backgroundKind": "saved_qpos_mesh_and_actual_object_pose_over_CAM0_virtual120",
                    "robotPoints2d": points, "robotEdges": edges, "sourceFrameIndex": index,
                    "savedResultRow": j, "savedRunId": run_index, "sourceDiagnosticsPath": diagnostics_path,
                    "jointValues": data["reference_qpos"][j].astype(float).tolist(),
                    "objectPosesReference": data["object_pose_w"][j].astype(float).tolist(),
                    "wristRotationIncrementRad": data["qpos_solver"][j, 3:6].astype(float).tolist(),
                    "renderFkDifference_m": error, "renderedPixels": int(mask.sum()), "qualifiedForPreciseRetargeting": False}
                if len(objects) == 1:
                    row["overlays"][arm_id]["objectPoseReference"] = data["object_pose_w"][j, 0].astype(float).tolist()
                mesh_frames += 1
            frames.append(row)
            if progress_callback is not None:
                progress_callback({"stage": "render", "completed": completed, "total": len(chosen),
                                   "sourceFrameIndex": index, "meshFrames": mesh_frames})
        return {"clip": str(clip_id), "frames": frames, "frameCount": len(frames),
                "frameWidth": 960, "frameHeight": 540, "meshImageSize": [width, height],
                "assetBasePath": str(output_dir), "urlsRelativeTo": "assetBasePath",
                "renderedMeshFrames": mesh_frames, "maxRenderFkDifferenceFromSaved_m": max_error,
                "wallSeconds": time.perf_counter()-started, "newSolves": 0, "physicsSteps": 0,
                "coordinateConvention": "X_cam0=R_cam0_from_reference X_reference+t; meters; quaternion wxyz",
                "qualification": "Saved kinematic replay; no physical-success or anatomical-accuracy claim"}
    finally:
        for renderer in renderers:
            renderer.close()
