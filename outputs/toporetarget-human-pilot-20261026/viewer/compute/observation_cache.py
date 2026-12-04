"""Reuse recorded segmentation only after source/target identity checks."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import hashlib
import json
from pathlib import Path

import generic_video_observations as video

PROJECT=Path(__file__).resolve().parents[4].resolve()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_recorded(path,rows,geometry,initial_target=None):
    path=Path(path).resolve(strict=True)
    if not _data_root.within(path, PROJECT):raise ValueError('Observation cache is outside the project')
    doc=json.loads(path.read_text(encoding='utf-8-sig'));meta=doc.get('provenance',{})
    if meta.get('source_module_sha256')!=digest(video.__file__):raise ValueError('Segmentation implementation changed')
    manifest_path=path.parent.parent/'manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    if manifest.get('status')!='complete':raise ValueError('Segmentation producer did not complete')
    recorded={}
    for binding in manifest.get('source_bindings',[]):
        recorded.setdefault(str(_data_root.resolve(binding['path']).resolve()),set()).add(binding['sha256'])
    def verified(p, embedded=None):
        p=Path(p).resolve(strict=True);actual=digest(p)
        if not _data_root.within(p, PROJECT) or (actual not in recorded.get(str(p),set()) and actual!=embedded):
            raise ValueError('Cached observation was changed or lacks a recorded digest')
        return actual
    verified(path)
    verified(Path(video.__file__).with_name('generic_cup_observations.py'))
    checkpoint=_data_root.data_workspace()/'outputs/retarget-cup-motion-20261018/vendor/sam2.1_hiera_tiny.pt'
    if digest(checkpoint)!=meta.get('backend',{}).get('upstream',{}).get('checkpoint_sha256'):
        raise ValueError('Segmentation checkpoint identity changed or is unknown')
    if meta.get('fixed_geometry')!=geometry or meta.get('initial_target')!=initial_target:
        raise ValueError('Cached segmentation target or dimensions differ')
    if len(doc.get('frames',[]))!=len(rows):raise ValueError('Cached segmentation frame count differs')
    bindings={str(path):digest(path)}
    rebound_images=0
    for i,(frame,row) in enumerate(zip(doc['frames'],rows)):
        if frame.get('index')!=i or abs(float(frame['time_s'])-float(row['time_s']))>1e-6:
            raise ValueError('Cached segmentation frame identity differs')
        eyes=frame.get('eyes',[])
        if len(eyes)!=2 or {e['eye'] for e in eyes}!={0,1}:raise ValueError('Cached stereo records are incomplete')
        for eye in eyes:
            source=Path(row['source_paths'][int(eye['eye'])])
            if not source.is_absolute():source=_data_root.join(PROJECT, source)
            source=source.resolve(strict=True)
            old_source=_data_root.resolve(eye['source_image']).resolve(strict=True)
            expected=eye.get('source_sha256')
            if expected is None and eye.get('valid') is False:
                # An empty mask has no encoder digest; retain it as unknown.
                expected=digest(old_source)
            if (not _data_root.within(source, PROJECT) or not _data_root.within(old_source, PROJECT) or
                    int(source.stem)!=int(eye['device_ns']) or digest(source)!=expected or digest(old_source)!=expected):
                raise ValueError('Cached segmentation source exposure differs')
            bindings[str(source)]=expected;bindings[str(old_source)]=expected
            # A re-prepared exposure can have identical bytes under a new
            # path. Publish the verified image for this preparation.
            rebound_images+=int(source!=old_source)
            eye.update(source_image=str(source),source_sha256=expected)
            for key in ('mask_path','occluder_path','marker_exclusion_path','known_background_path','visible_boundary_path','unknown_cut_boundary_path','raw_selected_candidate_path'):
                if not eye.get(key):continue
                mask=Path(eye[key]).resolve(strict=True)
                if not _data_root.within(mask, PROJECT):raise ValueError('Cached mask is outside the project')
                bindings[str(mask)]=verified(mask,meta.get('raw_mask_sha256',{}).get(str(mask)))
    meta['reused_recorded_segmentation']=dict(source=str(path),sha256=bindings[str(path)],
        source_and_target_checked=True,new_inference_calls=0,mask_pixels_are_candidate_annotations=True,
        source_images_rebound=rebound_images)
    return doc,[Path(p) for p in bindings]


def find_recorded(viewer,clip,rows,geometry,initial_target=None):
    versions=_data_root.data_dir(Path(viewer))/'computed'/clip/'versions'
    # V6 may prepare observations inside its own immutable job version.  They
    # are the same producer as a standalone V5 job, subject to exactly the
    # same target, geometry, source exposure and implementation checks.
    candidates=list(versions.glob('*/observations/observations.json'))
    candidates.extend(versions.glob('*/v6-source-*/observations/observations.json'))
    candidates.sort(key=lambda p:p.stat().st_mtime_ns,reverse=True)
    for path in candidates[:16]:
        try:return load_recorded(path,rows,geometry,initial_target)
        except (ValueError,OSError,KeyError,TypeError):continue
    return None,[]
