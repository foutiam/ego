"""Validate optional bidirectionally inferred masks against the raw source clip."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path
import json
from v7_source_inputs import digest,own_path


def bind_repairs(src,manifest_path):
    path=own_path(manifest_path);manifest=json.loads(path.read_text(encoding='utf8'))
    if (manifest.get('schema')!='v7-temporal-mask-repair-v1' or manifest.get('status')!='complete' or manifest.get('clip')!=src.clip or
            manifest.get('samplingIdentitySha256')!=src.sampling_identity or
            manifest.get('sourceIndexSha256')!=digest(src.index_path)):
        raise ValueError('Temporal mask repair belongs to another recording or clock')
    if manifest.get('old_object_pose_inputs') is not False:
        raise ValueError('Temporal mask repair is not independent of old object poses')
    hashes=manifest.get('codeHashes')
    if not isinstance(hashes,dict) or 'v7_temporal_mask_repair.py' not in hashes:
        raise ValueError('Temporal mask repair code provenance missing')
    for name,expected in hashes.items():
        if Path(name).name!=name:raise ValueError('Invalid temporal mask implementation name')
        code=Path(__file__).resolve().parent/name
        if not code.is_file() or digest(code)!=expected:raise ValueError('Temporal mask repair implementation changed')
    source_hashes={str(_data_root.resolve(x['path']).resolve()):x['sha256'] for x in manifest['sourceBindings']}
    for value,expected in source_hashes.items():
        source=own_path(value)
        if digest(source)!=expected:raise ValueError('Temporal mask repair source hash changed')
        src.proof[str(source)]=expected
    src.proof[str(path)]=digest(path)
    output={}
    for item in manifest['repairs']:
        i,eye=int(item['index']),int(item['eye']);key=(i,eye)
        if key in output or not 0<=i<len(src.rows) or eye not in (0,1):raise ValueError('Duplicate/invalid mask repair index')
        if item.get('conditional') is not True or item.get('uses_future_observations') is not True or item.get('new_human_observation') is not False:
            raise ValueError('Inferred mask provenance not disclosed')
        left,right=item['anchor_indices']
        if not 0<=left<i<right<len(src.rows) or right-left-1>6 or src.times[right]-src.times[left]>.4:
            raise ValueError('Unbounded or non-bracketing repair anchors')
        if float(item['past_future_iou'])<.5:raise ValueError('Mask repair did not pass its declared overlap')
        if len(item['anchor_times_s'])!=2 or any(abs(float(t)-src.times[j])>1e-6 for j,t in zip((left,right),item['anchor_times_s'])):
            raise ValueError('Mask repair anchor time mismatch')
        for j in (left,right):
            _,anchor_eyes=src.exposure(j);anchor=anchor_eyes[eye]
            if not anchor.get('valid'):raise ValueError('Mask repair anchor is not a valid source mask')
            for field in ('source_image','mask_path'):
                value=str(Path(anchor[field]).resolve())
                if source_hashes.get(value)!=digest(value):raise ValueError('Mask repair anchor source not bound')
        _,eyes=src.exposure(i);original=eyes[eye]
        source_image=str(_data_root.resolve(original['source_image']).resolve());source_mask=str(_data_root.resolve(original['mask_path']).resolve())
        if source_hashes.get(source_image)!=digest(source_image) or source_hashes.get(source_mask)!=digest(source_mask):
            raise ValueError('Original image/mask not bound in repair manifest')
        for keyname in ('mask','visible_boundary','unknown_cut'):
            binding=item[keyname];p=own_path(binding['path'])
            if not _data_root.within(p, path.parent.resolve()) or digest(p)!=binding['sha256']:
                raise ValueError('Unbound or changed derived mask: '+keyname)
            src.proof[str(p)]=binding['sha256']
        output[key]=item
    return output,dict(path=str(path),sha256=digest(path),repair_count=len(output),
        mask_issue_slots=manifest.get('maskIssueSlots',[]),
        source='bidirectional_temporal_mask_prediction',conditional=True,new_human_observation=False)


def repaired_eyes(eyes,repairs,index):
    output=[];applied=[]
    for original in sorted(eyes,key=lambda x:x['eye']):
        eye=dict(original);item=repairs.get((index,eye['eye']))
        if item:
            eye.update(mask_path=item['mask']['path'],mask_sha256=item['mask']['sha256'],
                       visible_boundary_path=item['visible_boundary']['path'],
                       unknown_cut_boundary_path=item['unknown_cut']['path'],valid=True,
                       identity_reason='bidirectional_temporal_mask_candidate',
                       mask_origin='bidirectional_temporal_mask_candidate')
            applied.append(item)
        output.append(eye)
    return output,applied
