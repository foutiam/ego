"""Read the existing source observations without opening any old object track."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import hashlib
import json
import os
from pathlib import Path
import re
import numpy as np

V=Path(__file__).resolve().parents[1]
ROOT=V.parents[2]
FORBIDDEN=re.compile(r'^(contact-v[0-9]|tracking-results|forward-comparator|comparison|v[0-9]\.js)',re.I)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()


def own_path(value):
    p=Path(value)
    if not p.is_absolute():p=_data_root.join(ROOT, p)
    p=p.resolve(strict=True)
    if not _data_root.within(p, ROOT.resolve()):raise ValueError('Evidence outside active project')
    return p


class NoOldObjectRead:
    def __init__(self,output):
        self.output=Path(output).resolve();self.active=False;self.blocked=[];self.reads=set()
        import sys
        self.python_lib=(Path(sys.prefix)/'Lib').resolve()
        sys.addaudithook(self._audit)
    def _audit(self,event,args):
        if not self.active or event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
        p=Path(os.fsdecode(args[0])).resolve();mode=args[1] if len(args)>1 else None;flags=args[2] if len(args)>2 else 0
        reading=('r' in mode or '+' in mode) if isinstance(mode,str) else not (flags&os.O_WRONLY)
        if not reading:return
        if _data_root.within(p, ROOT.resolve()):self.reads.add(str(p))
        runtime_module=_data_root.within(p, self.python_lib) and p.suffix.lower() in ('.py','.pyc','.pyd')
        if FORBIDDEN.match(p.name) and not _data_root.within(p, self.output) and not runtime_module:
            self.blocked.append(str(p));raise RuntimeError('Old object tracking result read forbidden: '+str(p))
    def __enter__(self):self.active=True;return self
    def __exit__(self,*args):self.active=False
    def report(self):
        return dict(old_object_pose_files_read=False,blocked_old_track_reads=self.blocked,
                    project_files_opened=sorted(self.reads),read_guard_active_during_solving=True,
                    current_result_files_may_be_read_after_writing=True)


class SourceInputs:
    def __init__(self,clip,*,allow_target_mismatch=False):
        if not isinstance(allow_target_mismatch,bool):raise TypeError('Target mismatch option must be explicit')
        self.clip=clip;self.proof={};self.loaded=[]
        self.index_path=_data_root.viewer_data()/'computed'/clip/'manifest-30hz.json'
        self.index=read(self.index_path);self.proof[str(self.index_path.resolve())]=digest(self.index_path)
        if (self.index.get('clip')!=clip or self.index.get('status')!='complete' or self.index.get('outputHz')!=30):
            raise ValueError('No matching completed source sampling')
        current=V/'targets'/clip/'current.json'
        self.revision=read(current).get('revision','default') if current.is_file() else 'default'
        self.source_revision=self.index.get('targetRevision')
        if self.revision!=self.source_revision:
            if not allow_target_mismatch or not current.is_file() or self.revision=='default':
                raise ValueError('Source target revision changed')
        base_path=own_path(V.parent/self.index['sharedBaseManifestUrl'])
        if digest(base_path)!=self.index['sharedBaseManifestSha256']:raise ValueError('Shared source manifest hash mismatch')
        base=read(base_path);self.proof[str(base_path)]=digest(base_path)
        branch_path=own_path(V.parent/self.index['objectManifestUrl'])
        branch=read(branch_path);completion=read(branch_path.with_name('completion.json'))
        self.proof[str(branch_path)]=digest(branch_path);self.proof[str(branch_path.with_name('completion.json'))]=digest(branch_path.with_name('completion.json'))
        identity=self.index['samplingIdentitySha256']
        if branch!=completion:raise ValueError('Source preparation is incomplete')
        for m in (base,branch):
            if (m.get('clip')!=clip or m.get('status')!='complete' or m.get('targetRevision')!=self.source_revision or
                    m.get('samplingIdentitySha256')!=identity):raise ValueError('Source clip/revision/sampling mismatch')
        if not any(b['sha256']==self.index['sharedBaseManifestSha256'] and own_path(b['path'])==base_path
                   for b in branch['source_bindings']):
            raise ValueError('Source branch belongs to a different prepared recording')
        self.bindings={}
        for manifest in (base,branch):
            for b in manifest['source_bindings']:
                p=_data_root.resolve(b['path']).resolve();h=b['sha256']
                if not _data_root.within(p, ROOT.resolve()):
                    continue
                if p in self.bindings and self.bindings[p]!=h:raise ValueError('Conflicting evidence hash binding')
                self.bindings[p]=h
        self.shape=base['fixedDimensionsMeters'];self.sampling_identity=identity
        self.geometry=read(self.checked(base['rawPreparation']['geometry']))
        self.observations=read(self.checked(branch_path.with_name('source-observations.json')))
        if self.observations.get('provenance',{}).get('old_object_poses_read') is not False:
            raise ValueError('Mask preparation did not establish independence from old object poses')
        if self.observations['provenance'].get('samplingIdentitySha256')!=identity:
            raise ValueError('Mask sampling does not match source recording')
        cal=[p for p in self.bindings if p.name=='calibration.json']
        if len(cal)!=1:raise ValueError('Expected a unique recorded calibration')
        self.calibration=read(self.checked(cal[0]));self.sampling=read(self.checked(base['samplingPath']))
        if self.sampling.get('samplingIdentitySha256')!=identity:raise ValueError('Sampling file identity mismatch')
        self.rows=self.geometry['frames'];self.records=self.observations['frames']
        self.times=np.array([r['time_s'] for r in self.rows],float);exposures=self.sampling['source_exposures']
        if len(self.times)!=len(self.records) or len(self.times)!=len(exposures) or len(self.times)<2:
            raise ValueError('Exposure count mismatch')
        if not np.isfinite(self.times).all() or np.any(np.diff(self.times)<=0):raise ValueError('Bad exposure clock')
        if not np.allclose(self.times,[r['time_s'] for r in self.records],rtol=0,atol=1e-6):raise ValueError('Observation clock mismatch')
        if not np.allclose(self.times,[r['time_s'] for r in exposures],rtol=0,atol=1e-6):raise ValueError('Sampling clock mismatch')
        self.sensor=None
        sensor_path=branch_path.with_name('sensor-evidence.npz')
        if sensor_path.is_file():
            with np.load(self.checked(sensor_path),allow_pickle=False) as z:
                keys=('times','pressure_age_s','finger_delta_counts','tag_source_age_s')
                self.sensor={k:z[k] for k in keys if k in z.files}
            if not np.allclose(self.sensor['times'],self.times,rtol=0,atol=1e-6):raise ValueError('Sensor clock mismatch')
        self.shape_accuracy_qualified=False

    def checked(self,value):
        p=own_path(value)
        if FORBIDDEN.match(p.name):raise ValueError('Old object trajectory is not an evidence input')
        sha=self.bindings.get(p)
        if sha is None or digest(p)!=sha:raise ValueError('Unbound or modified evidence: '+str(p))
        self.proof[str(p)]=sha;self.loaded.append(str(p))
        return p

    def exposure(self,i):
        row=self.rows[i];record=self.records[i];eyes=sorted(record.get('eyes',[]),key=lambda e:e['eye'])
        if [e['eye'] for e in eyes]!=[0,1]:raise ValueError('Expected the recorded left and right eye')
        stamp=self.sampling['source_exposures'][i]
        for eye in eyes:
            k=eye['eye'];source=self.checked(eye['source_image'])
            if source!=self.checked(row['source_paths'][k]):raise ValueError('Source image/camera mismatch')
            if int(source.stem)!=int(eye['device_ns']) or int(stamp[('left' if k==0 else 'right')+'_device_ns'])!=int(eye['device_ns']):
                raise ValueError('Stereo exposure identity mismatch')
            if eye.get('coordinate_space')!='source_image_pixels':raise ValueError('Mask coordinate system mismatch')
            if eye.get('source_sha256') and digest(source)!=eye['source_sha256']:raise ValueError('Observation image hash mismatch')
            for field in ('mask_path','occluder_path','marker_exclusion_path','visible_boundary_path',
                          'unknown_cut_boundary_path','known_background_path','unknown_mask_path','support_exclusion_path'):
                if eye.get(field):self.checked(eye[field])
        return row,eyes

    def final_check(self):
        for path,expected in self.proof.items():
            if digest(path)!=expected:raise ValueError('Input changed during computation: '+path)
        current=V/'targets'/self.clip/'current.json'
        if (read(current).get('revision','default') if current.is_file() else 'default')!=self.revision:
            raise ValueError('Target revision changed during computation')
        return dict(source_count=len(self.proof),old_object_pose_inputs=False,old_object_validity_inputs=False,
                    sourceTargetRevision=self.source_revision,targetRevision=self.revision,
                    samplingIdentitySha256=self.sampling_identity,sourceBindings=[dict(path=k,sha256=v) for k,v in sorted(self.proof.items())])
