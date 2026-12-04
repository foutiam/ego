"""Shared helpers of the retired old-clip 30 Hz run (digest, atomic, read, SourceCache; VIEW, COMPUTED).

The run itself (02 v6-fused object + 03 human_emf, then human_emf_clean_v2) retired with V6 on 2026-11-30;
its code is kept in tmp/retired-service-endpoints.py. Importers: attach_source30_reference, contact_visual_v7."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
VIEW = ROOT / 'outputs/toporetarget-human-pilot-20261026/viewer'
COMPUTED = VIEW / 'computed'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')), encoding='utf8')
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


class SourceCache:
    """Verify each immutable input once per request, including shared data and code."""
    def __init__(self, clip, revision):
        self.clip = clip
        self.revision = revision
        self.folder = (COMPUTED / clip / 'versions').resolve()
        self.hashes = {}

    def file(self, path):
        path = Path(path).resolve(strict=True)
        if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
            raise ValueError('Unbound source file')
        info = path.stat()
        stamp = (info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino)
        cached = self.hashes.get(path)
        if cached and cached[0] == stamp:
            return cached[1]
        value = digest(path)
        after = path.stat()
        if stamp != (after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_ino):
            raise ValueError('Source changed while checking cache')
        self.hashes[path] = stamp, value
        return value

    def artifact(self, url, expected=None):
        if not isinstance(url, str) or not url:
            raise ValueError('Missing cache path')
        path = _data_root.join(VIEW.parent, url).resolve(strict=True)
        if not path.is_relative_to(self.folder):
            raise ValueError('Cache belongs to a different clip')
        if expected is not None and self.file(path) != expected:
            raise ValueError('Cache content mismatch')
        return path

    def bindings(self, record):
        entries = record.get('source_bindings')
        if not isinstance(entries, list) or not entries:
            raise ValueError('Missing source bindings')
        for entry in entries:
            path, expected = Path(entry['path']), entry['sha256']
            if not path.is_absolute():
                raise ValueError('Cache dependency path is not absolute')
            # Migrated receipts can retain old paths. Only accept the active
            # project's copy and still verify the original recorded digest.
            path = _data_root.resolve(path)
            if self.file(path) != expected:
                raise ValueError('Cache dependency changed: ' + path.name)

    def identity(self, record, identity=None):
        actual = record.get('samplingIdentitySha256')
        return (record.get('clip') == self.clip and bool(actual) and
                (identity is None or actual == identity))

    def manifest(self, path, identity=None):
        record = read(path)
        if (not self.identity(record, identity) or record.get('status') != 'complete' or
                record.get('targetRevision') != self.revision or
                record.get('samplingContract', {}).get('requested_hz') != 30 or
                read(path.with_name('completion.json')) != record):
            raise ValueError('Incomplete cache or manifest identity mismatch')
        self.bindings(record)
        bundle = self.artifact(record['resultBundleUrl'], record['scriptSha256'])
        if bundle.parent != path.parent:
            raise ValueError('Cache bundle belongs to a different run')
        return record

    def base(self, pointer):
        path = self.artifact(pointer['sharedBaseManifestUrl'], pointer['sharedBaseManifestSha256'])
        record = self.manifest(path, pointer['samplingIdentitySha256'])
        if 'object_v5_posterior' not in record.get('computedMethodIds', ()):
            raise ValueError('Prepared package has no required object proposals')
        return path, record

    def branch(self, pointer, name, base, base_hash, identity):
        path = self.artifact(pointer[name+'ManifestUrl'])
        record = self.manifest(path, identity)
        expected = 'object_contact_v6_fused' if name == 'object' else 'human_emf'
        if expected not in record.get('computedMethodIds', ()) or not any(
                Path(x['path']).resolve() == base and x['sha256'] == base_hash
                for x in record['source_bindings']):
            raise ValueError('Branch came from a different prepared package')
        sidecar = self.artifact(pointer[name+'SidecarUrl'], pointer[name+'SidecarSha256'])
        expected_sidecar = record['objectReference30Hz' if name == 'object' else 'handReference30Hz']
        if (sidecar.parent != path.parent or Path(expected_sidecar['path']).resolve() != sidecar or
                expected_sidecar['sha256'] != pointer[name+'SidecarSha256']):
            raise ValueError('Branch sidecar is not bound to its worker manifest')
        return path, record, sidecar

    def reference(self, pointer, hand_manifest, base, base_record):
        path = self.artifact(pointer['handReferenceUrl'], pointer['handReferenceSha256'])
        record = read(path)
        if not self.identity(record, base_record['samplingIdentitySha256']):
            raise ValueError('Hand reference is not for the selected branch')
        self.bindings({'source_bindings': record.get('sourceBindings')})
        geometry = Path(base_record['rawPreparation']['geometry']).resolve()
        bound = {Path(b['path']).resolve() for b in record['sourceBindings']}
        if not {base, geometry, hand_manifest, hand_manifest.with_name('emf-hand-candidate.json'),
                (VIEW/'compute/source_hand_reference_30hz.py').resolve()} <= bound:
            raise ValueError('Reference geometry, hand input or generator unbound')
        flags = record['frames']
        return path, dict(sha256=pointer['handReferenceSha256'], frames=len(flags),
            validFrames=pointer['handReferenceValidFrames'], exactFrames=pointer['handReferenceExactFrames'],
            interpolatedFrames=pointer['handReferenceInterpolatedFrames'])


RETIRED = ('run_source_30hz.run (old-clip 02 v6-fused + 03 human_emf 30 Hz run) retired with V6 on 2026-11-30; '
           '03 human_emf / human_emf_clean_v2 run through the 8796 segment runner hand03_segment (workflow_03_seg)')


def main():
    raise SystemExit('已随 V6 退役：' + RETIRED)


if __name__ == '__main__':
    main()
