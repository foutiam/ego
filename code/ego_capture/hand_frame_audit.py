"""Coordinate-frame and SDK-API audit for the OpenXR-25 hand skeleton.

What is being audited, and why it has to be an executable probe
---------------------------------------------------------------
The official documentation states that ``device.skeleton().pose()`` returns a
``HandSkeletonPose``: 25 nodes, wrist-local, metres, ``xyzw``. The station shows 25 nodes, so
"the SDK gives us a skeleton" was easy to believe - but the bridge that produces those nodes
never calls such an API: it builds them itself with MuJoCo forward kinematics of the retargeted
joint command. A design that assumed the vendor call would be wrong in a way no test on our own
data could reveal, so this module *runs* a probe inside the interpreter the bridge actually uses
and records what the installed wheels expose.

What the audit records
----------------------
1. ``vendor_doc_claim`` - what the documentation says, with the frame/unit/quaternion facts.
2. ``installed_probe`` - the measured result: per package, whether it imports, its version, its
   public attributes, and every ``skeleton``-named attribute or method found (expected: none).
3. ``observed_stream`` - what the station's 25-node stream actually is, with the source path and
   line evidence in this checkout.
4. ``verdict`` - one sentence per question, with the evidence class of each answer.
5. ``consequences`` - the rules a tracking design must follow given that verdict, including the
   two that matter most: the stream has no world pose, and it is not a device API whose version
   the vendor maintains.

Reproduce:
    python -m ego_capture.hand_frame_audit            # bundled runtime interpreter
    python -m ego_capture.hand_frame_audit --python <interpreter> --out <path>
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[2] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[2] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from visuotactile import skeleton_stream

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUNDLED_RUNTIME_PYTHON = (PROJECT_ROOT / 'src' / 'matrixhand' /
                          'qnbot-sim-console-windows-x64-portable' / 'resources' /
                          'runtime' / 'python' / 'python.exe')
DEFAULT_OUTPUT = (_data_root.data_workspace() / 'outputs' / 'capture-station' / 'reports' /
                  'openxr-skeleton-api-audit.json')

BRIDGE_SOURCE = PROJECT_ROOT / 'code' / 'ego_capture' / 'qnbot_retarget_bridge.py'
BRIDGE_EVIDENCE_LINES = '199-241 (create_skeleton/update_skeleton), 390-404 (skeleton_pose emit)'

# Packages the vendor ships for the hand. The probe imports each one in the bridge's own
# interpreter and looks for any skeleton-named callable; a vendor ``device.skeleton()`` would
# show up as a method on a device class in one of these.
PROBE_PACKAGES = (
    'qnbot_sdk',
    'qnbot_sdk.core',
    'qnbot_sdk.glove',
    'qnbot_hand_openxr_hand',
    'qnbot_hand_openxr_hand.qnsdk',
    'qnbot_hand_engine_hand',
    'qnbot_algo_engine_hand',
    'qnbot_algo_openxr_hand',
    'qnbot_hand_linkerhand_l20',
    'qnbot_hand_linkerhand_o20',
    'qnbot_hand_wuji',
    'qnbot_hand_sharpa_ha4',
)

PROBE_SOURCE = r'''
import importlib, importlib.metadata, json, sys

PACKAGES = %(packages)r
# Methods the official documentation names on a glove device object. Their presence or absence
# in the installed wheels is the question this probe exists to answer.
DOCUMENTED_DEVICE_METHODS = ['pose', 'imu', 'skeleton', 'calibrate', 'retarget', 'status']
report = {'python': sys.version, 'executable': sys.executable, 'packages': {},
          'documented_device_methods': {}}
for name in PACKAGES:
    entry = {'imported': False, 'skeleton_attributes': [], 'skeleton_methods': {}}
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        entry['error'] = type(exc).__name__ + ': ' + str(exc)
        report['packages'][name] = entry
        continue
    entry['imported'] = True
    entry['file'] = getattr(module, '__file__', None)
    public = [attribute for attribute in dir(module) if not attribute.startswith('_')]
    entry['public_attributes'] = public
    entry['skeleton_attributes'] = sorted(attribute for attribute in public
                                          if 'skeleton' in attribute.lower())
    for attribute in public:
        try:
            value = getattr(module, attribute)
        except Exception:
            continue
        if not isinstance(value, type):
            continue
        methods = [method for method in dir(value) if not method.startswith('_')]
        skeleton_methods = sorted(method for method in methods
                                  if 'skeleton' in method.lower())
        pose_methods = sorted(method for method in methods
                              if method in ('pose', 'imu', 'skeleton'))
        if skeleton_methods or pose_methods:
            entry['skeleton_methods'][attribute] = {'skeleton': skeleton_methods,
                                                    'pose_imu': pose_methods,
                                                    'method_count': len(methods)}
        if attribute.endswith('Device') or attribute.endswith('SDK'):
            report['documented_device_methods'][name + '.' + attribute] = {
                'public_methods': methods,
                'documented_present': {method: (method in methods)
                                       for method in DOCUMENTED_DEVICE_METHODS},
            }
    base = name.split('.')[0]
    # The vendor splits the namespace across wheels (qnbot_sdk_core, qnbot_sdk_glove), so the
    # top-level namespace itself has no distribution metadata; the split names are tried too.
    candidates = (base, base.replace('_', '-'), base.replace('-', '_'),
                  base + '_core', base + '-core', base + '_glove', base + '-glove')
    for candidate in candidates:
        try:
            entry['distribution_version'] = importlib.metadata.version(candidate)
            entry['distribution_name'] = candidate
            break
        except Exception as exc:
            entry.setdefault('distribution_version_error', type(exc).__name__)
    report['packages'][name] = entry
print(json.dumps(report))
'''


def _bundled_python() -> str:
    return str(BUNDLED_RUNTIME_PYTHON) if BUNDLED_RUNTIME_PYTHON.is_file() else sys.executable


def probe_installed_skeleton_api(python_exe=None, *, timeout=180) -> dict:
    """Run the probe in ``python_exe`` and return its raw report.

    The probe runs in the interpreter the bridge uses (not in this process): the question is
    what *that* platform exposes, and the two environments do not have the same packages
    installed.
    """
    executable = str(python_exe or _bundled_python())
    source = PROBE_SOURCE % {'packages': list(PROBE_PACKAGES)}
    started = time.time()
    try:
        completed = subprocess.run([executable, '-c', source], capture_output=True, text=True,
                                   encoding='utf-8', errors='replace', timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return {'interpreter': executable, 'ran': False,
                'error': f'{type(exc).__name__}: {exc}',
                'elapsed_s': round(time.time() - started, 3)}
    payload = None
    for line in reversed((completed.stdout or '').splitlines()):
        line = line.strip()
        if line.startswith('{'):
            try:
                payload = json.loads(line)
                break
            except ValueError:
                continue
    report = {'interpreter': executable, 'ran': True, 'returncode': completed.returncode,
              'elapsed_s': round(time.time() - started, 3)}
    if payload is None:
        report['error'] = 'the probe produced no JSON report'
        report['stdout_tail'] = (completed.stdout or '')[-2000:]
        report['stderr_tail'] = (completed.stderr or '')[-2000:]
    else:
        report.update(payload)
    return report


def summarize_probe(probe) -> dict:
    """Distil the probe into the questions the audit has to answer."""
    packages = dict((probe or {}).get('packages') or {})
    imported = [name for name, entry in packages.items() if entry.get('imported')]
    skeleton_attributes = {name: entry.get('skeleton_attributes') or []
                           for name, entry in packages.items()
                           if entry.get('skeleton_attributes')}
    skeleton_methods = {name: entry.get('skeleton_methods') or {}
                        for name, entry in packages.items()
                        if entry.get('skeleton_methods')}
    device_like = {}
    for name, methods in skeleton_methods.items():
        for class_name, detail in methods.items():
            if detail.get('pose_imu'):
                device_like[f'{name}.{class_name}'] = detail
    documented = dict((probe or {}).get('documented_device_methods') or {})
    present = {}
    absent = {}
    for class_name, detail in documented.items():
        for method, found in (detail.get('documented_present') or {}).items():
            (present if found else absent).setdefault(method, []).append(class_name)
    return {'ran': bool((probe or {}).get('ran')),
            'interpreter': (probe or {}).get('interpreter'),
            'packages_imported': sorted(imported),
            'packages_failed': sorted(name for name, entry in packages.items()
                                      if not entry.get('imported')),
            'skeleton_attributes_found': skeleton_attributes,
            'skeleton_methods_found': skeleton_methods,
            'device_classes_with_pose_or_imu': device_like,
            'documented_device_classes': documented,
            'documented_methods_present': present,
            'documented_methods_absent': absent,
            'any_skeleton_surface': bool(skeleton_attributes or skeleton_methods)}


def observed_stream_facts() -> dict:
    """What the station's 25-node stream is, read from this checkout's own source.

    The bridge imports the bundled OpenXR hand model and evaluates 25 named sites with MuJoCo,
    then emits them in a wrist-local frame. Recording that provenance is the point: the nodes
    are ours, derived from the retargeted joint command, not a vendor device reading.
    """
    source_text = BRIDGE_SOURCE.read_text(encoding='utf-8') if BRIDGE_SOURCE.is_file() else ''
    return {'producer': 'code/ego_capture/qnbot_retarget_bridge.py',
            'producer_lines': BRIDGE_EVIDENCE_LINES,
            'mechanism': ('MuJoCo forward kinematics of the retargeted joint command on the '
                          'bundled OpenXR hand model '
                          '(qnbot_hand_openxr_hand/hands/openxr_hand/resources/pinocchio/left/'
                          'skeleton.xml), evaluated at 25 named sites'),
            'source_contains_create_skeleton': 'def create_skeleton()' in source_text,
            'source_contains_update_skeleton': 'def update_skeleton(' in source_text,
            'source_contains_skeleton_pose_emit': '"kind": "skeleton_pose"' in source_text,
            'coordinate_frame': skeleton_stream.COORDINATE_FRAME,
            'position_unit': skeleton_stream.POSITION_UNIT,
            'quaternion_order': skeleton_stream.QUATERNION_ORDER,
            'node_count': skeleton_stream.NODE_COUNT,
            'world_pose_available': skeleton_stream.WORLD_POSE_AVAILABLE,
            'world_pose_note': skeleton_stream.WORLD_POSE_NOTE,
            'hand_side': 'left (hard-coded in the bridge emit)',
            'timestamp': ('command.timestamp of the retargeted joint command (a bridge clock), '
                          'not a device timestamp; the glove frame itself carries none'),
            'sampling': ('one sample per retargeted joint command, i.e. per accepted glove '
                         'frame, so the stream rate follows the glove rate'),
            'evidence': 'self_reproduced_source_readback'}


def audit(python_exe=None, *, probe=None) -> dict:
    """The full audit record: vendor claim, measured probe, observed stream, verdict, rules."""
    measured = probe if probe is not None else probe_installed_skeleton_api(python_exe)
    summary = summarize_probe(measured)
    stream = observed_stream_facts()
    available = bool(summary['any_skeleton_surface'])
    return {
        'audit_version': 1,
        'recorded_at_unix': time.time(),
        'question': ('does the installed SDK and algorithm package expose '
                     'device.skeleton().pose() on this platform?'),
        'vendor_doc_claim': {
            'source': ('official QnBot documentation, as quoted in '
                       'docs/transparent-depth/EMF_PROTOCOL_FACTS.md ("What the SDK adds beyond '
                       'the PDF")'),
            'api': 'device.skeleton().pose()',
            'returned_type': 'HandSkeletonPose',
            'node_count': 25,
            'coordinate_frame': skeleton_stream.COORDINATE_FRAME,
            'position_unit': skeleton_stream.POSITION_UNIT,
            'quaternion_order': skeleton_stream.QUATERNION_ORDER,
            'wrist_node': 'always at the origin',
            'world_pose': 'not provided by this interface',
            'evidence': 'vendor_documented',
        },
        'installed_probe': measured,
        'installed_probe_summary': summary,
        'observed_stream': stream,
        'verdict': {
            'device_skeleton_pose_available': available,
            'evidence': 'self_reproduced (probe run in the bundled runtime interpreter)',
            'answer': ('the installed packages expose no skeleton surface at all; the 25 nodes '
                       'this station shows come from the bridge\'s own MuJoCo evaluation of the '
                       'retargeted joint command' if not available else
                       'a skeleton surface was found in the installed packages: the probe detail '
                       'lists it and the tracking design must be re-checked against it'),
            'doc_vs_installed': ('documented but absent from the installed wheels: the '
                                 'documentation describes a different or newer build than '
                                 'qnbot_sdk 0.2.4 / qnbot_hand_openxr_hand 0.1.6'
                                 if not available else 'documented and present'),
        },
        'consequences': [
            'do not call device.skeleton().pose(): it is absent on this platform, so a design '
            'that depends on it cannot run here',
            'record the first-party 25-node stream (bridge skeleton_pose) with its frame, unit, '
            'quaternion order, hand side and clocks, and treat it as a derived signal whose '
            'producer is our own code',
            'treat positions_local as wrist-local only: the interface provides no world pose, so '
            'absolute hand travel must be estimated per frame, never read off the stream',
            'do not compute travel from temporal differences of positions_local: the frame moves '
            'with the wrist (enforced in hand_openxr_tracking.reject_wrist_local_travel_claim)',
            'do not infer translation from the wrist IMU by double integration: the glove IMU is '
            'unconfirmed and an integrated acceleration is not a position',
            'match OpenXR nodes to MediaPipe landmarks by name through the explicit '
            'correspondence table, never by array index',
        ],
        'reproduce': {
            'command': 'python -m ego_capture.hand_frame_audit',
            'probe_interpreter': measured.get('interpreter'),
            'probe_elapsed_s': measured.get('elapsed_s'),
        },
        'not_claimed': [
            'that the vendor documentation is wrong about a newer SDK build',
            'that the first-party 25-node stream is geometrically correct',
            'that any node of the stream is metric to any stated accuracy',
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--python', default=None,
                        help='interpreter to probe (default: the bundled runtime python)')
    parser.add_argument('--out', default=str(DEFAULT_OUTPUT), help='audit record path')
    parser.add_argument('--print', action='store_true', help='print the whole record to stdout')
    arguments = parser.parse_args(argv)
    record = audit(arguments.python)
    path = Path(arguments.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8')
    summary = record['installed_probe_summary']
    print(f"interpreter: {record['installed_probe'].get('interpreter')}")
    print(f"packages imported: {len(summary['packages_imported'])}"
          f" / failed: {summary['packages_failed']}")
    print(f"device.skeleton().pose() available: "
          f"{record['verdict']['device_skeleton_pose_available']}")
    print(f"answer: {record['verdict']['answer']}")
    print(f"record: {path}")
    if arguments.print:
        print(json.dumps(record, ensure_ascii=False, indent=2))
    return 0 if summary['ran'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
