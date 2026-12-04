"""The virtual glove: named regions on a declared reference model, read as real contact forces.

What this file is for: the virtual branch of the tactile interface has to exist before any
millimetre-level calibration does, so that the software path (region identity -> contact
reading -> unified observation -> replay) can be built and tested while a second workstream
measures the real geometry. That is the only reason a model is authored here at all.

What it refuses to be:

* **It is not the vendor hand mesh and not a measurement.** Every position comes from
  `configs/virtual-glove-model-v1.json`, whose evidence class is `E` (declared model
  assumption). A reading from this model is a simulated contact in newtons; the interface never
  converts it into a glove count and never emits an assumed position as a measured one.
* **It cannot change a robot.** The MJCF is standalone and is never loaded into a robot scene,
  so the pads cannot alter any robot's collision geometry or dynamics. The regions are read
  only, per contact pair, restricted to that region's own geom.
* **It cannot invent a region.** Bindings are name fragments resolved against the loaded model.
  A region whose fragment matches nothing is reported `unresolved` and emits no reading, rather
  than being attached to whatever geom happened to be near the expected place.
* **A region that is unusable on the real hand stays unusable here.** The palm is
  `model_assumption_unverified` and excluded from contact, mirroring the real layout's
  `candidate_unverified` palm: simulation alone must not upgrade an unmeasured region.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_VIRTUAL_MODEL = PROJECT / 'configs/virtual-glove-model-v1.json'

SCHEMA = 'virtual-glove-model-v1'
EVIDENCE_CLASS = 'E'


class VirtualHandError(RuntimeError):
    """The virtual hand cannot be used as requested, with the reason stated."""


@dataclass(frozen=True)
class VirtualRegion:
    region_id: str
    shared_region: str
    maps_to_region_id: str
    role: str
    state: str
    evidence_class: str
    binding: dict
    unit: str = 'N'
    assumed_pad_top_m: tuple | None = None
    excluded_from_contact: bool = False

    @property
    def is_contact(self) -> bool:
        return (not self.excluded_from_contact and self.role == 'touch'
                and self.state == 'available')

    @property
    def geometry(self):
        """`None`: an assumed offset is a model assumption, not a contact position."""
        return None

    def to_dict(self) -> dict:
        return {'region_id': self.region_id, 'shared_region': self.shared_region,
                'maps_to_real_region_id': self.maps_to_region_id, 'role': self.role,
                'state': self.state, 'unit': self.unit,
                'evidence_class': self.evidence_class,
                'is_contact_region': self.is_contact}


class VirtualGlove:
    """The declared virtual hand, presented as a layout to the observation layer.

    It exposes the same surface as the real layouts (`region`, `contact_regions`,
    `native_unit`, `digest`, `identity`), which is what lets one consumer read a real session
    and a simulated one with no source-specific branch.
    """

    def __init__(self, payload: dict, path: Path | str | None = None,
                 project: Path | str = PROJECT):
        self.payload = payload
        self.path = Path(path) if path else None
        self.project = Path(project)
        self.layout_id = payload['model_id']
        self.layout_version = payload['model_version']
        self.kind = payload['kind']
        self.native_unit = payload['contact_reading']['unit']
        self.digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
        ).hexdigest()
        self.regions = tuple(VirtualRegion(
            region_id=r['region_id'], shared_region=r.get('shared_region', r['region_id']),
            maps_to_region_id=r['maps_to_region_id'], role=r['role'], state=r['state'],
            evidence_class=payload.get('evidence_class', EVIDENCE_CLASS),
            binding=dict(r.get('binding') or {}),
            assumed_pad_top_m=(tuple(r['assumed_pad_top_m']) if r.get('assumed_pad_top_m')
                               else None),
            excluded_from_contact=bool(r.get('excluded_from_contact')
                                       or r['role'] != 'touch'
                                       or r['state'] != 'available'))
            for r in payload['regions'])
        self._by_id = {region.region_id: region for region in self.regions}
        self.xml_path = self.project / payload['mujoco_xml']

    @property
    def evidence_class(self) -> str:
        return self.payload.get('evidence_class', EVIDENCE_CLASS)

    def identity(self) -> dict:
        return {'layout_id': self.layout_id, 'layout_version': self.layout_version,
                'layout_digest': self.digest, 'kind': self.kind,
                'evidence_class': self.evidence_class,
                'mujoco_xml': str(self.xml_path),
                'path': str(self.path) if self.path else None}

    def region(self, region_id: str) -> VirtualRegion:
        try:
            return self._by_id[region_id]
        except KeyError:
            raise VirtualHandError('No such virtual region in %s: %r'
                                   % (self.layout_id, region_id))

    def contact_regions(self) -> tuple:
        return tuple(region for region in self.regions if region.is_contact)

    def unknown_regions(self) -> tuple:
        return tuple(region for region in self.regions if not region.is_contact)

    def to_dict(self) -> dict:
        return {'schema': SCHEMA, 'identity': self.identity(),
                'claim_boundary': self.payload['claim_boundary'],
                'contact_reading': self.payload['contact_reading'],
                'regions': [region.to_dict() for region in self.regions],
                'not_claimed': self.payload['not_claimed']}


def load_virtual_model(path: Path | str = DEFAULT_VIRTUAL_MODEL,
                       project: Path | str = PROJECT) -> VirtualGlove:
    """Load the declared virtual hand. Refuses a payload that is not this schema."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding='utf-8'))
    if payload.get('schema') != SCHEMA:
        raise VirtualHandError('%s is not %s' % (path, SCHEMA))
    if payload.get('kind') != 'declared_model_assumption':
        raise VirtualHandError('A virtual hand must declare itself a model assumption, got %r'
                               % (payload.get('kind'),))
    for region in payload['regions']:
        if not region.get('maps_to_region_id'):
            raise VirtualHandError('%s does not trace to a real region id'
                                   % (region.get('region_id'),))
        if not (region.get('binding') or {}).get('geom_name_fragments'):
            raise VirtualHandError('%s has no geom_name_fragments to bind by name'
                                   % (region.get('region_id'),))
    return VirtualGlove(payload, path, project)


def load_mujoco(xml_path: Path | str) -> tuple:
    """Load a MuJoCo model and its data, or refuse with the reason.

    Importing MuJoCo is only attempted here, so the layout, audit, replay-real and viewer
    paths keep working in an interpreter that has no MuJoCo at all (the workspace's main
    interpreter does not install it, and pretending otherwise would make an offline run look
    like a failed simulation run).
    """
    try:
        import mujoco
    except ImportError as error:                    # noqa: BLE001 - the reason is the result
        raise VirtualHandError('MuJoCo is not importable in this interpreter (%s); run the '
                               'simulation branch in the interpreter that has it (the '
                               'workspace keeps one in the libero environment)'
                               % (error,))
    xml_path = Path(xml_path)
    if not xml_path.is_file():
        raise VirtualHandError('No MuJoCo model at %s' % (xml_path,))
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    return mujoco, model, mujoco.MjData(model)


def geom_names(model, mujoco) -> list:
    """Every geom name in the loaded model, from the model's own name table."""
    return [str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, index) or '')
            for index in range(int(model.ngeom))]


def body_names(model, mujoco) -> list:
    """Every body name in the loaded model, from the model's own name table."""
    return [str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, index) or '')
            for index in range(int(model.nbody))]


def resolve_regions(regions, model, mujoco) -> dict:
    """Bind each region to geoms by name fragment. Unresolved regions stay unresolved.

    A fragment matching several geoms binds to all of them (a region may be a group, e.g. the
    gripper's finger body carries both a collision and a pad geom). A fragment matching none
    produces an explicit `unresolved` entry, and the region then emits no reading, because a
    positional guess would be a different measurement presented as the requested one.
    """
    geoms = geom_names(model, mujoco)
    bodies = body_names(model, mujoco)
    resolved, unresolved, candidates = {}, [], {}
    for region in regions:
        binding = getattr(region, 'binding', None) or {}
        fragments = [str(item) for item in binding.get('geom_name_fragments') or []]
        body_fragments = [str(item) for item in binding.get('body_name_fragments') or []]
        matched = sorted({index for index, name in enumerate(geoms)
                          if any(fragment in name for fragment in fragments)})
        matched_bodies = sorted({name for name in bodies
                                 if any(fragment in name for fragment in body_fragments)})
        candidates[region.region_id] = {'geom_fragments': fragments,
                                        'body_fragments': body_fragments,
                                        'geom_matches': [geoms[index] for index in matched],
                                        'body_matches': matched_bodies}
        if not fragments or not matched:
            unresolved.append({'region_id': region.region_id,
                               'reason': 'no geom name matched the declared fragment(s)',
                               'fragments': fragments})
            continue
        resolved[region.region_id] = {'geoms': matched,
                                      'geom_names': [geoms[index] for index in matched],
                                      'bodies': matched_bodies}
    return {'resolved': resolved, 'unresolved': unresolved, 'candidates': candidates,
            'model_geoms': geoms}


def read_region_contacts(model, data, resolution, mujoco) -> list:
    """This step's per-region reading: normal force per region, contacts filtered by region.

    Every declared contact pair is examined once, attributed to the region(s) whose geom it
    involves, and every other pair is ignored: a force on some other geom is not evidence about
    this region. A pair that could not be read is reported unreadable rather than as a measured
    zero, which is the same three-state rule the robot chain uses.
    """
    import numpy as np

    names = geom_names(model, mujoco)
    per_region = {region_id: {'geoms': set(info['geoms']), 'forces': [], 'unreadable': 0,
                              'others': set()}
                  for region_id, info in resolution['resolved'].items()}
    for index in range(int(data.ncon)):
        contact = data.contact[index]
        one, two = int(contact.geom1), int(contact.geom2)
        wrench = np.zeros(6, dtype=np.float64)
        failure = None
        try:
            mujoco.mj_contactForce(model, data, index, wrench)
            if not np.isfinite(wrench).all():
                failure = 'nonfinite contact wrench'
        except Exception as error:                    # noqa: BLE001 - the reason is the result
            failure = '%s: %s' % (type(error).__name__, error)
        for region_id, entry in per_region.items():
            if one not in entry['geoms'] and two not in entry['geoms']:
                continue
            if failure:
                entry['unreadable'] += 1
                entry['failure'] = failure
                continue
            entry['forces'].append(abs(float(wrench[0])))
            entry['others'].add(names[two if one in entry['geoms'] else one])
    readings = []
    for region_id, entry in per_region.items():
        forces = entry['forces']
        reading = {'region_id': region_id, 'valid': True,
                   'unreadable': bool(entry['unreadable']), 'active': len(forces),
                   'failure': entry.get('failure'),
                   'other_geoms': sorted(entry['others'])}
        if forces:
            reading.update({'contact': True, 'normal_force': max(forces),
                            'sum': float(sum(forces)), 'normal_force_unknown': False})
        elif entry['unreadable']:
            reading.update({'contact': None, 'normal_force': None,
                            'normal_force_unknown': True})
        else:
            reading.update({'contact': False, 'normal_force': 0.0,
                            'normal_force_unknown': False})
        readings.append(reading)
    return readings


def press_plan(glove: VirtualGlove, probe_base_z: float = 0.25, penetration_m: float = 0.002,
               neutral_z: float = -0.05) -> list:
    """The control targets for one press per contact region, from the assumed pad tops.

    The targets are derived from the declared model assumption, in this model's own control
    space, and they are labelled as model-derived wherever they are reported: they are not
    calibration values and they say nothing about the real glove's geometry.
    """
    plan = []
    for region in glove.contact_regions():
        top = region.assumed_pad_top_m
        if top is None:
            continue
        plan.append({'label': region.anatomy if hasattr(region, 'anatomy') else region.region_id,
                     'region_id': region.region_id,
                     'x': float(top[0]),
                     'z': float(top[2]) - probe_base_z - penetration_m,
                     'neutral_z': neutral_z})
    return plan


def press_sequence(glove: VirtualGlove, *, xml_path=None, steps_per_phase=(200, 60, 120),
                   plan=None) -> dict:
    """Step the declared model through one press and release per region, reading as it goes.

    Yields nothing and returns everything: the readings are taken *inside* the loop, because a
    press that is only recorded afterwards is a press whose force was never measured.
    """
    if len(steps_per_phase) != 3:
        raise VirtualHandError('steps_per_phase must be (approach, hold, release)')
    mujoco, model, data = load_mujoco(xml_path or glove.xml_path)
    resolution = resolve_regions(glove.contact_regions() + glove.unknown_regions(), model,
                                 mujoco)
    targets = plan if plan is not None else press_plan(glove)
    steps, timeline = [], []
    neutral_z = targets[0]['neutral_z'] if targets else -0.05
    for target in targets:
        record = {'label': target['label'], 'region_id': target['region_id'],
                  'ctrl': [target['x'], target['z']], 'phases': {}}
        for phase, count in zip(('approach', 'hold', 'release'), steps_per_phase):
            ctrl = [target['x'], target['z'] if phase != 'release' else neutral_z]
            data.ctrl[:] = ctrl
            readings_phase = []
            for _ in range(int(count)):
                mujoco.mj_step(model, data)
                readings = read_region_contacts(model, data, resolution, mujoco)
                step = {'step': len(steps), 'time': float(data.time), 'phase': phase,
                        'press': target['label'], 'ctrl': [float(ctrl[0]), float(ctrl[1])],
                        'readings': readings}
                steps.append(step)
                readings_phase.append(readings)
            record['phases'][phase] = len(readings_phase)
        timeline.append(record)
    return {'mujoco_version': getattr(mujoco, '__version__', 'unknown'),
            'timestep': float(model.opt.timestep), 'resolution': resolution,
            'presses': timeline, 'steps': steps,
            'model_inputs_are_model_derived': True,
            'press_plan_source': ('configs/virtual-glove-model-v1.json assumed pad tops, '
                                  'converted into this model\'s control space')}
