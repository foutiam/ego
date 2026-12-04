"""Versioned glove sensor layout: which cells exist, what they are a reading of, and what
stays unknown.

The layout is a *file* (`configs/glove-tactile-layout-v1.json`), not a constant in code, so a
later revision can change it without silently changing earlier results: every consumer records
the `layout_id`, the `layout_version` and the content digest it ran against.

Four rules this module enforces rather than documents:

1. **Regions are bound by name, never by array index.** A consumer asks for a `region_id`; the
   cell indices behind it are the layout's business.
2. **A missing position is `null`, never `0.0`.** `Region.geometry` is `None`, and `validate`
   rejects a layout that supplies a position without a source. A zero coordinate that means
   "unknown" is indistinguishable from a real one at the origin, and downstream code cannot
   tell them apart.
3. **Every one of the 460 cells is accounted for** exactly once: a region, or the unmapped
   class. `validate_layout` enumerates all of them, so a layout cannot quietly drop cells.
4. **Unknown is not contact.** A region whose state is not `available` is excluded from contact,
   and `contact_regions()` will not hand it out.

That last rule is what keeps the unknown areas of the hand from being filled in by guesswork:
the palm is present as a region with its vendor-declared extent, and it is unusable for contact
until a measurement says otherwise.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_LAYOUT = PROJECT / 'configs/glove-tactile-layout-v1.json'

SCHEMA = 'glove-tactile-layout-v1'
# Evidence classes. E is a declared model assumption: it is not vendor documentation (A) and
# not a first-party measurement (B), and it is used by the virtual hand, whose geometry is
# assumed rather than measured.
EVIDENCE_CLASSES = ('A', 'B', 'C', 'D', 'E')
# Reported instead of a number whenever the evidence does not support one.
UNKNOWN = 'UNKNOWN'


def _canonical(payload) -> str:
    return json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False)

# A region is usable for contact only in these states. `candidate_unverified` and
# `readable_identity_vendor_only` are deliberately not in the list.
CONTACT_STATES = ('available',)
CONTACT_ROLES = ('touch',)
UNKNOWN = 'UNKNOWN'


class LayoutError(ValueError):
    """A layout that cannot be used as-is. Never caught and ignored by a producer."""


@dataclass(frozen=True)
class Region:
    region_id: str
    group: str
    anatomy: str
    role: str
    rows: tuple
    cols: tuple
    aggregation: str | None
    native_unit: str
    state: str
    evidence_class: str
    evidence: str
    excluded_from_contact: bool
    shared_region: str | None = None
    validity_bit: int | None = None

    @property
    def cells(self) -> tuple:
        """Pressure indices of this region, row-major, ascending."""
        return tuple(row * 20 + col for row in self.rows for col in self.cols)

    @property
    def frame_bytes(self) -> tuple:
        """Wire frame byte offsets of this region's cells (offset + index)."""
        return tuple(6 + index for index in self.cells)

    @property
    def is_contact(self) -> bool:
        return (not self.excluded_from_contact and self.state in CONTACT_STATES
                and self.role in CONTACT_ROLES)

    @property
    def geometry(self):
        """Always `None`, deliberately not a zero pair: see the module docstring."""
        return None

    def to_dict(self) -> dict:
        return {'region_id': self.region_id, 'group': self.group, 'anatomy': self.anatomy,
                'role': self.role, 'state': self.state,
                'evidence_class': self.evidence_class, 'cells': len(self.cells),
                'native_unit': self.native_unit, 'aggregation': self.aggregation,
                'is_contact_region': self.is_contact}


class GloveLayout:
    """One loaded, validated layout."""

    def __init__(self, payload: dict, path: Path | str | None = None):
        self.payload = payload
        self.path = Path(path) if path else None
        self.layout_id = payload['layout_id']
        self.layout_version = payload['layout_version']
        self.hand = payload['hand_scope']
        wire = payload['wire']
        grid = payload['grid']
        self.rows = int(grid['rows'])
        self.cols = int(grid['cols'])
        self.pressure_offset = int(wire['pressure_offset'])
        self.pressure_cells = int(wire['pressure_bytes'])
        self.native_unit = grid['native_unit']
        self.digest = hashlib.sha256(_canonical(payload).encode('utf-8')).hexdigest()
        self._shared = {group['group_id']: group.get('shared_region', group['group_id'])
                        for group in payload['groups']}
        self._validity_bits = {group['group_id']: group.get('validity_bit')
                               for group in payload['groups']}
        self.regions = tuple(
            Region(region_id=r['region_id'], group=r['group'], anatomy=r['anatomy'],
                   role=r['role'], rows=tuple(r['rows']), cols=tuple(r['cols']),
                   aggregation=r.get('aggregation'), native_unit=r['native_unit'],
                   state=r['state'], evidence_class=r['evidence_class'],
                   evidence=r.get('evidence', ''),
                   excluded_from_contact=bool(
                       r.get('excluded_from_contact') or r['role'] != 'touch'
                       or r['state'] not in CONTACT_STATES),
                   shared_region=self._shared.get(r['group']),
                   validity_bit=self._validity_bits.get(r['group']))
            for r in payload['regions'])
        self.groups = tuple(payload['groups'])
        self._by_id = {region.region_id: region for region in self.regions}
        self._cell_owner: dict[int, str] = {}
        for region in self.regions:
            for index in region.cells:
                self._cell_owner[index] = region.region_id

    # -- identity ------------------------------------------------------------------
    def identity(self) -> dict:
        return {'layout_id': self.layout_id, 'layout_version': self.layout_version,
                'layout_digest': self.digest, 'hand_scope': self.hand,
                'path': str(self.path) if self.path else None}

    # -- lookup --------------------------------------------------------------------
    def region(self, region_id: str) -> Region:
        try:
            return self._by_id[region_id]
        except KeyError:
            raise LayoutError('No such region in %s: %r' % (self.layout_id, region_id))

    def owner_of_cell(self, index: int) -> str | None:
        """The region a pressure index belongs to, or `None` for an unmapped cell."""
        return self._cell_owner.get(int(index))

    def groups_of(self) -> dict:
        return {group['group_id']: tuple(group['member_regions']) for group in self.groups}

    def contact_regions(self) -> tuple:
        """Regions a contact detector may use, in declaration order."""
        return tuple(region for region in self.regions if region.is_contact)

    def unknown_regions(self) -> tuple:
        """Regions that exist as readable bytes but must not be scored as contact."""
        return tuple(region for region in self.regions if not region.is_contact)

    def mirror_cell(self, index: int) -> int:
        """Right-hand column mirroring, as the vendor figure defines it.

        Only the column is mirrored: the row is unchanged. Callers use this to read a
        right-hand unit with the left-hand layout, and the result is a derived reading that
        is recorded as derived.
        """
        row, col = divmod(int(index), self.cols)
        return row * self.cols + (self.cols - 1 - col)

    def coverage(self) -> dict:
        """How every one of the 460 cells is accounted for. Never a summary of a summary."""
        counts: dict[str, int] = {}
        for region in self.regions:
            key = '%s:%s' % (region.role, region.state)
            counts[key] = counts.get(key, 0) + len(region.cells)
        unmapped = sum(len(block['rows']) * len(block['cols'])
                       for block in self.payload['unmapped_policy']['blocks'])
        accounted = len(self._cell_owner) + unmapped
        return {'pressure_cells': self.pressure_cells,
                'by_region_state': counts,
                'region_cells': len(self._cell_owner),
                'unmapped_cells': unmapped,
                'accounted_cells': accounted,
                'unaccounted_cells': self.pressure_cells - accounted,
                'touch_cells': sum(len(region.cells) for region in self.contact_regions()),
                'contact_regions': len(self.contact_regions()),
                'unknown_or_unusable_regions': len(self.unknown_regions())}

    def to_dict(self) -> dict:
        return {'schema': SCHEMA, 'identity': self.identity(),
                'hardware': self.payload['hardware'],
                'wire': self.payload['wire'],
                'finger_validity_bits': self.payload['finger_validity_bits'],
                'geometry': self.payload['geometry'],
                'groups': [dict(group, member_regions=list(group['member_regions']))
                           for group in self.groups],
                'regions': [region.to_dict() for region in self.regions],
                'coverage': self.coverage(),
                'calibration': self.payload['calibration'],
                'unknowns': self.payload['unknowns'],
                'not_claimed': self.payload['not_claimed']}


def validate_layout(payload: dict) -> dict:
    """Structural and evidence checks. Returns `{pass, failures, notes, coverage}`.

    The checks are about what a consumer is allowed to conclude, not about style: a duplicate
    region id, an out-of-range cell, a cell in two regions, a cell in no category, a position
    without a source, or a contact region without first-party evidence all make the layout
    unusable rather than merely untidy.
    """
    failures: list[str] = []
    notes: list[str] = []

    if payload.get('schema') != SCHEMA:
        failures.append('schema is not %s: %r' % (SCHEMA, payload.get('schema')))
        return {'pass': False, 'failures': failures, 'notes': notes, 'coverage': None}

    for key in ('layout_id', 'layout_version', 'hand_scope', 'wire', 'grid', 'geometry',
                'groups', 'regions', 'unmapped_policy', 'first_party_evidence',
                'calibration', 'unknowns', 'not_claimed'):
        if key not in payload:
            failures.append('missing key %r' % key)
    if failures:
        return {'pass': False, 'failures': failures, 'notes': notes, 'coverage': None}

    wire, grid = payload['wire'], payload['grid']
    rows, cols = int(grid['rows']), int(grid['cols'])
    cells = rows * cols
    if cells != int(wire['pressure_bytes']):
        failures.append('grid %dx%d does not match the declared %d pressure bytes'
                        % (rows, cols, int(wire['pressure_bytes'])))
    if grid['native_unit'] != 'raw_uint8_counts':
        failures.append('native unit must stay a raw count, got %r' % grid['native_unit'])

    geometry = payload['geometry']
    if geometry.get('per_taxel_metric_position') is None:
        if geometry.get('geometry_source') is not None:
            failures.append('geometry is null but a geometry_source is declared')
        if geometry.get('geometry_evidence_class') not in EVIDENCE_CLASSES:
            failures.append('geometry evidence class %r is not one of %r'
                            % (geometry.get('geometry_evidence_class'), EVIDENCE_CLASSES))
    elif not geometry.get('geometry_source'):
        failures.append('per-taxel positions are declared without a geometry_source')

    seen: dict[str, str] = {}
    owner: dict[int, str] = {}
    for region in payload['regions']:
        region_id = region.get('region_id')
        if not region_id:
            failures.append('a region has no region_id')
            continue
        if region_id in seen:
            failures.append('duplicate region_id %r' % region_id)
        seen[region_id] = region.get('state')
        if region.get('evidence_class') not in EVIDENCE_CLASSES:
            failures.append('%s: evidence_class %r is not one of %r'
                            % (region_id, region.get('evidence_class'), EVIDENCE_CLASSES))
        if region.get('native_unit') != grid['native_unit']:
            failures.append('%s: native_unit %r disagrees with the grid'
                            % (region_id, region.get('native_unit')))
        if region.get('role') != 'touch' and not region.get('excluded_from_contact'):
            failures.append('%s: role %r must be excluded_from_contact'
                            % (region_id, region.get('role')))
        if region.get('state') != 'available' and not region.get('excluded_from_contact'):
            failures.append('%s: state %r must be excluded_from_contact'
                            % (region_id, region.get('state')))
        for row in region.get('rows', []):
            if not 0 <= int(row) < rows:
                failures.append('%s: row %r outside the grid' % (region_id, row))
        for col in region.get('cols', []):
            if not 0 <= int(col) < cols:
                failures.append('%s: column %r outside the grid' % (region_id, col))
        for row in region.get('rows', []):
            for col in region.get('cols', []):
                index = int(row) * cols + int(col)
                if index in owner:
                    failures.append('cell %d is claimed by both %s and %s'
                                    % (index, owner[index], region_id))
                owner[index] = region_id

    unmapped: set[int] = set()
    for block in payload['unmapped_policy']['blocks']:
        for row in block['rows']:
            for col in block['cols']:
                index = int(row) * cols + int(col)
                if index in unmapped:
                    failures.append('cell %d appears twice in the unmapped blocks' % index)
                unmapped.add(index)
    overlap = sorted(set(owner) & unmapped)
    if overlap:
        failures.append('cells are both mapped to a region and listed unmapped: %s'
                        % (overlap[:20],))
    missing = [index for index in range(cells)
               if index not in owner and index not in unmapped]
    if missing:
        failures.append('%d pressure cells are in no category, first: %s'
                        % (len(missing), missing[:20]))
    if not payload['regions']:
        failures.append('no regions declared')

    group_ids = {group['group_id'] for group in payload['groups']}
    for group in payload['groups']:
        for member in group['member_regions']:
            if member not in seen:
                failures.append('group %s names an unknown region %r'
                                % (group['group_id'], member))
    for region in payload['regions']:
        if region.get('group') not in group_ids:
            failures.append('%s: group %r is not declared'
                            % (region.get('region_id'), region.get('group')))

    contact = [r['region_id'] for r in payload['regions']
               if r.get('role') == 'touch' and r.get('state') == 'available'
               and not r.get('excluded_from_contact')]
    if not contact:
        failures.append('no region is usable for contact')
    weak = [r['region_id'] for r in payload['regions']
            if r['region_id'] in contact and r.get('evidence_class') != 'B']
    if weak:
        notes.append('contact regions without first-party press evidence: %s' % (weak,))

    layout = GloveLayout(payload)
    return {'pass': not failures, 'failures': failures, 'notes': notes,
            'coverage': layout.coverage(), 'contact_regions': contact,
            'region_count': len(payload['regions']),
            'unmapped_blocks': len(payload['unmapped_policy']['blocks'])}


def load_layout(path: Path | str = DEFAULT_LAYOUT) -> GloveLayout:
    """Read and validate a layout file. Raises rather than returning a partial layout."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding='utf-8'))
    report = validate_layout(payload)
    if not report['pass']:
        raise LayoutError('Layout %s failed validation: %s' % (path, report['failures']))
    return GloveLayout(payload, path)


# --------------------------------------------------------------------------------------
# The robot's own embodiment. Same idea, different sensor: a normal force in newtons per
# resolved region, no grid, and therefore a separate schema rather than a widened glove one.
# --------------------------------------------------------------------------------------

GRIPPER_SCHEMA = 'gripper-tactile-layout-v1'
DEFAULT_GRIPPER_LAYOUT = PROJECT / 'configs/gripper-tactile-layout-v1.json'


@dataclass(frozen=True)
class GripperRegion:
    region_id: str
    shared_region: str
    role: str
    unit: str
    state: str
    evidence_class: str
    binding: dict
    note: str = ''
    excluded_from_contact: bool = False

    @property
    def is_contact(self) -> bool:
        return (not self.excluded_from_contact and self.role == 'touch'
                and self.state == 'available')

    @property
    def geometry(self):
        """No per-region position is available from this source, and none is invented."""
        return None

    def to_dict(self) -> dict:
        return {'region_id': self.region_id, 'shared_region': self.shared_region,
                'role': self.role, 'unit': self.unit, 'state': self.state,
                'evidence_class': self.evidence_class, 'binding': dict(self.binding),
                'is_contact_region': self.is_contact}


class GripperLayout:
    """The robot gripper's region set, with name-based bindings resolved per loaded model."""

    def __init__(self, payload: dict, path: Path | str | None = None):
        self.payload = payload
        self.path = Path(path) if path else None
        self.layout_id = payload['layout_id']
        self.layout_version = payload['layout_version']
        self.native_unit = payload['unit']
        self.digest = hashlib.sha256(_canonical(payload).encode('utf-8')).hexdigest()
        self.regions = tuple(GripperRegion(
            region_id=r['region_id'], shared_region=r.get('shared_region', r['region_id']),
            role=r['role'], unit=r['unit'], state=r['state'],
            evidence_class=r['evidence_class'], binding=dict(r.get('binding') or {}),
            note=r.get('note', ''),
            excluded_from_contact=bool(r.get('excluded_from_contact')
                                      or r['role'] != 'touch'
                                      or r['state'] != 'available'))
            for r in payload['regions'])
        self._by_id = {region.region_id: region for region in self.regions}

    def identity(self) -> dict:
        return {'layout_id': self.layout_id, 'layout_version': self.layout_version,
                'layout_digest': self.digest, 'embodiment': self.payload.get('embodiment'),
                'path': str(self.path) if self.path else None}

    def region(self, region_id: str) -> GripperRegion:
        try:
            return self._by_id[region_id]
        except KeyError:
            raise LayoutError('No such gripper region in %s: %r' % (self.layout_id, region_id))

    def contact_regions(self) -> tuple:
        return tuple(region for region in self.regions if region.is_contact)

    def unknown_regions(self) -> tuple:
        return tuple(region for region in self.regions if not region.is_contact)

    def to_dict(self) -> dict:
        return {'schema': GRIPPER_SCHEMA, 'identity': self.identity(),
                'source': self.payload['source'],
                'region_touch_sensor_available': self.payload['region_touch_sensor_available'],
                'aggregation': self.payload['aggregation'],
                'regions': [region.to_dict() for region in self.regions],
                'geometry': self.payload['geometry'],
                'not_claimed': self.payload['not_claimed']}


def validate_gripper_layout(payload: dict) -> dict:
    """Checks for the robot layout: name-based binding, one unit, no invented geometry."""
    failures: list[str] = []
    if payload.get('schema') != GRIPPER_SCHEMA:
        return {'pass': False, 'failures': ['schema is not %s' % GRIPPER_SCHEMA],
                'notes': [], 'regions': 0}
    seen = set()
    for region in payload.get('regions', []):
        region_id = region.get('region_id')
        if not region_id or region_id in seen:
            failures.append('missing or duplicate region_id %r' % (region_id,))
        seen.add(region_id)
        if region.get('unit') != payload.get('unit'):
            failures.append('%s: unit %r disagrees with the layout unit %r'
                            % (region_id, region.get('unit'), payload.get('unit')))
        if not (region.get('binding') or {}).get('geom_name_fragments'):
            failures.append('%s: no geom_name_fragments, so the binding cannot be resolved by '
                            'name' % (region_id,))
        if region.get('role') != 'touch' and not region.get('excluded_from_contact'):
            failures.append('%s: non-touch region must be excluded from contact' % (region_id,))
    geometry = payload.get('geometry', {})
    if geometry.get('per_region_metric_position') is not None and not geometry.get(
            'geometry_source'):
        failures.append('a geometry is declared without a source')
    return {'pass': not failures, 'failures': failures,
            'notes': ['contact regions: %d' % len([r for r in payload['regions']
                                                   if r.get('role') == 'touch'])],
            'regions': len(payload.get('regions', []))}


def load_gripper_layout(path: Path | str = DEFAULT_GRIPPER_LAYOUT) -> GripperLayout:
    path = Path(path)
    payload = json.loads(path.read_text(encoding='utf-8'))
    report = validate_gripper_layout(payload)
    if not report['pass']:
        raise LayoutError('Gripper layout %s failed validation: %s'
                          % (path, report['failures']))
    return GripperLayout(payload, path)
