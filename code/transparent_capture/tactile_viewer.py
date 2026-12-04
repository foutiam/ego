"""One offline viewer for both tactile sources: the real glove and the simulated hand.

This is deliberately *not* part of the capture station's web page. The station is a live
device UI and another workstream owns it; this is an offline consumer of already-recorded
observation streams, so it can be run against a session, a simulation, or both at once without
touching the station.

What it shows, for every region: the identity it was bound by, how that identity was
established (evidence class), which shared anatomical name it maps to, the unit, the raw value
range, the contact and validity states, and every contact transition with a timestamp. The same
code path renders both sources, which is the point: if the two ever needed different readers,
the interface would not be shared.

Three claims it refuses to make:

* **No geometry is drawn from nothing.** The layouts carry no per-region position, so the
  schematic hand is labelled as a schematic and no coordinate is printed for a region.
* **No interpolation is presented as resolution.** The spacing between samples is reported as
  the gaps that were recorded, never as the sensor's own time resolution.
* **A failed time alignment is a result, not an error to hide.** Regions that cannot be paired
  are listed with the reason.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .tactile_observation import align_streams

SCHEMATIC_BANNER = ('Schematic region map. The layouts carry no per-region position, so no '
                    'coordinate is drawn or printed: each box is a region identity, not a '
                    'place on the hand.')

STATE_STYLE = {'on': '#1a7f37', 'off': '#c9ced6', 'unknown': '#e4b300', 'unusable': '#8b949e'}


def _median(values):
    ordered = sorted(values)
    if not ordered:
        return None
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


class TactileViewer:
    """Reads one observation stream and reports what is in it, from any source."""

    def __init__(self, layout, records, header=None, title=None):
        self.layout = layout
        self.records = list(records)
        self.header = dict(header or {})
        self.title = title or str(self.header.get('source_kind', 'observations'))
        self._by_region: dict[str, list] = {}
        for record in self.records:
            self._by_region.setdefault(record.get('region_id'), []).append(record)

    # -- facts about the stream ------------------------------------------------------
    def sources(self) -> list:
        return sorted({record.get('source_kind') for record in self.records})

    def region_ids(self) -> list:
        return sorted(self._by_region)

    def regions(self) -> list:
        """One summary row per region, in the layout's declaration order where possible."""
        declared = [region.region_id for region in getattr(self.layout, 'regions', ())]
        ordered = [region_id for region_id in declared if region_id in self._by_region]
        ordered += [region_id for region_id in self.region_ids() if region_id not in declared]
        rows = []
        for region_id in ordered:
            group = self._by_region[region_id]
            values = [record['value'] for record in group if record.get('value') is not None]
            contacts = Counter(record.get('contact_state') for record in group)
            validity = Counter(record.get('validity') for record in group)
            stamps = [record['timestamp'] for record in group
                      if record.get('timestamp') is not None]
            try:
                region = self.layout.region(region_id)
                unusable = not region.is_contact
            except Exception:                        # noqa: BLE001 - absence is reported
                unusable = False
            rows.append({
                'region_id': region_id,
                'shared_region': group[0].get('shared_region'),
                'role': group[0].get('role'),
                'evidence_class': group[0].get('evidence_class'),
                'unit': group[0].get('unit'),
                'records': len(group),
                'contact_on': contacts.get('on', 0),
                'contact_off': contacts.get('off', 0),
                'contact_unknown': contacts.get('unknown', 0),
                'valid': validity.get('valid', 0),
                'missing': validity.get('missing', 0),
                'unknown': validity.get('unknown', 0),
                'value_min': min(values) if values else None,
                'value_max': max(values) if values else None,
                'value_median': _median(values),
                'first_timestamp': min(stamps) if stamps else None,
                'last_timestamp': max(stamps) if stamps else None,
                'unusable_region': unusable,
            })
        return rows

    def transitions(self, region_id=None, limit=60) -> list:
        """Every contact-state change, in timestamp order, taken from the records themselves."""
        events = []
        for name, group in sorted(self._by_region.items()):
            if region_id and name != region_id:
                continue
            ordered = sorted(group, key=lambda record: (record.get('timestamp') is None,
                                                        record.get('timestamp') or 0))
            previous = None
            for record in ordered:
                state = record.get('contact_state')
                if state != previous:
                    events.append({'region_id': name, 'contact_state': state,
                                   'timestamp': record.get('timestamp'),
                                   'value': record.get('value'),
                                   'unit': record.get('unit'),
                                   'validity': record.get('validity'),
                                   'sequence': record.get('sequence')})
                    previous = state
        return events[:limit]

    def intervals(self) -> dict:
        """The recorded gaps between samples, reported as gaps and not as a rate."""
        stamps = sorted({record['timestamp'] for record in self.records
                         if record.get('timestamp') is not None})
        gaps = [round(b - a, 6) for a, b in zip(stamps, stamps[1:])]
        return {'distinct_timestamps': len(stamps),
                'gap_min_s': min(gaps) if gaps else None,
                'gap_median_s': _median(gaps) if gaps else None,
                'gap_max_s': max(gaps) if gaps else None,
                'not_a_sensor_rate': ('the observed spacing is the spacing of the recorded '
                                      "samples; the sensor's own sample interval is not "
                                      'established by this stream')}

    # -- renderings ------------------------------------------------------------------
    def report(self) -> dict:
        return {'title': self.title,
                'sources': self.sources(),
                'layout': self.layout.identity(),
                'header': self.header,
                'regions': self.regions(),
                'transitions': self.transitions(),
                'record_intervals': self.intervals(),
                'records': len(self.records),
                'schema': self.records[0].get('schema') if self.records else None,
                'schematic_banner': SCHEMATIC_BANNER,
                'claim_boundary': ('this report describes recorded observations; it is not a '
                                   'calibration, not a force measurement and not a success '
                                   'rate')}

    def text_report(self) -> str:
        lines = ['== %s ==' % self.title,
                 'sources: %s' % (', '.join(self.sources()) or 'none'),
                 'records: %d' % len(self.records),
                 'layout: %s v%s (%s)' % (self.layout.identity()['layout_id'],
                                          self.layout.identity()['layout_version'],
                                          (self.layout.identity()['layout_digest'] or '')[:12])]
        intervals = self.intervals()
        lines.append('sample spacing: n=%d min=%s median=%s max=%s  (no sensor rate claimed)'
                     % (intervals['distinct_timestamps'], intervals['gap_min_s'],
                        intervals['gap_median_s'], intervals['gap_max_s']))
        lines.append('')
        lines.append('%-32s %-14s %-6s %-6s %7s %8s %8s %8s' %
                     ('region', 'shared', 'class', 'unit', 'records', 'on', 'off', 'unk'))
        for row in self.regions():
            lines.append('%-32s %-14s %-6s %-6s %7d %8d %8d %8d' % (
                row['region_id'], row['shared_region'] or '-', row['evidence_class'] or '-',
                row['unit'] or '-', row['records'], row['contact_on'], row['contact_off'],
                row['contact_unknown']))
        lines.append('')
        lines.append('contact transitions (%d):' % len(self.transitions()))
        for event in self.transitions():
            value = 'null' if event['value'] is None else '%.4f' % event['value']
            lines.append('  t=%-10s %-32s %-8s value=%-10s %s' % (
                event['timestamp'], event['region_id'], event['contact_state'], value,
                event['unit']))
        lines.append('')
        lines.append(SCHEMATIC_BANNER)
        return '\n'.join(lines) + '\n'

    def write_json(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.report(), indent=1, sort_keys=True, ensure_ascii=False)
                        + '\n', encoding='utf-8')
        return path

    def write_text(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.text_report(), encoding='utf-8')
        return path


def _escape(text) -> str:
    return (str(text).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'))


def _state_colour(row) -> str:
    if row['unusable_region']:
        return STATE_STYLE['unusable']
    if row['contact_on']:
        return STATE_STYLE['on']
    if row['records'] and row['contact_unknown'] == row['records']:
        return STATE_STYLE['unknown']
    if row['contact_off']:
        return STATE_STYLE['off']
    return STATE_STYLE['unknown']


def _svg_panel(viewer: TactileViewer) -> str:
    """A schematic map: one box per region, arranged by shared name, never by position."""
    rows = viewer.regions()
    columns = []
    for row in rows:
        name = row['shared_region'] or row['region_id']
        if name not in columns:
            columns.append(name)
    per_column = {}
    for row in rows:
        per_column.setdefault(row['shared_region'] or row['region_id'], []).append(row)
    width = 40 + 150 * max(1, len(columns))
    height = 60 + 34 * max([len(values) for values in per_column.values()] or [1])
    parts = ['<svg width="%d" height="%d" role="img">' % (width, height)]
    for column_index, name in enumerate(columns):
        x = 20 + column_index * 150
        parts.append('<text x="%d" y="16" font-size="11" fill="#333">%s</text>'
                     % (x, _escape(name)))
        for row_index, row in enumerate(per_column[name]):
            y = 26 + row_index * 34
            value = '' if row['value_median'] is None else '%.3f' % row['value_median']
            parts.append(
                '<g><rect x="%d" y="%d" width="134" height="28" rx="4" fill="%s" '
                'stroke="#333" stroke-width="0.6"/>'
                '<text x="%d" y="%d" font-size="10" fill="#fff">%s</text>'
                '<text x="%d" y="%d" font-size="10" fill="#fff">on %d / off %d / unk %d  %s %s'
                '</text></g>' % (
                    x, y, _state_colour(row), x + 5, y + 12,
                    _escape(row['region_id'][-26:]), x + 5, y + 24, row['contact_on'],
                    row['contact_off'], row['contact_unknown'], value, row['unit'] or ''))
    parts.append('</svg>')
    return ''.join(parts)


def _region_table(viewer: TactileViewer) -> str:
    head = ('<tr><th>region</th><th>shared</th><th>class</th><th>unit</th><th>records</th>'
            '<th>on</th><th>off</th><th>unknown</th><th>status</th>'
            '<th>valid/missing/unknown</th><th>value min</th><th>value median</th>'
            '<th>value max</th><th>position</th></tr>')
    body = []
    for row in viewer.regions():
        body.append(
            '<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%d</td><td>%d</td><td>%d</td>'
            '<td>%d</td><td>%s</td><td>%d/%d/%d</td><td>%s</td><td>%s</td><td>%s</td>'
            '<td>none (layout carries no position)</td></tr>' % (
                _escape(row['region_id']), _escape(row['shared_region']), row['evidence_class'],
                row['unit'], row['records'], row['contact_on'], row['contact_off'],
                row['contact_unknown'],
                'unusable region' if row['unusable_region'] else 'usable',
                row['valid'], row['missing'], row['unknown'],
                'null' if row['value_min'] is None else '%.4f' % row['value_min'],
                'null' if row['value_median'] is None else '%.4f' % row['value_median'],
                'null' if row['value_max'] is None else '%.4f' % row['value_max']))
    return '<table>%s%s</table>' % (head, ''.join(body))


def _transitions_table(viewer: TactileViewer) -> str:
    body = []
    for event in viewer.transitions():
        body.append('<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>' % (
            event['timestamp'], _escape(event['region_id']), event['contact_state'],
            'null' if event['value'] is None else '%.4f' % event['value'],
            _escape(event['unit'])))
    return ('<table><tr><th>t (s)</th><th>region</th><th>state</th><th>value</th><th>unit</th>'
            '</tr>%s</table>' % ''.join(body))


def _panel_html(viewer: TactileViewer) -> list:
    identity = viewer.layout.identity()
    return ['<section><h2>%s</h2>' % _escape(viewer.title),
            '<p class="meta">source kinds: %s &middot; records: %d &middot; layout %s v%s '
            '&middot; digest %s &middot; evidence class %s</p>'
            % (_escape(', '.join(viewer.sources())), len(viewer.records),
               _escape(identity['layout_id']), _escape(identity['layout_version']),
               _escape((identity['layout_digest'] or '')[:12]),
               _escape(getattr(viewer.layout, 'evidence_class', 'n/a'))),
            '<p class="banner">%s</p>' % _escape(SCHEMATIC_BANNER),
            _svg_panel(viewer),
            '<h3>Regions</h3>', _region_table(viewer),
            '<h3>Contact transitions</h3>', _transitions_table(viewer),
            '</section>']


def render_html(viewers, path, title, alignment=None) -> Path:
    """One self-contained page. The same function renders real and simulated streams."""
    parts = ['<!doctype html><html><head><meta charset="utf-8"><title>%s</title>'
             % _escape(title),
             '<style>body{font-family:system-ui,Segoe UI,Arial;margin:24px;color:#222}'
             'table{border-collapse:collapse;margin:8px 0 20px;font-size:12px}'
             'th,td{border:1px solid #ccc;padding:3px 6px;text-align:left}'
             'th{background:#f2f2f2}h2{margin-top:32px}h3{margin-bottom:4px}'
             '.meta{color:#555;font-size:12px}'
             '.banner{background:#fff8d6;border:1px solid #e0c860;padding:6px 8px;'
             'font-size:12px;border-radius:4px}'
             '.refused{background:#ffecec;border:1px solid #e0a0a0;padding:6px 8px;'
             'font-size:12px;border-radius:4px}</style></head><body>',
             '<h1>%s</h1>' % _escape(title),
             '<p class="meta">Rendered offline by transparent_capture.tactile_viewer. '
             'It is not part of the capture station and it opens no device.</p>']
    for viewer in viewers:
        parts.extend(_panel_html(viewer))
    if alignment is not None:
        parts.extend(_alignment_html(alignment))
    parts.append('</body></html>')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(parts), encoding='utf-8')
    return path


def _alignment_html(alignment: dict) -> list:
    parts = ['<section><h2>Time alignment between the two sources</h2>',
             '<p class="meta">tolerance %s s &middot; %d pairs &middot; %d refusals</p>'
             % (alignment['tolerance_s'], len(alignment['pairs']),
                len(alignment['refused']))]
    for refusal in alignment['refused']:
        parts.append('<p class="refused">refused %s: %s</p>'
                     % (_escape(refusal.get('region')), _escape(refusal.get('reason'))))
    rows = ''.join(
        '<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>'
        % (_escape(pair['region']), pair['timestamp'],
           'null' if pair['left_value'] is None else '%.4f' % pair['left_value'],
           _escape(pair['left_unit']),
           'null' if pair['right_value'] is None else '%.4f' % pair['right_value'],
           _escape(pair['right_unit']), pair['delta_s'])
        for pair in alignment['pairs'][:40])
    parts.append('<table><tr><th>region</th><th>t (s)</th><th>left value</th><th>left unit</th>'
                 '<th>right value</th><th>right unit</th><th>delta (s)</th></tr>%s</table>' % rows)
    parts.append('<p class="meta">%s</p>' % _escape(alignment['note']))
    parts.append('<p class="meta">%s</p>'
                 % _escape(alignment['not_a_synchronisation_claim']))
    parts.append('</section>')
    return parts


def compare_streams(left: TactileViewer, right: TactileViewer, path, *, tolerance_s=0.05,
                    title=None, key='shared_region') -> dict:
    """Render both sources into one page and report the alignment verdict.

    This is the `same consumer, two sources` check: the page is produced by one call, the pairs
    come from a stated tolerance, and every region that could not be paired is printed with its
    reason instead of being dropped or approximated.
    """
    alignment = align_streams(left.records, right.records, tolerance_s=tolerance_s, key=key)
    render_html([left, right], path,
                title or 'Tactile observations: %s and %s' % (left.title, right.title),
                alignment=alignment)
    return {'pairs': len(alignment['pairs']), 'refused': len(alignment['refused']),
            'tolerance_s': tolerance_s, 'key': key, 'page': str(path),
            'refused_detail': alignment['refused'], 'note': alignment['note'],
            'refused_by_reason': alignment['refused_by_reason'],
            'refused_regions': alignment['refused_regions'],
            'same_consumer_for_both_sources': True}
