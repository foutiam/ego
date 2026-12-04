"""Independent robot contact labels: no contact / target contact / non-target contact.

G4-T needs a contact label for *robot* data that is independent of the human glove and of
any learned model, so that a cross-domain probe can be judged against something other than
its own predictions. The simulator is that independent source: it knows which geoms are
touching, and it knows which object the task is about. Nothing here is derived from the
depth model, from a policy's actions or from the glove.

The three classes are defined as a partition, and the partition is what makes the labels
checkable:

- `non_target_contact` — at least one contact pair involving a non-target body.
- `target_contact` — at least one contact pair involving a target body and no non-target
  pair. Target wins over non-target only when they do not co-occur; when both occur the
  step is `target_contact` and the co-occurrence is recorded, because a step where the
  hand touches both the object and the table is still a step with target contact.
- `no_contact` — no contact pair at all.

What this module refuses to do:

- **It never treats "no contact recorded" as "no contact happened"** when the observation
  is unusable. A step whose contact list could not be read is `unknown`, which is a
  separate outcome from `no_contact`, and the QC counts it.
- **It never infers contact from proximity alone.** Proximity is a different label with a
  different error model; if it is used it must be recorded as a separate
  `position_source`, and a step labelled from proximity is not the same evidence as a step
  labelled from the simulator's own contact list.
- **It never labels a surface as entirely non-contacting.** A step says what was observed
  at that step; "uncontacted" is not a global negative label.

The producer side is specified, not implemented here: `docs/transparent-depth/`
`ROBOT_CONTACT_LABEL_PROTOCOL.md` names the exact robosuite calls and the exclusion rules,
and this module is the part that turns a recorded contact list into labels, so the
classification can be tested without a simulator.
"""
from __future__ import annotations

from collections import Counter

LABEL_CLASSES = ('no_contact', 'target_contact', 'non_target_contact')
UNKNOWN_LABEL = 'unknown'

# Where a label's contact evidence came from. Recorded per step, because two labels with
# the same value but different sources are not the same evidence.
POSITION_SOURCES = ('simulator_contact', 'surface_projected', 'model_derived')


def robot_contact_pairs(contact_pairs, robot_bodies):
    """Only pairs the *robot* is part of count as a robot contact.

    Measured need (2026-09-21, LIBERO `libero_spatial`): a bowl resting on the table
    produces `('table', 'akita_black_bowl_1_main')` at every step from physics alone.
    Classifying that as a target contact labels an idle arm as "touching the object", which
    would have made 85 of 87 steps of a scripted episode "target contact" while the end
    effector never moved. The label is therefore restricted to pairs with at least one body
    of the robot, and the scene-only pairs are reported separately by the producer instead
    of being folded into a class.

    `robot_bodies` is a set of sim body names taken from the robot's own naming prefix, so
    the filter is a property of the model, not of what happened to be touched.
    """
    robot = {str(name) for name in robot_bodies}
    return [(str(one), str(other)) for one, other in contact_pairs
            if str(one) in robot or str(other) in robot]


def label_step(contact_pairs, target_bodies, *, source='simulator_contact',
               observation_valid=True) -> dict:
    """Label one step from its contact pairs.

    `contact_pairs` is a list of `(body_a, body_b)` name pairs as the simulator reports
    them. `target_bodies` is the set of body names that belong to the task's target
    object. Returns the class plus the evidence that decided it, so a reader can check the
    decision instead of trusting the label.
    """
    if source not in POSITION_SOURCES:
        raise ValueError('unknown position_source %r' % source)
    if not observation_valid:
        return {'label': UNKNOWN_LABEL,
                'unknown_reason': ('the contact list could not be read at this step, so '
                                   'this is not a no-contact observation'),
                'position_source': source, 'contact_pairs': None,
                'target_pairs': None, 'non_target_pairs': None}
    pairs = [(str(one), str(other)) for one, other in contact_pairs]
    target = {str(name) for name in target_bodies}
    target_pairs = [pair for pair in pairs if pair[0] in target or pair[1] in target]
    non_target_pairs = [pair for pair in pairs
                        if not (pair[0] in target or pair[1] in target)]
    if target_pairs:
        label = 'target_contact'
    elif pairs:
        label = 'non_target_contact'
    else:
        label = 'no_contact'
    return {'label': label, 'unknown_reason': None, 'position_source': source,
            'contact_pairs': pairs, 'target_pairs': target_pairs,
            'non_target_pairs': non_target_pairs,
            'co_occurring_target_and_non_target': bool(target_pairs and non_target_pairs),
            'decision_rule': ('target contact wins when a target pair is present; the '
                              'co-occurrence flag records the step where both are')}


def label_episode(steps, target_bodies, *, episode=None, suite=None, task=None,
                  source='simulator_contact') -> dict:
    """Label every step of one episode and report the support for each class.

    `steps` is a list of `{'step': int, 'contact_pairs': [...], 'observation_valid': bool}`.
    The per-class support is reported because the three-class partition is only usable if
    all three classes actually occur: a probe cannot be asked to separate what the labels
    never distinguish.
    """
    rows = []
    for entry in steps:
        labelled = label_step(entry.get('contact_pairs') or [],
                              target_bodies,
                              source=entry.get('position_source', source),
                              observation_valid=entry.get('observation_valid', True))
        labelled['step'] = entry.get('step')
        rows.append(labelled)
    counts = Counter(row['label'] for row in rows)
    runs = []
    for row in rows:
        if runs and runs[-1]['label'] == row['label']:
            runs[-1]['last_step'] = row['step']
            runs[-1]['frames'] += 1
        else:
            runs.append({'label': row['label'], 'first_step': row['step'],
                         'last_step': row['step'], 'frames': 1})
    return {
        'episode': episode, 'suite': suite, 'task': task,
        'target_bodies': sorted(str(name) for name in target_bodies),
        'position_source': source,
        'steps': rows,
        'counts': {name: counts.get(name, 0) for name in LABEL_CLASSES},
        'unknown_steps': counts.get(UNKNOWN_LABEL, 0),
        'transitions': max(0, len(runs) - 1),
        'runs': runs,
        'co_occurring_steps': sum(1 for row in rows
                                  if row.get('co_occurring_target_and_non_target')),
        'not_a_surface_negative': ('a step records what was observed at that step; '
                                   'uncontacted bodies are not labelled as non-contacting '
                                   'everywhere'),
    }


def qc(episode_reports) -> dict:
    """What a usable label set has to satisfy, checked rather than assumed.

    The checks are about *support*, not about accuracy: nothing here can show that the
    labels are right, only that all three classes exist and that the unknown steps are
    accounted for instead of being folded into `no_contact`.
    """
    findings = []
    totals = Counter()
    for report in episode_reports:
        for name in LABEL_CLASSES:
            totals[name] += report['counts'][name]
        totals[UNKNOWN_LABEL] += report['unknown_steps']
        if report['unknown_steps']:
            findings.append({'episode': report['episode'], 'class': UNKNOWN_LABEL,
                             'count': report['unknown_steps'],
                             'note': 'unreadable contact observations, kept separate from '
                                     'no_contact'})
    missing = [name for name in LABEL_CLASSES if not totals[name]]
    if missing:
        findings.append({'class': missing, 'count': 0,
                         'note': 'a class with no support cannot be used to judge a '
                                 'probe that is supposed to separate it'})
    return {'pass': not missing, 'missing_classes': missing, 'totals': dict(totals),
            'episodes': len(episode_reports),
            'findings': findings,
            'allowed_claim': ('all three contact classes occur in this label set, so it '
                              'can support a three-class comparison'),
            'not_claimed': ['that the labels are correct: the QC counts support, and '
                            'independence is argued from the source, not measured here']}


# Where a label's contact evidence came from. Recorded per step, because two labels with
# the same value but different sources are not the same evidence.
POSITION_SOURCES = ('simulator_contact', 'surface_projected', 'model_derived')
