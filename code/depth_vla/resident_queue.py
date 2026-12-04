"""The resident queue: which authorised job runs next, on which card, and what it cost.

Why this module exists
----------------------
The round's work is a matrix of closed-loop cells, but a session that has to be kept open to run
them is not a plan: this direction has already lost cards to other users between tasks, and the
measured failure mode of a detached launch is not repeatable behaviour that can be trusted twice
without a test. The queue file plus the ledger in this module are the remote side's own control
channel: the worker reads the queue at every job boundary, so a new instruction is applied by
editing one JSON file, never by killing a running job.

Four rules are enforced here rather than described in prose
----------------------------------------------------------
1. **A job starts only if it is `queued` *and* every source it requires is present in the source
   manifest.** A job whose implementation has not been pushed is refused by name and the rest of the
   queue keeps running: an unready dependency holds only its own work, never the whole queue.
2. **A job starts only if its reservation fits the remaining hard budget.** The plan for a card is
   computed by walking its queue in priority order and accumulating reservations against the ledger;
   a job that does not fit is skipped in the plan (not marked, not charged), so a later job that does
   fit still runs and a budget refusal is visible before the run rather than after it.
3. **The ledger is append-only and is never rewritten.** Remaining budget is `hard - sum(rows)`, so a
   failed start is charged the same way a success is, and the accounting cannot be recomputed into a
   different number by editing a document.
4. **Waiting is a recorded state, not a busy loop.** The worker writes a heartbeat with
   `status = RESIDENT_WAITING_FOR_INSTRUCTION` when no job is runnable; no dummy work is generated to
   keep a utilisation number high.

Nothing here loads a model, imports torch or touches a GPU: the selection, the budget arithmetic and
the settlement rules are testable on a CPU.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

SCHEMA = 'round2b-resident-queue-v1'

# The states a job may be in. `queued` is the only state the worker starts; `blocked_on_source`
# and `refused_budget` are recorded outcomes, not instructions to keep retrying.
JOB_STATES = ('queued', 'running', 'done', 'failed', 'blocked_on_source', 'refused_budget',
              'cancelled')

# The counters the hard budgets apply to. Every one must be declared by the queue: a budget that is
# absent cannot be enforced, and "no cap" is a decision that has to be written down.
COUNTED = ('episode_attempts', 'optimizer_updates', 'training_step_attempts', 'readout_fits')

# A job *reserves* against a counter of the same name, except for episodes: the job field is
# `episode_reservation` and the ledger counter is `episode_attempts`. The mapping is named here
# rather than spelled at each use, because the two names are one typo apart and a reservation that
# silently reads as zero is a budget rule that does not exist.
RESERVATION_FIELDS = {'episode_attempts': 'episode_reservation',
                      'optimizer_updates': 'optimizer_updates',
                      'training_step_attempts': 'training_step_attempts',
                      'readout_fits': 'readout_fits'}

# The optional capabilities a job may require of the *running* worker, and the only names a worker
# may claim. A capability is not a source id: a source id says "this implementation has been
# published to the host", while a capability says "the process that will execute this job can do it".
# They are separate because they disagreed once in a way that cost two episodes: on 2026-10-13 the
# manifest declared the visual-condition source while the resident workers still held the previous
# driver in memory, so two cells labelled `dark`/`contact_occluded` ran the normal condition and were
# settled as `done` with no `vision_plan` in their reports and no illumination applied.
DECLARED_CAPABILITIES = ('visual_conditions',)


# The worker's own state names, kept distinct from job states so a supervisor cannot read
# "waiting" as "running".
STATUS_LOADING = 'LOADING_MODEL'
STATUS_RUNNING_JOB = 'RUNNING_JOB'
STATUS_RESIDENT_WAITING = 'RESIDENT_WAITING_FOR_INSTRUCTION'


class QueueError(ValueError):
    """A queue that cannot be executed. Raised by name instead of being partially executed."""


def utc_now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def as_list(value) -> list:
    """`requires_source` and `depends_on` are written as one id or a list of ids."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    return [str(item) for item in value]


def read_json(path):
    path = Path(path)
    if not path.is_file():
        raise QueueError('no such file: %s' % path)
    try:
        # `utf-8-sig` strips a byte-order mark if one is present and is identical to `utf-8`
        # otherwise. The round's state files are written from a Windows session, where the default
        # `Set-Content -Encoding UTF8` prepends a BOM; without this, the first line of the ledger
        # (the opening balance) and the whole source manifest would fail to parse and the accounting
        # would silently restart from the full budget.
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except json.JSONDecodeError as exc:
        raise QueueError('%s is not valid JSON: %s' % (path, exc))



def atomic_write_json(path, body) -> None:
    """Write JSON in one hop: a reader never sees a half-written queue or heartbeat.

    The temporary file is written beside the target (not in /tmp) so the final `os.replace` is a
    same-filesystem rename and therefore atomic.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    text = json.dumps(body, indent=2, sort_keys=False) + '\n'
    with open(temporary, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_queue(path) -> dict:
    """Load and validate the queue. Duplicate ids and unknown states are refused here."""
    body = read_json(path)
    if body.get('schema') != SCHEMA:
        raise QueueError('queue schema is %r, this build reads %r' % (body.get('schema'), SCHEMA))
    budgets = body.get('budgets')
    if not isinstance(budgets, dict):
        raise QueueError('the queue must declare a budgets object')
    for key in COUNTED:
        if key not in budgets:
            raise QueueError('the queue must declare a hard budget for %r' % key)
        if int(budgets[key]) < 0:
            raise QueueError('budget %r must not be negative' % key)
    jobs = body.get('jobs')
    if not isinstance(jobs, list) or not jobs:
        raise QueueError('the queue must carry at least one job')
    seen = set()
    for job in jobs:
        if not isinstance(job, dict):
            raise QueueError('every job must be an object')
        for field in ('job_id', 'card', 'condition', 'role'):
            if job.get(field) in (None, ''):
                raise QueueError('every job must name %r; got %r' % (field, job))
        if job['job_id'] in seen:
            raise QueueError('duplicate job_id %r: two jobs cannot share an identity'
                             % job['job_id'])
        seen.add(job['job_id'])
        if job.get('status') not in JOB_STATES:
            raise QueueError('job %s has status %r; declared states are %s'
                             % (job['job_id'], job.get('status'), ', '.join(JOB_STATES)))
        if int(job.get('episode_reservation') or 0) < 0:
            raise QueueError('job %s has a negative episode reservation' % job['job_id'])
        if int(job.get('optimizer_updates') or 0) < 0:
            raise QueueError('job %s has a negative update reservation' % job['job_id'])
    return body


class Ledger:
    """The append-only accounting the budget rule reads.

    One row per job attempt, written when the attempt settles. `totals()` is the sum of the rows, so
    a refusal to run is a property of the file rather than of a process's memory.
    """

    def __init__(self, path):
        self.path = Path(path)

    def rows(self) -> list:
        if not self.path.is_file():
            return []
        rows = []
        # `utf-8-sig`: the ledger may have been seeded by a Windows writer that prepends a BOM, and
        # a BOM in front of the first row would make the opening balance an unreadable line -- i.e.
        # the budget would silently be the full one again.
        for line in self.path.read_text(encoding='utf-8-sig').splitlines():

            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # A truncated tail row is what a power loss leaves. It is kept by name rather than
                # silently dropped, so `unreadable_rows()` can report it.
                rows.append({'unreadable_line': line[:160]})
        return rows

    def totals(self) -> dict:
        totals = {key: 0 for key in COUNTED}
        for row in self.rows():
            for key in COUNTED:
                totals[key] += int(row.get(key) or 0)
        return totals

    def unreadable_rows(self) -> int:
        return sum(1 for row in self.rows() if 'unreadable_line' in row)

    def jobs_settled(self) -> list:
        return [row.get('job_id') for row in self.rows() if row.get('job_id')]

    def append(self, row) -> dict:
        """Append one settled attempt. The row is written whole, then flushed."""
        row = dict(row)
        row.setdefault('at_utc', utc_now())
        for key in COUNTED:
            row.setdefault(key, 0)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, 'a', encoding='utf-8', newline='\n') as handle:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        return row

    def remaining(self, budgets) -> dict:
        totals = self.totals()
        return {key: int(budgets[key]) - totals[key] for key in COUNTED}


def source_manifest(path) -> dict:
    """The pushed-source manifest: which declared source ids the worktree actually carries."""
    path = Path(path)
    if not path.is_file():
        return {'source_ids': [], 'files': {}, 'note': 'no manifest written yet'}
    return read_json(path)


def missing_sources(job, manifest) -> list:
    """Which of this job's required source ids the manifest does not declare."""
    declared = set(as_list(manifest.get('source_ids')))
    return [name for name in as_list(job.get('requires_source')) if name not in declared]


def reservation_of(job, counter) -> int:
    """How much of `counter` this job reserves, read through the named field mapping."""
    return int(job.get(RESERVATION_FIELDS[counter]) or 0)


def _fits(job, remaining) -> list:
    """Which counters this job would exceed. Empty means it fits."""
    over = []
    for key in COUNTED:
        if reservation_of(job, key) > remaining[key]:
            over.append(key)
    return over



def plan_for_card(queue, ledger, card, manifest, capabilities=None) -> dict:
    """The ordered plan for one card, plus why every job that is *not* in it is out.

    The plan is computed without mutating anything: the same call before and after a job settles
    gives the same answer for the jobs that have not run, which is what makes a refusal inspectable.

    `capabilities` is what the *running* worker can actually do. It is a separate gate from the
    source manifest because the two disagree for exactly one window, and that window produced a real
    failure on 2026-10-13: the manifest declared `R2-SRC-visual-conditions` while the resident
    workers still held the pre-capability driver in memory, so the two queued visual cells were
    selected and settled as `done` although no illumination was ever applied and the report carried
    no `vision_plan` at all. A job that names a capability the running process does not have is
    therefore refused by name here, before a card or an episode is spent on it. `None` means the
    caller does not evaluate capabilities at all (a plan whose refusals are then incomplete, which
    is why the worker always passes its own).
    """
    card = str(card)
    remaining = ledger.remaining(queue['budgets'])
    rows = [row for row in queue['jobs'] if str(row['card']) == card]
    rows.sort(key=lambda row: (int(row.get('priority') or 0), str(row['job_id'])))
    plan, out = [], []
    settled = set(ledger.jobs_settled())
    for job in rows:
        job_id = job['job_id']
        if job.get('status') != 'queued':
            out.append({'job_id': job_id, 'reason': 'status=%s' % job.get('status')})
            continue
        if job_id in settled:
            # A settled attempt is not re-run: its output directory already exists, and running it
            # again would charge a second episode for the same cell.
            out.append({'job_id': job_id, 'reason': 'already_settled'})
            continue
        missing = missing_sources(job, manifest)
        if missing:
            out.append({'job_id': job_id, 'reason': 'requires_source_missing:%s'
                        % ','.join(missing)})
            continue
        if capabilities is not None:
            absent = [name for name in as_list(job.get('requires_capability'))
                      if name not in capabilities]
            if absent:
                out.append({'job_id': job_id, 'reason': 'capability_missing:%s'
                            % ','.join(absent)})
                continue
        over = _fits(job, remaining)
        if over:
            out.append({'job_id': job_id, 'reason': 'budget_exhausted:%s' % ','.join(over)})
            continue
        plan.append(job)
        # Reserve against the remaining budget in the plan's own order, so the second job sees what
        # the first one will have spent: the "reserve before starting" rule applied ahead of the run
        # rather than after it.
        for key in COUNTED:
            remaining[key] -= reservation_of(job, key)

    return {'card': card, 'plan': plan, 'not_in_plan': out,
            'capabilities': None if capabilities is None else sorted(capabilities),
            'remaining_before': ledger.remaining(queue['budgets'])}


def select_next(queue, ledger, card, manifest, capabilities=None):
    """The next runnable job for this card, or (None, plan) with the whole plan attached."""
    plan = plan_for_card(queue, ledger, card, manifest, capabilities)
    job = plan['plan'][0] if plan['plan'] else None
    return job, plan


def write_heartbeat(path, **fields) -> dict:
    """One heartbeat, written atomically, with the timestamp the reader compares against."""
    body = dict(fields)
    body['at_utc'] = utc_now()
    body['at_epoch'] = time.time()
    atomic_write_json(path, body)
    return body


def read_heartbeat(path):
    """(body, age_seconds). A missing heartbeat is reported as missing, not as fresh."""
    path = Path(path)
    if not path.is_file():
        return None, None
    body = read_json(path)
    age = time.time() - float(body.get('at_epoch') or 0.0)
    return body, age


STOP_FLAG = 'STOP_AFTER_CURRENT_JOB'


def stop_flag_path(state_dir) -> Path:
    return Path(state_dir) / STOP_FLAG


def request_stop(state_dir, note='') -> Path:
    """Ask for a safe-boundary pause: the worker finishes the job it holds, then waits.

    This is the only way this direction pauses remote work. Killing a process mid-episode would
    abandon a previously charged attempt without its report, which is how the round-2 accounting
    ended up with two silent attempts.
    """
    path = stop_flag_path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'requested_utc': utc_now(), 'note': str(note)}) + '\n',
                    encoding='utf-8', newline='\n')
    return path


def clear_stop(state_dir) -> bool:
    path = stop_flag_path(state_dir)
    if path.is_file():
        path.unlink()
        return True
    return False


def stop_requested(state_dir) -> bool:
    return stop_flag_path(state_dir).is_file()


ANCHOR_SOURCE_MEASURED = 'measured_projection_of_the_contact_anchor'


def _anchor_was_projected(trial) -> bool:
    """Was the occlusion anchored on a projection the simulator computed?

    This reads a trial's vision records and looks for a camera whose anchor came from the measured
    projection rather than from the declared frame centre. It exists as a named function because of a
    real defect found on 2026-10-13: the first version of this check compared
    `anchor_sources.get('0')`, which is right for a report read back from JSON (string keys) and wrong
    for the same report as the worker holds it in memory (integer keys). The result was that all
    twelve contact_occluded cells were settled `failed` although every one of their reports recorded
    the projected anchor, the memory patch and the hidden contact region. The fix is to compare the
    keys as strings, so both shapes of the same record are read the same way.
    """
    records = (trial.get('vision_report') or {}).get('records') or []
    for entry in records:
        sources = entry.get('anchor_sources') or {}
        if any(str(value) == ANCHOR_SOURCE_MEASURED for value in sources.values()):
            return True
    return False


def acceptance(job, report, report_path, *, expected_trials, checkpoint_sha256=None,
               driver_sha256=None) -> dict:
    """The light per-job acceptance: exit state, identity, files, and the numbers that cross-check.

    This is deliberately not a scientific verdict: it asks whether the job produced the artefact it
    claims, from the weights it named, with the number of trials it reserved. A cell that passes
    here is settled and the queue advances; a cell that fails is settled and recorded as failed.

    `driver_sha256` is the digest of the rollout driver the worker *ran*. It is compared with the
    digest the report recorded for itself, because on this host those two disagree: the report's
    identity block resolves the main checkout rather than the round's worktree. The disagreement is
    reported as its own field instead of being folded into `all_passed`, so a reader sees which
    claim failed rather than only that something did.
    """
    report = report or {}
    identity = report.get('interaction_adapter_identity') or {}
    reported_driver = ((report.get('code_identity') or {}).get('files') or {}).get(
        'scripts/depth_vla_rollout.py') or {}
    checks = {
        'report_written': bool(report_path) and Path(report_path).is_file(),
        'report_state_passed': report.get('state') == 'passed',
        'protocol_sha256_recorded': bool(report.get('protocol_sha256')),
        'code_identity_recorded': bool(report.get('code_identity')),
        'worker_launch_identity_recorded': bool(report.get('worker_launch_identity')),
        'trials_match_reservation': int(report.get('trials_total') or 0) == int(expected_trials),
    }
    if str(report.get('condition')) == 'interaction_adapter':
        checks['adapter_identity_recorded'] = bool(identity.get('checkpoint_sha256'))
        if checkpoint_sha256:
            checks['checkpoint_identity_matches'] = (
                str(identity.get('checkpoint_sha256')) == str(checkpoint_sha256))
        checks['injection_acceptance_recorded'] = bool(report.get('injection_acceptance'))
    requested_visual = str(job.get('visual_condition') or 'normal')
    if requested_visual not in ('not_applicable', 'normal'):
        # A cell labelled dark or contact_occluded must *show* the intervention, not only declare it:
        # the report's own plan and the per-trial records are the evidence, and a report whose plan
        # is missing or whose pipeline consumed no degraded frame is refused here rather than being
        # settled as a cell of that condition.
        plan = report.get('vision_plan') or {}
        trials = report.get('trials') or []
        degraded = [trial for trial in trials
                    if int(((trial.get('vision_report') or {}).get('inferences') or 0)) > 0
                    and int(((trial.get('vision_report') or {}).get('inferences_with_reliable_vision')
                             or 0)) > 0]
        checks['visual_condition_declared_in_the_report'] = (
            str(plan.get('level') or '') == requested_visual)
        checks['vision_plan_is_the_declared_one'] = bool(plan.get('onset_step'))
        checks['every_trial_records_the_intervention'] = (
            bool(trials) and len(degraded) == len(trials))
        if requested_visual == 'dark':
            checks['the_frames_consumed_were_really_darkened'] = all(
                bool((trial.get('illumination_applications') or [])) for trial in trials)
        else:
            checks['the_contact_region_came_from_memory'] = all(
                int(((trial.get('vision_report') or {}).get('inferences_on_memory') or 0)) > 0
                for trial in trials)
            checks['the_anchor_was_projected_not_guessed'] = all(
                _anchor_was_projected(trial) for trial in trials)
    if driver_sha256:
        recorded = reported_driver.get('value') if isinstance(reported_driver, dict) else None
        # Kept out of the verdict on purpose: the report's identity block resolves the main checkout
        # on this host, so this comparison is False for every cell that ran in the worktree. It is a
        # property of the harness, not of the cell, and folding it into the verdict would either fail
        # every cell or be ignored; as its own field it is a measurement a reader can act on.
        checks['identity_flags'] = {
            'driver_sha256_that_ran': driver_sha256,
            'driver_sha256_recorded_in_the_report': recorded,
            'report_source_identity_matches_the_driver_that_ran': recorded == driver_sha256,
            'report_source_identity_path': (reported_driver.get('path')
                                            if isinstance(reported_driver, dict) else None)}
    verdict_keys = ['report_written', 'report_state_passed', 'protocol_sha256_recorded',
                    'code_identity_recorded', 'worker_launch_identity_recorded',
                    'trials_match_reservation', 'adapter_identity_recorded',
                    'checkpoint_identity_matches', 'injection_acceptance_recorded',
                    # The visual-intervention checks, present only for a job whose declared visual
                    # condition is not `normal`. They are in the verdict because a cell labelled
                    # `dark` whose report shows no illumination application is not that cell.
                    'visual_condition_declared_in_the_report', 'vision_plan_is_the_declared_one',
                    'every_trial_records_the_intervention',
                    'the_frames_consumed_were_really_darkened',
                    'the_contact_region_came_from_memory',
                    'the_anchor_was_projected_not_guessed']
    present = [key for key in verdict_keys if key in checks]
    checks['verdict_checks'] = present
    checks['all_passed'] = all(checks[key] for key in present)
    return checks




