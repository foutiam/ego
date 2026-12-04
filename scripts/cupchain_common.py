"""Current white-cup source-to-control work; reuse the project ledger."""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BATCH = os.environ.get("DISS_CUP_BATCH", "retarget-whitecup-chain-20261020")
if BATCH not in ("retarget-whitecup-chain-20261020", "retarget-whitecup-range-20261021", "retarget-whitecup-feedback-20261021", "retarget-whitecup-native-repair-20261021", "retarget-whitecup-native-feedback-20261021", "retarget-whitecup-native-memory-20261022", "retarget-whitecup-human-grounded-20261022", "retarget-whitecup-event-policy-20261022", "retarget-whitecup-interval-vla-20261023", "retarget-whitecup-learned-fusion-20261023", "retarget-whitecup-completion-20261023", "retarget-whitecup-transfer-20261024", "retarget-whitecup-baseline-20261024", "retarget-whitecup-event-control-20261025", "retarget-whitecup-transition-20261025", "retarget-whitecup-action-outcomes-20261025"):
    raise ValueError("Unknown authorized cup batch")
OUT = ROOT / "outputs" / BATCH
REVISION = os.environ.get("DISS_CUP_LEARNING_REVISION", "visible-v2")
if REVISION not in ("visible-v2", "visible-v3", "visible-v4", "visible-v5", "visible-v6", "visible-v7", "visible-v8", "visible-v9", "visible-v10", "visible-v11", "visible-v12", "visible-v13"):
    raise ValueError("Unknown cup learning revision")
LEARN = OUT / "learning" / REVISION
ARM=os.environ.get("DISS_CUP_ARM")
if ARM:
    if REVISION!="visible-v12"or ARM not in ("feature-pool","foundation4","planner4","human4","planner8","human8","human8-proprio","planner8-seed1702","human8-seed1702","correction-pool","planner10","human10","human10-proprio"):
        raise ValueError("Unknown matched cup arm")
    LEARN=LEARN/ARM
CONFIG = ROOT / "configs" / f"depth-vla-{BATCH}.json"
REVIEW_SLUG = "white-cup-chain-20261020" if BATCH=="retarget-whitecup-chain-20261020" else "white-cup-range-20261021"
if BATCH=="retarget-whitecup-feedback-20261021":
    REVIEW_SLUG="white-cup-feedback-20261021"
if BATCH=="retarget-whitecup-native-repair-20261021":
    REVIEW_SLUG="white-cup-native-repair-20261021"
if BATCH=="retarget-whitecup-native-feedback-20261021":
    REVIEW_SLUG="white-cup-native-feedback-20261021"
if BATCH=="retarget-whitecup-native-memory-20261022":
    REVIEW_SLUG="white-cup-native-memory-20261022"
if BATCH=="retarget-whitecup-human-grounded-20261022":
    REVIEW_SLUG="white-cup-human-grounded-20261022"
SID = "legacy-pilot"
SOURCE = _data_root.data_workspace() / "outputs/retarget-human-contact-20261020/human"
SESSION = _data_root.data_workspace() / "data/ego/raw/sessions" / SID
os.environ["DISS_RETARGET_BATCH"] = BATCH
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "scripts")]
from five_hand_common import read, write, sha


def authority():
    from datetime import datetime, timezone
    c = read(CONFIG)
    if c["status"] != "AUTHORIZED_RUNNING":
        raise RuntimeError("White-cup package inactive")
    if datetime.now(timezone.utc) >= datetime.fromisoformat(c["close_utc"]):
        raise TimeoutError("White-cup package deadline")
    if BATCH in ('retarget-whitecup-completion-20261023','retarget-whitecup-transfer-20261024','retarget-whitecup-baseline-20261024','retarget-whitecup-event-control-20261025','retarget-whitecup-transition-20261025','retarget-whitecup-action-outcomes-20261025'):
        import shutil
        import time
        reserve=512*1024**2
        if shutil.disk_usage(ROOT).free < c['budget']['free_disk_floor_bytes']+reserve:
            raise RuntimeError('White-cup free-disk reserve reached')
        # Neural updates create no large files; keep live disk checks on every
        # call, but amortize the directory walk within the existing reserve.
        # A new process always performs a full first check.
        stamp=time.monotonic();cached=getattr(authority,'storage_size_cache',None)
        if cached is None or stamp-cached[0]>=2.:
            size=sum(p.stat().st_size for p in OUT.rglob('*')if p.is_file())
            authority.storage_size_cache=(stamp,size)
        else:size=cached[1]
        if size+reserve>c['budget']['disk_new_bytes']:
            raise RuntimeError('White-cup new-output reserve reached')
    return c


def require_qualified_checkpoint(path):
    """Reject known quarantined weights, including renamed copies, before use."""
    from pathlib import Path
    path = Path(path)
    quarantine = OUT / "state/offline-corrective-label-quarantine.json"
    if not quarantine.exists():
        return
    affected = read(quarantine)["affected_checkpoints"]
    bad_hashes = set(read(quarantine).get('affected_sha256',[]))
    for name in affected:
        metadata = LEARN / Path(name).with_suffix(".json")
        if metadata.exists():
            bad_hashes.add(read(metadata)["checkpoint_sha256"])
    if path.name in affected or sha(path) in bad_hashes:
        raise RuntimeError("Quarantined corrective checkpoint cannot be trained or deployed: " + path.name)


def action_label_eligible(phase, termination, receipt=None):
    """Preserve a partial/safety-stopped control as evidence, never an expert target."""
    return bool(phase != 'unlabeled_rollin' and termination == 'COMPLETED' and
                (receipt is None or (receipt.get('control_completed') and receipt.get('new_rows') == 1)))


def charge(task, **counts):
    config=authority()
    # The shared ledger's native totals omit this optional resource counter.
    # Reconstruct it explicitly so a process restart cannot reset forward cost.
    if counts.get("vision_forwards",0):
        from depth_vla.resident_queue import Ledger
        spent=sum(int(row.get("vision_forwards",0)) for row in Ledger(OUT/"state/ledger.jsonl").rows())
        if spent+counts["vision_forwards"]>config["budget"]["vision_forwards"]:
            raise RuntimeError("Frozen visual-forward cap")
    import five_hand_common as shared
    shared.OUT, shared.CONFIG = OUT, CONFIG
    shared.charge(task, **counts)


def initialize():
    from datetime import datetime, timezone, timedelta
    import subprocess
    if OUT.exists() or CONFIG.exists():
        raise FileExistsError("Preserve existing package; resume its unconsumed work")
    now = datetime.now(timezone.utc)
    config = dict(
        batch_id=BATCH, status="AUTHORIZED_RUNNING", t0_utc=now.isoformat(),
        stop_launching_utc=(now+timedelta(hours=5, minutes=40)).isoformat(),
        close_utc=(now+timedelta(hours=6)).isoformat(),
        authorization=dict(
            evidence="2026-10-20 renewed user instruction: diagnose, fix and continue white_cup_2 human data -> executable retargeting -> student -> closed loop.",
            scope="New prospective finite package; no old ledger or expired allowance reopened.",
            local_compute=True, simulation=True, training=True, paid_service=False, hardware=False),
        budget=dict(episode_attempts=120, optimizer_updates=36000,
                    training_step_attempts=38000, readout_fits=20, vision_forwards=3000,
                    disk_new_bytes=8*1024**3, free_disk_floor_bytes=20*1024**3),
        tasks=[dict(task_id=k, episode_cap=n) for k,n in
               [("CUP_DEVELOPMENT",30),("SOURCE_ROBOT_DATA",40),("STUDENT_EVAL",40),("REPLAY",10)]],
        source_bindings={},
        object=dict(id="white_cup_2", dimensions_m=[.048,.080,.090], wall_m=.002,
                    mass_kg=.015, mass_source="unmeasured simulation assumption; sensitivity required",
                    rigidity="user-requested rigid approximation"),
        purpose="Repair the actual source/action bridge; native-bowl success cannot satisfy this package.",
        branch=subprocess.check_output(["git","branch","--show-current"],cwd=ROOT,text=True).strip())
    if config["branch"] != "work/iebins-transparent-depth-vla":
        raise RuntimeError("Wrong writable branch")
    for name in ("state","jobs","runs","source","learning","media"):
        (OUT/name).mkdir(parents=True,exist_ok=True)
    write(CONFIG,config)
    old=ROOT/"docs/results/stage-handoffs/current.json"
    archive=ROOT/"docs/results/stage-handoffs/archive"/(now.strftime("%Y%m%dT%H%M%SZ")+"-pre-whitecup-current.json")
    archive.write_bytes(old.read_bytes())
    state=read(old)
    state.update(updated_at=now.isoformat(),status="AUTHORIZED_RUNNING",
                 project_state="WHITE_CUP_SOURCE_ACTION_BRIDGE_REPAIR",
                 state_revision=state["state_revision"]+1)
    state["active"]=dict(stage_id=BATCH,owner="current user-directed Codex thread",status="AUTHORIZED_RUNNING",
                         active_jobs=0,gate=dict(path="docs/transparent-depth/WHITE_CUP_CHAIN_EXECUTION_20261020.md"))
    state["budget_snapshot"]=dict(batch=BATCH,status="AUTHORIZED_RUNNING",spent={},caps=config["budget"],
                                  t0_utc=config["t0_utc"],close_utc=config["close_utc"])
    state["next_action"]=dict(status="EXECUTING",action="Actual white-cup geometry and robot physical execution first, then source-derived supervision and student closed loop.")
    state["pointers"].update(current_compute_config=_data_root.rel(CONFIG, ROOT).as_posix(),
                             current_runtime=(OUT/"state").relative_to(ROOT).as_posix(),
                             previous_closed_report=state["pointers"]["current_report"])
    state["recent_transitions"]=state["recent_transitions"][-2:]+[
        dict(utc=now.isoformat(),event="USER_REQUIRES_REAL_WHITE_CUP_CHAIN_NEW_PROSPECTIVE_PACKAGE")]
    write(old,state)
    print(config["batch_id"],config["close_utc"])


if __name__ == "__main__":
    initialize()
