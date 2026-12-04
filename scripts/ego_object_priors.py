"""Physical object priors published by workflow node 07."""
import hashlib
import json
import math
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[1] / "outputs/toporetarget-human-pilot-20261026/viewer/object-priors.js"


def resolve(object_id, geometry=None):
    """Return a detached profile and a fingerprint scoped to this object."""
    content = CATALOG.read_text(encoding="utf-8")
    prefix = "window.EGO_OBJECT_PRIORS = "
    if not content.startswith(prefix):
        raise ValueError("Invalid stage 07 object catalog")
    profile = json.loads(content[len(prefix):].split(";\n", 1)[0].strip()).get(object_id)
    mass = profile.get("massKg") if profile else None
    if type(mass) not in (int, float) or not math.isfinite(mass) or mass <= 0:
        raise ValueError(f"Stage 07 has no physical object prior for {object_id}")
    if geometry is not None and any(
        not math.isclose(float(geometry[key]), value, rel_tol=0, abs_tol=1e-8)
        for key, value in profile["geometryMeters"].items()
    ):
        raise ValueError(f"Recorded geometry differs from the stage 07 profile for {object_id}")
    canonical = json.dumps(profile, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {**profile, "sha256": hashlib.sha256(canonical.encode()).hexdigest()}


PHYSICS_PREFIX = "window.EGO_OBJECT_PHYSICS_PRIORS = "


def _physics_catalog():
    """The structured physical priors block (2026-12-01) appended to the same catalog file. It is a
    separate statement so the fingerprinted per-object profiles above stay byte-identical."""
    content = CATALOG.read_text(encoding="utf-8")
    at = content.find("\n" + PHYSICS_PREFIX)
    if at < 0:
        raise ValueError("Stage 07 catalog has no structured physical priors")
    return json.loads(content[at + 1 + len(PHYSICS_PREFIX):].split(";\n", 1)[0].strip())


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def physics(object_id):
    """Structured physical prior of one object (mass, restitution, contact pairs, combine convention) + sha256."""
    entry = _physics_catalog()["objects"].get(object_id)
    if entry is None:
        raise ValueError(f"Stage 07 has no structured physical prior for {object_id}")
    legacy = resolve(object_id)
    out = {**entry, "objectId": object_id, "profileSha256": legacy["sha256"], "sha256": _sha(entry)}
    # The fingerprinted profile keeps its original massKg; a measured structured mass takes precedence.
    if not math.isclose(float(entry["mass"]["nominalKg"]), float(legacy["massKg"]), rel_tol=0, abs_tol=1e-12):
        out["warning"] = (f"structured mass {entry['mass']['nominalKg']} kg ({entry['mass'].get('provenance')}) differs from the "
                          f"profile massKg {legacy['massKg']} kg ({legacy.get('massProvenance')}); the structured value is used")
    return out


def get_contact_prior(object_id, pair="glove_pad"):
    """Nominal value and range of one contact pair's friction plus the object's mass prior."""
    p = physics(object_id)
    c = p["contactPairs"].get(pair)
    if c is None:
        raise ValueError(f"No {pair} contact prior for {object_id}")
    lo, hi = (float(v) for v in c["range"])
    dyn = [float(v) for v in c.get("dynamicRange", c["range"])]
    m = p["mass"]
    return dict(objectId=object_id, pair=pair,
                mu=dict(static=float(c["muStatic"]), dynamic=float(c["muDynamic"]), range=[lo, hi], dynamicRange=dyn,
                        provenance=c["provenance"], calibrated=c["calibrated"]),
                mass=dict(nominalKg=float(m["nominalKg"]), rangeKg=[float(v) for v in m["rangeKg"]],
                          provenance=m["provenance"], measured=bool(m["measured"])),
                restitution=float(p["restitution"]), frictionCombine=p["frictionCombine"], sha256=p["sha256"],
                **({"warning": p["warning"]} if "warning" in p else {}))


def glove_prior():
    """Glove layer prior (thickness, calibration status) + sha256."""
    g = _physics_catalog()["glove"]
    return {**g, "sha256": _sha(g)}
