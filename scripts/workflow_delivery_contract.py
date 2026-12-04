"""Pure fingerprint functions for the 01 delivery contract."""

import hashlib
import json


ANNOTATIONS = ('imageQuality', 'wristSigma', 'exoObservations', 'exoCamera', 'exoTimeOnly', 'fusedWrists', 'warnings', 'stereoQuality', 'qcSummary')

def canonical_sha256(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False, ensure_ascii=False)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()

def delivery_sha256(manifest):
    """Fingerprint of the delivered content and contract; generator provenance and the display-only annotations
    (ANNOTATIONS) are excluded."""
    return canonical_sha256({k: v for k, v in manifest.items() if k not in ('deliverySha256', 'generator') + ANNOTATIONS})

def field_sha256(entry):
    """Field fingerprint: canonical sha256 of the field entry without its file sha256 (an npz recompression or an
    added unrelated array changes the file, not the field); the entry carries the field's content hash."""
    return canonical_sha256({k: v for k, v in entry.items() if k != 'sha256'})
