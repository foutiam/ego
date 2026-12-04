"""Compatibility shim (2026-12-01): temp / cache locations come from the data root (scripts/data_root.py). Use
data_root directly in new code."""
from data_root import apply as apply_cache_env, child_env as cache_env, disk_status   # noqa: F401
