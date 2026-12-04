"""Stage-1 depth -> VLA interface for the transparent-depth direction.

This package connects depth sources to the frozen StarVLA Qwen3-VL-OFT backbone
and the native LIBERO benchmark. It is deliberately separate from
`action_bins`, which holds the inherited action-head line.

Scope rules enforced by the code, not only by prose:

- The official backbone and the published OFT head are never modified here.
- Depth enters only through a trainable geometry adapter; the frozen backbone
  consumes RGB exactly as upstream does.
- The RGB-only condition is an exact special case of the depth condition
  (zero-initialised gate), so all conditions can start from one initialisation.
- GT depth is an explicitly labelled reference group; it is never a deployable
  source and is never used to fit scale for a deployable source.

Evidence level of everything produced by this package's smoke paths is L0
engineering unless a doc says otherwise.
"""
