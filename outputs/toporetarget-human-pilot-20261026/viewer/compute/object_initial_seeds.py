"""Initial object pose seeds (moved verbatim 2026-11-30 from the retired contact_visual_v6.py, behaviour unchanged).

  initial_seeds(model, feature, previous, support) -> list of dict(name, center, axis)
    multi-axis seeds (shared_v2_pilot.multiaxis_seeds); with a support plane, up to two seeds re-grounded along the
    camera ray onto the plane are put first, followed by the first two ungrounded seeds.
  CupModel is re-exported from generic_cup_estimator (contact_visual_v6.CupModel was the same object).
"""
from __future__ import annotations

import numpy as np

from generic_cup_estimator import CupModel, unit  # noqa: F401  (CupModel re-exported)
from shared_v2_pilot import multiaxis_seeds


def initial_seeds(model, feature, previous, support):
    seeds=multiaxis_seeds(model,feature,previous,support)
    # The table supplies additional depth hypotheses, not an upright-pose
    # constraint. Fitting still optimizes all five observable pose variables.
    if support:
        R=feature['R'];t=feature['t']
        eye=int(feature['eye'])
        origin=-R.T@t
        if eye:origin=R.T@(-model.r10.T@model.t10-t)
        n=unit(support['normal_reference']);d=float(support['offset_m'])
        grounded=[]
        for seed in seeds:
            ray=seed['center']-origin;denom=n@ray
            if abs(denom)<1e-5:continue
            a=seed['axis'];dot=n@a;rad=np.sqrt(max(0,1-dot*dot))
            extent=min(-model.height*.5*dot-model.rb*rad,model.height*.5*dot-model.rt*rad)
            scale=-(n@origin+d+extent)/denom
            if .25<scale<3:
                grounded.append(dict(name='support_ray_'+seed['name'],center=origin+scale*ray,axis=a))
        seeds=grounded[:2]+seeds[:2]
    return seeds
