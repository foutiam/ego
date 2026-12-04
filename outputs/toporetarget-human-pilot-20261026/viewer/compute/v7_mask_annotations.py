"""Optional user-reported unreliable 30 Hz masks, without frame-specific code."""
import numpy as np


def source_mask_anomalies(clock,slots):
    times=np.asarray(clock['time_s'],float);left=np.asarray(clock['left_index'],int);right=np.asarray(clock['right_index'],int)
    exposure_times=np.asarray(clock.get('source_time_s'),float)
    if exposure_times.ndim!=1 or not len(exposure_times):raise ValueError('Need actual source exposure times')
    seen=set();result=[]
    for slot in slots:
        if isinstance(slot,bool) or not isinstance(slot,(int,np.integer)) or not 1<=slot<=len(times):
            raise ValueError('Mask annotation slot must be a valid one-based output frame')
        slot=int(slot)
        if slot in seen:raise ValueError('Duplicate mask annotation')
        seen.add(slot);j=slot-1;l,r=int(left[j]),int(right[j])
        chosen=l if abs(times[j]-exposure_times[l])<=abs(exposure_times[r]-times[j]) else r
        result.append(dict(slot_one_based=slot,grid_time_s=float(times[j]),source_exposure_index=chosen,
                           source_exposure_time_s=float(exposure_times[chosen]),
                           source_offset_s=float(exposure_times[chosen]-times[j]),
                           source='user_reported_mask_issue_not_independently_confirmed',
                           policy='propose_candidates_but_do_not_claim_annotated_mask_as_reliable_observation'))
    return result
