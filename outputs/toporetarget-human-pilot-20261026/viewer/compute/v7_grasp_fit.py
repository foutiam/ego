"""Find a wrist-local pose from visual witnesses acquired during the grasp."""
import numpy as np
from scipy.optimize import least_squares

from v7_candidate_sequence import point
from v7_joint_attachment import _axis_angle, _basis, _unit
from v7_visual_candidates import _residual_for_feature


def fit_attachment(banks,hands,features,left,last,model,release_pose):
    from v7_monocular_grasp import _depth_verified
    proposals = []
    for j in range(left+1,last+1):
        if not features[j]:
            continue
        r,t = hands[j]
        for candidate in banks[j]:
            if not _depth_verified(candidate) or candidate.get('source_observation_provisional'):
                continue
            center,axis = point(candidate)
            local = r.T@(center-t)
            if np.linalg.norm(local) <= .30:
                proposals.append((j,local,r.T@axis))
    if not proposals:
        return None
    clusters = []
    for _,c,a in proposals:
        matches = {}
        for j,p,q in proposals:
            if j not in matches and np.linalg.norm(p-c)<=.045 and _axis_angle(a,q)<=.45:
                matches[j]=(p,q)
        if len(matches)>=3:
            cs,ax=zip(*matches.values())
            clusters.append((len(matches),np.median(cs,axis=0),_unit(np.mean(ax,axis=0)),sorted(matches)))
    supported=[j for j in range(left+1,last+1) if features[j]]
    if not clusters or len(supported)<6:
        return None
    ranked=[]
    for item in sorted(clusters, key=lambda x:-x[0]):
        if not any(np.linalg.norm(item[1]-q[1])<.018 and _axis_angle(item[2],q[2])<.25 for q in ranked):
            ranked.append(item)
            if len(ranked)==3:
                break
    chosen=[]
    release_center,release_axis = release_pose
    end_rotation,end_translation = hands[last]
    samples=[supported[i] for i in np.linspace(0,len(supported)-1,min(15,len(supported)),dtype=int)]
    for _,center,axis,witnesses in ranked:
        u,v=_basis(axis)
        def unpack(x):
            return center+x[:3],_unit(axis+x[3]*u+x[4]*v)
        def res(x):
            c,a=unpack(x)
            outputs=[np.r_[x[:3]/.050,x[3:]/.6]*.28,
                .8*(end_rotation@c+end_translation-release_center)/.045]
            for j in samples:
                r,t=hands[j]
                for f in features[j]:
                    z=_residual_for_feature(model,r@c+t,r@a,f)
                    outputs.append(z/np.sqrt(max(1,len(z))))
            return np.concatenate(outputs)
        domain=np.array([.045,.045,.045,.40,.40])
        fit=least_squares(res,np.zeros(5),bounds=(-domain,domain),loss='soft_l1',max_nfev=23)
        c,a=unpack(fit.x)
        # Use the release view to disambiguate which already-observed grasp
        # attachment closes without a large rotation. It supplies no held-axis residual.
        angle=_axis_angle(end_rotation@a,release_axis)
        if angle<=1.2:
            chosen.append((fit.cost+angle,c,a,witnesses))
    if not chosen:
        return None
    _,c,a,witnesses=min(chosen,key=lambda x:x[0])
    return c,a,witnesses
