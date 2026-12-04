"""Per-instance foreground separation and stereo-checked cup pose corrections.

The material cue is opt-in by object profile. Unknown/occluded pixels are not
foreground. An independently evaluated eye can reject a pose proposed from
the other eye; this is an internal image check, not independent 3-D truth.
"""
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares

from ego_capture.hand_openxr_tracking import project_points
from generic_cup_estimator import unit
from object_observation_separation import split_mask
from sequence_contact_tracker import pose, score_pose, DEFAULTS as SCORE

WHITE_PROFILES = {'white_cup_1','white_cup_2'}


def foreground_hypothesis(image, raw, up, unknown):
    raw=np.asarray(raw,bool)&~np.asarray(unknown,bool)
    lab=cv2.cvtColor(image,cv2.COLOR_BGR2LAB)
    bright=raw&(lab[:,:,0]>=100)
    y,x=np.where(bright)
    if len(x)<160 or np.linalg.norm(up)<1e-5:return None
    axis=unit(up);height=np.c_[x,y]@axis; b=lab[y,x,2]
    # Fit a split to the observed instance colors, not to an absolute scene
    # color. Require separated material and location along the object axis.
    threshold,_=cv2.threshold(b.reshape(-1,1),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    lower=b<=threshold; upper=b>=threshold+2
    if not .40<lower.mean()<.88 or upper.mean()<.10:return None
    separation=float(np.median(b[upper])-np.median(b[lower]))
    span=float(np.ptp(height))
    if separation<8 or span<18:return None
    delta=float(np.median(height[lower])-np.median(height[upper]))
    if delta<.20*span:return None
    border=np.median(height[lower])-.08*span
    removed=np.zeros(raw.shape,bool)
    # Only confidently warm material in the lower region votes for removal.
    hot=upper&(height<border)
    removed[y[hot],x[hot]]=True
    if removed.sum()<.10*raw.sum():return None
    core=np.zeros(raw.shape,np.uint8);core[y[lower],x[lower]]=1
    core=cv2.morphologyEx(core,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count,ids,stats,_=cv2.connectedComponentsWithStats(core)
    if count<2:return None
    main=(ids==1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA])))&raw&~removed
    if not .35*raw.sum()<=main.sum()<=.89*raw.sum() or main.sum()<130:return None
    if main.sum()<.80*np.sum(core>0):return None
    # The artificial boundary next to either the hand or an ambiguous cut
    # cannot become a measured rim or a support boundary.
    return main,removed,dict(material_threshold_lab_b=float(threshold),material_gap_lab_b=separation,
        axis_separation_fraction=delta/span,raw_pixels=int(raw.sum()),body_pixels=int(main.sum()),
        support_pixels=int(removed.sum()),semantics='attached_non_target_material_hypothesis')


def subsample(x,limit):
    return x[np.linspace(0,len(x)-1,min(limit,len(x))).astype(int)] if len(x) else x


def image_features(f, model, p):
    source=f['source'];im=cv2.imread(str(source['source_image']))
    raw=cv2.imread(str(source['mask_path']),0)
    def imread(key):
        return cv2.imread(str(source[key]),0) if source.get(key) else None
    split=split_mask(im,raw,hand_mask=imread('occluder_path'),marker_mask=imread('marker_exclusion_path'),
                   unknown_cut=imread('unknown_cut_boundary_path'))
    center,axis=p
    xyz=np.stack([center,center+.05*axis])@f['R'].T+f['t']
    if f['eye']:xyz=xyz@model.r10.T+model.t10
    if np.min(xyz[:,2])<=.08:return None
    uv=project_points(xyz,model.cams[f['eye']])
    proposal=foreground_hypothesis(im,raw,uv[1]-uv[0],split['unknown_mask'])
    if proposal is None:return None
    mask,removed,proof=proposal
    edge=np.zeros(mask.shape,np.uint8)
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(edge,contours,-1,1,1)
    adjacent=cv2.dilate(split['unknown_mask'].astype(np.uint8),np.ones((7,7),np.uint8))>0
    ambiguous=(raw>0)&~mask&~removed
    cut=cv2.dilate(ambiguous.astype(np.uint8),np.ones((3,3),np.uint8))>0
    good=edge.astype(bool)&~adjacent&~cut
    ee=np.column_stack(np.where(good)[::-1]).astype(float)
    if len(ee)<18:return None
    pp=np.column_stack(np.where(edge)[::-1]).astype(float)
    outside=(split['background']|removed)&~adjacent&~cut
    return dict(f,mask=mask,points=subsample(pp,72),exposed=subsample(ee,48),full=False,
                distance=cv2.distanceTransform(1-good.astype(np.uint8),cv2.DIST_L2,3),
                background=cv2.GaussianBlur(outside.astype(np.float32),(5,5),0),
                recognition=proof)


def fits(model, point, feature):
    from generic_cup_estimator import _edge_distance
    features=[feature] if isinstance(feature,dict) else feature
    c,a=point
    basis=unit(np.cross(a,np.eye(3)[np.argmin(np.abs(a))])); v=np.cross(a,basis)
    def unpack(q):return c+q[:3],unit(a+basis*q[3]+v*q[4])
    def residual(q):
        p=unpack(q)
        residuals=[]
        for f in features:
            if not model.projection_possible(*p,f):
                residuals.append(np.full(len(f['exposed'])+len(f['points']),100.))
                continue
            poly=model.polygon(*p,f)
            edges=_edge_distance(f['exposed'],poly)
            outside=np.maximum(0.,_edge_distance(f['points'],poly,True))
            residuals.append(np.r_[edges/np.sqrt(len(edges)),outside/np.sqrt(len(outside))])
        return np.r_[np.concatenate(residuals)/np.sqrt(len(features)),q[:3]/.035,q[3:]/.32]
    def jac(q):
        steps=np.diag([.00004]*3+[.0004]*2)
        return np.column_stack([(residual(q+d)-residual(q-d))/(2*s)
                                for d,s in zip(steps,steps.diagonal())])
    cap=np.array([.032,.032,.032,.32,.32])
    q=least_squares(residual,np.zeros(5),jac=jac,bounds=(-cap,cap),
                    x_scale=cap,loss='soft_l1',max_nfev=17).x
    return unpack(q)


def verify_both(model,point,features):
    q=score_pose(model,dict(center_reference_m=point[0],axis_reference=point[1]),features,SCORE)
    if not q or len(q['views'])!=2 or any(x['exposed_edge_rms_px'] is None for x in q['views']):return None
    return q


def improvement(old,new,held_eye):
    def residual(score):
        return {v['eye']:float(np.hypot(v['exposed_edge_rms_px'],v['outside_rms_px'])) for v in score['views']}
    if new is None or new['rejection'] is not None:return None
    before,after=residual(old),residual(new)
    delta=[before[k]-after[k] for k in (0,1)]
    adv=min(delta) if held_eye is None else delta[held_eye]
    gain=float(np.mean(delta))
    if min(delta)<-.12 or adv<.20 or gain<.35:return None
    return gain


def holdout(features):
    """Reserve alternating short contour arcs in each eye for validation."""
    train,check=[],[]
    for f in features:
        groups=[dict(f),dict(f)]
        center=np.median(f['points'],axis=0)
        for k in ('points','exposed'):
            xy=f[k];d=xy-center
            sector=np.floor((np.arctan2(d[:,1],d[:,0])+np.pi)*18/(2*np.pi)).astype(int)%18
            test=sector%3==1
            groups[0][k]=xy[~test]
            groups[1][k]=xy[test]
        if any(len(g['exposed'])<SCORE['min_edges'] or not len(g['points']) for g in groups):return None
        train.append(groups[0]);check.append(groups[1])
    return train,check


def proposals(rows, features, model, previous_pools=None):
    """Generate and record all tried poses, including image and corridor vetoes."""
    results={}
    if model.shape.get('object_id') not in WHITE_PROFILES:return results
    for i,record in enumerate(rows):
        p=pose(record)
        if not record['valid'] or p is None or {f['eye'] for f in features[i]}!={0,1}:continue
        ff=[image_features(f,model,p) for f in features[i]]
        if any(f is None for f in ff):continue
        old=verify_both(model,p,ff)
        if old is None:continue
        choices=[]; audit=[]
        def evaluate(name,q,fit_eye,check=None):
            new=verify_both(model,q,ff)
            rank=improvement(old,new,None if fit_eye is None else 1-fit_eye)
            distance=float(np.linalg.norm(q[0]-p[0]))
            axis_change=float(np.arccos(np.clip(q[1]@p[1],-1.,1.)))
            held=None
            if check is not None:
                cmp=verify_both(model,q,check[0])
                if cmp is not None:held=cmp['views']
                if improvement(check[1],cmp,None) is None:rank=None
            if distance>.048 or axis_change>.45:reason='outside_local_motion_corridor'
            elif not new or new['rejection']:reason='image_conflict'
            elif rank is None:reason='insufficient_disjoint_boundary_gain' if check is not None else 'insufficient_image_gain'
            else:reason='passed_image_check'
            audit.append(dict(candidate_id=name,status=reason,center_reference_m=q[0].tolist(),
                axis_reference=q[1].tolist(),fit_eye=fit_eye,views=(new or {}).get('views'),
                reserved_boundary_views=held,position_delta_m=distance,axis_delta_rad=axis_change))
            if reason=='passed_image_check':
                choices.append(dict(candidate_id=name,gain=rank,point=q,views=new['views'],fit_eye=fit_eye,
                                    heldout_views=held,heldout_baseline_views=check[1]['views'] if check is not None else None))
        for f in ff:
            f_eye=int(f['eye']);best=fits(model,p,f)
            for fraction in (1.,.75,.5,.25):
                q=(p[0]+fraction*(best[0]-p[0]),unit(p[1]+fraction*(best[1]-p[1])))
                evaluate(f'cam{f_eye}_fit_{fraction:g}',q,f_eye)
        if (split:=holdout(ff)) is not None:
            training,reserved=split; baseline=verify_both(model,p,reserved)
            if baseline:
                q=fits(model,p,training)
                for fraction in (1.,.75,.5):
                    evaluate(f'stereo_fit_{fraction:g}',
                        (p[0]+fraction*(q[0]-p[0]),unit(p[1]+fraction*(q[1]-p[1]))),
                        None,(reserved,baseline))
        for j,row in enumerate(previous_pools[i] if previous_pools is not None else ()):
            q=pose(row)
            if q is not None:evaluate(f'v6_pool_{j+1}:{row["source"]}',q,None)
        results[i]=dict(features=ff,baseline_views=old['views'],options=choices,audit=audit)
    return results
