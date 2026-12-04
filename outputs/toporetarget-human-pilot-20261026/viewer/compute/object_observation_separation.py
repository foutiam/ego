"""Separate object foreground, known non-object pixels and unknown hand cuts.

This is image evidence preparation, not independent semantic/contact truth.
White appearance is used only for the two registered white-cup profiles.
"""
from pathlib import Path
import cv2
import numpy as np


def split_mask(image, raw_mask, *, hand_mask=None, marker_mask=None,
               unknown_cut=None, white_profile=False):
    raw = np.asarray(raw_mask) > 0
    if image.shape[:2] != raw.shape:
        raise ValueError('Object mask and source image do not share a pixel grid')
    unknown = np.zeros(raw.shape, bool)
    for mask in (hand_mask, marker_mask):
        if mask is not None:
            if mask.shape != raw.shape:
                raise ValueError('Exclusion mask grid differs from object image')
            unknown |= cv2.dilate((mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if unknown_cut is not None:
        unknown |= cv2.dilate((unknown_cut > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    obj = raw & ~unknown
    material_removed = np.zeros(raw.shape, bool)
    if white_profile:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        material = ((lab[:, :, 2] <= 128) | (lab[:, :, 0] >= 235)) & (lab[:, :, 0] >= 100)
        candidate = (obj & material).astype(np.uint8)
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if contours:
            largest = np.zeros_like(candidate)
            cv2.drawContours(largest, [max(contours, key=cv2.contourArea)], -1, 1, -1)
            largest = (largest > 0) & obj
            fraction = 1. - float(largest.sum()) / max(1, int(obj.sum()))
            # Same declared-material check as the original v6. Major changes
            # remain unknown rather than being relabelled as a different cup.
            if 0. <= fraction <= .45:
                material_removed = obj & ~largest
                obj = largest
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    background = ((hsv[:, :, 2] < 60) | material_removed) & ~obj & ~unknown
    edge = np.zeros(raw.shape, np.uint8)
    contours, _ = cv2.findContours(obj.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        cv2.drawContours(edge, contours, -1, 1, 1)
    edge[unknown] = 0
    near_background = cv2.dilate(background.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    # A boundary immediately beside an occluder is a cut, even when blur or
    # morphology leaves its pixels just outside the original occluder mask.
    near_unknown = cv2.dilate(unknown.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    exposed = (edge > 0) & near_background & ~near_unknown
    return dict(object_mask=obj, unknown_mask=unknown, material_removed=material_removed,
                background=background, boundary=edge, exposed=exposed,
                source_pixel_count=int(raw.sum()), object_pixel_count=int(obj.sum()),
                unknown_pixel_count=int(unknown.sum()), material_removed_pixels=int(material_removed.sum()))


def separated_features(rows, raw_features, model, check=None):
    check = check or (lambda: None)
    output = []; reports = []
    white = model.shape.get('object_id') in ('white_cup_1', 'white_cup_2')
    for index, (row, features) in enumerate(zip(rows, raw_features)):
        check(); current = []; views = []
        for feature in features:
            source = feature['source']
            image = cv2.imread(str(source['source_image']))
            raw = cv2.imread(str(source['mask_path']), 0)
            def mask(name):
                path = source.get(name)
                return cv2.imread(str(path), 0) if path else None
            hand = mask('occluder_path'); marker = mask('marker_exclusion_path')
            split = split_mask(image, raw, hand_mask=hand, marker_mask=marker,
                               unknown_cut=mask('unknown_cut_boundary_path'), white_profile=white)
            report = {k: split[k] for k in ('source_pixel_count', 'object_pixel_count', 'unknown_pixel_count', 'material_removed_pixels')}
            report.update(eye=int(feature['eye']), hand_mask_available=hand is not None,
                          marker_mask_available=marker is not None, identity_independently_verified=False)
            views.append(report)
            if split['object_pixel_count'] < 40:
                report['status'] = 'insufficient_separated_foreground'; continue
            y, x = np.nonzero(split['boundary']); points = np.column_stack((x, y)).astype(float)
            if len(points) < 3:
                report['status'] = 'insufficient_separated_boundary'; continue
            points = points[np.linspace(0, len(points)-1, min(64, len(points))).astype(int)]
            y, x = np.nonzero(split['exposed']); exposed = np.column_stack((x, y)).astype(float)
            if len(exposed) > 48:
                exposed = exposed[np.linspace(0, len(exposed)-1, 48).astype(int)]
            # Keep even a clean-looking mask partial. Hand/background
            # classification and completeness have not become measurements.
            current.append(dict(feature, mask=split['object_mask'], points=points, exposed=exposed,
                full=False, quality='separated_partial_foreground_candidate',
                distance=cv2.distanceTransform(1-split['boundary'], cv2.DIST_L2, 3),
                background=cv2.GaussianBlur(split['background'].astype(np.float32), (5, 5), 0),
                separation=report))
            report['status'] = 'separated_partial_candidate'
            report['exposed_points'] = len(exposed)
        output.append(current); reports.append(dict(index=index, time_s=float(row['time_s']), eyes=views))
    return output, dict(method='object-hand-unknown-separation-v1', frames=reports,
                        independent_semantics=False, raw_masks_modified=False)


def split_support_neck(mask, up, unknown=None):
    """Separate a wider attached support below a visible tapered body.

    A narrowing followed by a substantial widening is a part-boundary
    hypothesis. The cut is UNKNOWN, never an observed cup-bottom edge.
    This operates on image geometry, with no clip or frame identifiers.
    """
    mask=np.asarray(mask,bool);up=np.asarray(up,float)
    y,x=np.nonzero(mask)
    if len(x)<80 or np.linalg.norm(up)<1e-6:return mask,None
    up=up/np.linalg.norm(up);xy=np.c_[x,y];down=xy@(-up);across=xy@np.array([up[1],-up[0]])
    bins=np.rint(down-down.min()).astype(int);length=int(bins.max())+1
    if length<25:return mask,None
    widths=np.array([np.ptp(across[bins==k]) if np.count_nonzero(bins==k)>1 else 0. for k in range(length)])
    widths=np.convolve(widths,np.ones(3)/3,'same')
    options=[]
    for k in range(int(.35*length),int(.72*length)):
        upper=np.max(widths[max(2,int(.10*length)):k])
        lower=np.max(widths[k+3:min(length-2,k+int(.35*length))])
        if (widths[k]>8 and upper>1.18*widths[k] and lower>1.24*widths[k]
                and lower-widths[k]>5):
            options.append((widths[k]/min(upper,lower),k))
    if not options:return mask,None
    _,cut=min(options);keep=bins<=cut+1
    if not .35<=np.mean(keep)<=.90:return mask,None
    if unknown is not None:
        near=cv2.dilate(np.asarray(unknown,np.uint8),np.ones((7,7),np.uint8))>0
        if np.mean(near[y[keep],x[keep]])>.05:return mask,None
    result=np.zeros(mask.shape,bool);result[y[keep],x[keep]]=True
    return result,dict(cut_bin=cut,source_height_px=length,retained_fraction=float(np.mean(keep)),
                       axis_up_px=up.tolist(),part_identity_is_hypothesis=True)


def separate_attached_supports(rows, features, model, support):
    """Use projected gravity only to propose cup/support image separation."""
    from ego_capture.hand_openxr_tracking import project_points
    from shared_v2_pilot import multiaxis_seeds
    if not support:return features,dict(frames=[],status='support_direction_unavailable')
    output=[];reports=[];normal=np.asarray(support['normal_reference'],float)
    for i,fs in enumerate(features):
        current=[]
        for f in fs:
            seed=multiaxis_seeds(model,f,None,support)[0];center=seed['center']
            xyz=np.array([center,center+normal*.05])@f['R'].T+f['t']
            if f['eye']:xyz=xyz@model.r10.T+model.t10
            if np.any(xyz[:,2]<=0):current.append(f);continue
            uv=project_points(xyz,model.cams[f['eye']]);up=uv[1]-uv[0]
            source=f['source'];unknown=None
            if source.get('occluder_path'):unknown=cv2.imread(str(source['occluder_path']),0)
            mask,report=split_support_neck(f['mask'],up,unknown)
            if report is None:current.append(f);continue
            edge=np.zeros(mask.shape,np.uint8);contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(edge,contours,-1,1,1)
            removed=np.asarray(f['mask']) & ~mask
            cut=cv2.dilate(removed.astype(np.uint8),np.ones((7,7),np.uint8))>0
            old_edge=np.zeros(mask.shape,np.uint8)
            xy=np.rint(f['exposed']).astype(int);old_edge[xy[:,1],xy[:,0]]=1
            # Retain real exposed edges above the neck; the artificial cut
            # and removed support contribute no background/edge residual.
            exposed=edge.astype(bool)&~cut&(cv2.dilate(old_edge,np.ones((5,5),np.uint8))>0)
            y,x=np.nonzero(edge);points=np.c_[x,y].astype(float);points=points[np.linspace(0,len(points)-1,min(64,len(points))).astype(int)]
            y,x=np.nonzero(exposed);points_exposed=np.c_[x,y].astype(float)
            if len(points_exposed)>64:points_exposed=points_exposed[np.linspace(0,len(points_exposed)-1,64).astype(int)]
            background=f['background'].copy();background[cv2.dilate(removed.astype(np.uint8),np.ones((9,9),np.uint8))>0]=0
            current.append(dict(f,mask=mask,points=points,exposed=points_exposed,background=background,
                                support_separation=report,full=False))
            reports.append(dict(index=i,eye=int(f['eye']),**report))
        output.append(current)
    return output,dict(status='conditional_part_separation',frames=reports,raw_masks_modified=False)


def observe_visible_rims(features):
    """Fit well-covered actual image arcs; partial hand cuts supply no rim."""
    output=[];reports=[]
    for i,fs in enumerate(features):
        current=[]
        for f in fs:
            im=cv2.imread(str(f['source']['source_image']));mask=f['mask'];y,x=np.nonzero(mask)
            if len(x)<100:current.append(f);continue
            hand_path=f['source'].get('occluder_path')
            hand=cv2.imread(str(hand_path),0) if hand_path else None
            if hand is not None and np.mean((cv2.dilate((hand>0).astype(np.uint8),np.ones((9,9),np.uint8))>0)[mask])>.05:
                current.append(f);continue
            edges=cv2.Canny(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),45,110)
            near=cv2.dilate(mask.astype(np.uint8),np.ones((5,5),np.uint8))>0
            edges[~near]=0;ys,xs=np.nonzero(edges);cloud=np.c_[xs,ys].astype(np.float32)
            diameter=float(np.ptp(x));options=[]
            if len(cloud)<40:current.append(f);continue
            contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
            ellipses=[]
            for co in contours:
                if len(co)>=25:
                    try:ellipses.append(cv2.fitEllipse(co))
                    except cv2.error:pass
            rng=np.random.default_rng(91183)
            for _ in range(650):
                try:ellipses.append(cv2.fitEllipse(cloud[rng.choice(len(cloud),5,replace=False)]))
                except cv2.error:pass
            for ell in ellipses:
                small,large=sorted(ell[1]);center=np.array(ell[0])
                if not .65*diameter<large<1.18*diameter or not .25<small/max(large,1e-6)<.95:continue
                if not (x.min()<center[0]<x.max() and y.min()<center[1]<y.min()+.58*np.ptp(y)):continue
                angle=np.deg2rad(ell[2]);rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
                local=(cloud-center)@rot;radius=np.array(ell[1])/2
                normalized=local/np.maximum(radius,1e-6)
                error=np.abs(np.linalg.norm(normalized,axis=1)-1)*min(radius)
                points=cloud[error<.8]
                if len(points)<35:continue
                phase=np.arctan2(normalized[error<.8,1],normalized[error<.8,0]);coverage=len(np.unique(np.floor((phase+np.pi)*36/(2*np.pi)).astype(int)%36))/36
                if coverage<.86:continue
                t=np.arange(64)*2*np.pi/64;curve=np.c_[np.cos(t),np.sin(t)]*radius@rot.T+center
                uv=np.rint(curve).astype(int);inside=(uv[:,0]>=0)&(uv[:,0]<mask.shape[1])&(uv[:,1]>=0)&(uv[:,1]<mask.shape[0])
                if not inside.all() or np.mean(near[uv[:,1],uv[:,0]])<.9:continue
                options.append((coverage+min(len(points),160)/500.,curve,ell,coverage))
            if options:
                _,curve,ell,coverage=max(options,key=lambda q:q[0])
                f=dict(f,rim_pixels=curve)
                reports.append(dict(index=i,eye=int(f['eye']),ellipse=ell,coverage=coverage,source='current_image_edges',identity_is_hypothesis=True))
            current.append(f)
        output.append(current)
    return output,dict(frames=reports,not_rendered_edges=True)
