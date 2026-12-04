"""Reject a changed appearance; never certify target identity or metric pose."""
from pathlib import Path
import copy
import cv2
import numpy as np

def filter_appearance(observations):
    result=copy.deepcopy(observations);references={};rejected=[]
    for eye in (0,1):
        seed=observations.get('provenance',{}).get('seeds',{}).get(str(eye))
        eligible=[(i,f,ob)for i,f in enumerate(observations['frames'])for ob in f['eyes']if ob['eye']==eye and ob.get('valid')and not ob.get('uses_future_initialization')]
        if not eligible:continue
        index,frame,ob=eligible[0]
        reference_image=seed.get('source_image',ob['source_image'])if seed else ob['source_image']
        reference_mask=seed.get('mask_path',ob['mask_path'])if seed else ob['mask_path']
        image=cv2.imread(reference_image);mask=cv2.imread(reference_mask,0)
        if image is None or mask is None:continue
        pixels=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)[:,:,2][mask>0]
        median=float(np.median(pixels));mad=float(np.median(abs(pixels-median)))
        allowed_drop=max(40.,4*mad)
        references[eye]=dict(seed_index=index,median_value=median,MAD_value=mad,allowed_drop=allowed_drop,
            source_image=reference_image,source_mask=reference_mask)
        for i,f in enumerate(result['frames']):
            current=next((o for o in f['eyes']if o['eye']==eye),None)
            if current is None or not current.get('valid')or not current.get('mask_path'):continue
            image=cv2.imread(current['source_image']);mask=cv2.imread(current['mask_path'],0)
            if image is None or mask is None or not mask.any():continue
            value=float(np.median(cv2.cvtColor(image,cv2.COLOR_BGR2HSV)[:,:,2][mask>0]))
            current['initial_appearance_check']=dict(median_value=value,reference_median=median,allowed_drop=allowed_drop)
            if value<median-allowed_drop:
                current.update(valid=False,quality='unknown',identity_reason='current_mask_appearance_changed_from_initialized_target',
                    explicit_identity_contradiction=True)
                rejected.append(dict(index=i,eye=eye,median_value=value))
    result['provenance']=dict(result.get('provenance',{}),appearance_rejection=dict(
        references=references,rejected=rejected,meaning='Appearance mismatch rejects an observation; passing does not prove identity. Darkened targets remain visually unknown.'))
    return result
