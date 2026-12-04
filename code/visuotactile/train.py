"""Finite CPU development baselines. No external backbone, unsafe checkpoint, or simulator."""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[2] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[2] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from .storage import dump_json
from .pipeline import read_json, read_jsonl


class ContactDataset(Dataset):
    def __init__(self, rows, size, task):self.rows=rows;self.size=size;self.task=task
    def __len__(self):return len(self.rows)
    def __getitem__(self, i):
        r=self.rows[i];images=[]
        for key in ('image0','image1'):
            with Image.open(r[key]) as im:images.append(np.asarray(im.convert('RGB').resize((self.size,self.size)),dtype=np.float32)/255.)
        x=torch.from_numpy(np.concatenate(images,axis=2).transpose(2,0,1).copy())
        features=torch.tensor(r['features'],dtype=torch.float32)
        if self.task=='future_contact':target=torch.tensor([r['target']],dtype=torch.float32)
        else:
            q=r['target'];no=bool(q.get('no_contact'))
            target=torch.tensor([float(no),0. if no else q['lower_m'],0. if no else q['upper_m']],dtype=torch.float32)
        return x,features,target


class ContactModel(nn.Module):
    def __init__(self, feature_size=44, task='future_contact', head='continuous', bins=16, support=1.):
        super().__init__();self.task=task;self.head=head;self.bins=bins;self.support=support
        self.encoder=nn.Sequential(nn.Conv2d(6,16,5,2,2),nn.ReLU(),nn.Conv2d(16,32,3,2,1),nn.ReLU(),
                                   nn.Conv2d(32,48,3,2,1),nn.ReLU(),nn.Conv2d(48,64,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
        outputs=1 if task=='future_contact' else (2*bins+1 if head=='elastic' else 3)
        self.predictor=nn.Sequential(nn.Linear(64+feature_size,96),nn.ReLU(),nn.Linear(96,outputs))
    def forward(self,images,features):
        raw=self.predictor(torch.cat([self.encoder(images),features],dim=1))
        if self.task=='future_contact':return {'logit':raw[:,0]}
        no_contact=raw[:,0]
        if self.head=='elastic':
            # Input-dependent positive widths redistribute resolution across the whole support.
            widths=(.001+(1-.001*self.bins)*raw[:,1:1+self.bins].softmax(-1))*self.support
            edges=torch.cat([torch.zeros_like(widths[:,:1]),widths.cumsum(-1)],-1)
            mass=raw[:,1+self.bins:].softmax(-1);centers=(edges[:,:-1]+edges[:,1:])/2
            return {'no_contact_logit':no_contact,'edges':edges,'mass':mass,'mean':(mass*centers).sum(-1)}
        mean=raw[:,1].sigmoid()*self.support;sigma=(.01+.49*raw[:,2].sigmoid())*self.support
        return {'no_contact_logit':no_contact,'mean':mean,'sigma':sigma}


def objective(out, target, task, support):
    if task=='future_contact':return nn.functional.binary_cross_entropy_with_logits(out['logit'],target[:,0])
    no=target[:,0];loss=nn.functional.binary_cross_entropy_with_logits(out['no_contact_logit'],no,reduction='none')
    valid=no<.5
    if valid.any():
        lo,hi=target[valid,1],target[valid,2]
        if (lo<0).any() or (hi>support).any() or (hi<=lo).any():raise ValueError('Distance interval outside declared support')
        if 'edges' in out:
            left=out['edges'][valid,:-1];right=out['edges'][valid,1:]
            overlap=(torch.minimum(right,hi[:,None])-torch.maximum(left,lo[:,None])).clamp_min(0)
            probability=(out['mass'][valid]*overlap/(right-left).clamp_min(1e-8)).sum(-1)
        else:
            mean=out['mean'][valid];sigma=out['sigma'][valid]
            cdf=lambda x:.5*(1+torch.erf((x-mean)/(sigma*math.sqrt(2))))
            probability=(cdf(hi)-cdf(lo))/(cdf(torch.full_like(mean,support))-cdf(torch.zeros_like(mean))).clamp_min(1e-8)
        loss=loss.clone();loss[valid]+= -probability.clamp_min(1e-8).log()
    return loss.mean()


@torch.no_grad()
def evaluate(model, loader, task, support):
    model.eval();losses=[];targets=[];predictions=[]
    for im,feat,target in loader:
        out=model(im,feat);losses.append((len(im),float(objective(out,target,task,support))))
        if task=='future_contact':predictions.extend(out['logit'].sigmoid().tolist());targets.extend(target[:,0].tolist())
        else:
            predictions.extend(out['mean'].tolist());targets.extend(((target[:,1]+target[:,2])/2).tolist())
    metrics={'loss':sum(n*l for n,l in losses)/max(sum(n for n,l in losses),1),'samples':len(targets)}
    y=np.asarray(targets);p=np.asarray(predictions)
    if len(y) and task=='future_contact':
        metrics.update(brier=float(np.mean((p-y)**2)),accuracy=float(np.mean((p>=.5)==y)))
        for label,name in ((1,'recall_contact'),(0,'recall_no_contact')):
            metrics[name]=None if not np.any(y==label) else float(np.mean((p[y==label]>=.5)==label))
    return metrics


def verify_dataset(path, allow_synthetic=False):
    manifest=read_json(path/'manifest.json');file=path/'samples.jsonl'
    if hashlib.sha256(file.read_bytes()).hexdigest()!=manifest['samples_sha256']:raise ValueError('Dataset manifest hash mismatch')
    if not manifest['train_ready']:raise ValueError('数据尚未满足训练条件：'+'；'.join(manifest['blocking_reasons']))
    if manifest['evidence']!='real_devices' and not allow_synthetic:raise ValueError('Synthetic fixture requires explicit smoke-test mode')
    rows=read_jsonl(file);groups={};counts={s:0 for s in ('train','val','test')};capture_splits={}
    for row in rows:
        group=row['object_id'];split=row['split']
        if split not in counts:raise ValueError('Invalid split')
        if group in groups and groups[group]!=split:raise ValueError('Object leakage across splits')
        groups[group]=split;counts[split]+=1
        for key in ('image0','image1'):
            image=Path(row[key]).resolve();root=path.parent.parent.resolve()
            if not _data_root.within(image, root) or not image.is_file():raise ValueError('Image is missing or outside this collection root')
        if not all(isinstance(x,(int,float)) and math.isfinite(x) for x in row['features']):raise ValueError('Non-finite input features')
        expected=44 if manifest['task']=='future_contact' else 48
        if len(row['features'])!=expected:raise ValueError('Unexpected feature dimension')
        if manifest['task']=='future_contact' and row['target'] not in (0,1):raise ValueError('Invalid binary target')
    if any(n<8 for n in counts.values()) or len(groups)<3:raise ValueError('Insufficient independent train/val/test objects')
    for source in manifest.get('sources',[]):
        for kind,digest in source.get('raw_sha256',{}).items():
            key=(kind,digest)
            if key in capture_splits and capture_splits[key]!=source['split']:raise ValueError('Raw capture leakage across splits')
            capture_splits[key]=source['split']
        session=path.parent.parent/'sessions'/source['session_id']
        for file,key in [(session/'annotations.json','annotations_sha256'),(session/'derived/quality.json','quality_sha256')]:
            if hashlib.sha256(file.read_bytes()).hexdigest()!=source[key]:raise ValueError('Session labels changed; rebuild dataset')
    return manifest,rows


def fit(path, config, head='continuous', smoke=False, output=None):
    path=Path(path);manifest,rows=verify_dataset(path,allow_synthetic=smoke);cfg=dict(config['training'])
    if cfg['device']!='cpu':raise ValueError('此开发入口固定CPU；GPU研究作业由既有研究计划调度')
    seed=int(cfg['seed']);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(min(int(cfg['threads']),4))
    dest=Path(output) if output else path.parent.parent/'training'/f"{time.strftime('%Y%m%d-%H%M%S')}-{head}"
    dest.mkdir(parents=True,exist_ok=False);start=time.monotonic();task=manifest['task'];support=float(cfg['distance_support_m'])
    model=ContactModel(len(rows[0]['features']),task,head,cfg['elastic_bins'],support)
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
    loaders={s:DataLoader(ContactDataset([r for r in rows if r['split']==s],cfg['image_size'],task),batch_size=cfg['batch_size'],shuffle=s=='train',num_workers=0) for s in ('train','val','test')}
    history=[];best=float('inf');best_state=None;steps=0;reason='epochs_complete';status='running'
    dump_json(dest/'status.json',{'status':status,'dataset_id':manifest['dataset_id'],'head':head,'started_at':time.time(),'evidence':manifest['evidence']})
    try:
        for epoch in range(cfg['epochs']):
            model.train();total=0;loss_sum=0
            for image,features,target in loaders['train']:
                if steps>=cfg['maximum_steps'] or time.monotonic()-start>=cfg['maximum_seconds']:
                    reason='finite_limit';break
                optimizer.zero_grad(set_to_none=True);loss=objective(model(image,features),target,task,support)
                if not torch.isfinite(loss):raise ValueError('Non-finite loss')
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();steps+=1;total+=len(image);loss_sum+=float(loss.detach())*len(image)
            val=evaluate(model,loaders['val'],task,support);history.append({'epoch':epoch+1,'train_loss':loss_sum/max(total,1),'val':val,'steps':steps})
            if val['loss']<best:
                best=val['loss'];best_state={k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}
            dump_json(dest/'progress.json',{'epoch':epoch+1,'steps':steps,'elapsed_s':time.monotonic()-start,'history':history})
            if reason=='finite_limit':break
        if best_state is None or steps==0:raise ValueError('No completed optimization step')
        np.savez_compressed(dest/'checkpoint.npz',**best_state)
        model.load_state_dict({k:torch.from_numpy(v) for k,v in best_state.items()})
        test=evaluate(model,loaders['test'],task,support)
        report={'status':'complete','stop_reason':reason,'task':task,'head':head,'steps':steps,'elapsed_s':time.monotonic()-start,
                'dataset_id':manifest['dataset_id'],'dataset_manifest_sha256':hashlib.sha256((path/'manifest.json').read_bytes()).hexdigest(),
                'evidence':'synthetic_software_smoke' if smoke else 'user_capture_development_baseline',
                'test':test,'history':history,'config':cfg,'parameter_count':sum(p.numel() for p in model.parameters()),
                'claim_boundary':'A small development baseline, not original IEBins reproduction, calibrated geometry, paper-level improvement or robot control evidence.'}
        dump_json(dest/'report.json',report);dump_json(dest/'status.json',report);return report
    except Exception as exc:
        dump_json(dest/'status.json',{'status':'failed','error':str(exc),'elapsed_s':time.monotonic()-start,'steps':steps});raise


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--config',required=True)
    p.add_argument('--head',choices=['continuous','elastic'],default='continuous');p.add_argument('--smoke',action='store_true');p.add_argument('--output')
    a=p.parse_args();print(json.dumps(fit(a.dataset,read_json(a.config),a.head,a.smoke,a.output),ensure_ascii=False))
if __name__=='__main__':main()
