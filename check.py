import os
from pathlib import Path
import cv2
import torch
import torch.nn.functional as F
import numpy as np
import config
from train import stage, groups, enable_recompute, set_seed, count_parameters
from model import SaliencyModel
from datasets import ImageFolder
from inference_data import EvalImages
from objectives import losses, competition
from test import forward_tta


def main():
    set_seed(config.SEED)
    cv2.setNumThreads(1)
    assert len(ImageFolder(config.train_root,'train',518))==4040
    for ds,n in config.SPLIT_COUNTS.items():
        assert len(EvalImages(os.path.join(config.test_root,ds),'test',518))==n
    x,_,shape,name,_=EvalImages(config.val_root,'test',518)[0]
    m=SaliencyModel()
    assert m.backbone.load_report['loaded']
    assert count_parameters(m)['trainable']==3157130
    assert all(not p.requires_grad for p in m.backbone.backbone.parameters())
    assert all(p.requires_grad for n,p in m.named_parameters() if not n.startswith('backbone.backbone.'))
    assert not m.decoder.dtd.gain.item() and all(not a.cra.gain.item() for a in m.backbone.block_adapters)
    assert not m.decoder.dtd.expand.weight[:196].count_nonzero().item()
    m.cuda().eval()
    print(count_parameters(m))
    with torch.no_grad():
        pred=forward_tta(m,x[None].cuda())
        prob=F.interpolate(pred.float(),size=tuple(shape.tolist()),mode='bilinear',align_corners=False).sigmoid()
        assert torch.isfinite(prob).all()
        print('Finite initial predictions', name, prob.shape)
    # A stronger interior edge at index 3 must compete with the exit at index 7.
    gt=torch.zeros(1,1,1,16)
    gt[...,0:8]=1
    rgb=torch.zeros(1,3,1,16)
    rgb[...,4:]=1
    edge=torch.zeros(1,3,1,15,requires_grad=True)
    terms=competition(edge,gt,rgb,.5)
    assert sum(t[1] for t in terms)==1
    terms[0][0].backward()
    assert edge.grad[0,2,0,7]<0 and edge.grad[0,2,0,3]>0
    for v in (0,1):
        assert sum(t[1] for t in competition(edge,gt*0+v,rgb,.5))==0
    enable_recompute(m)
    opt=torch.optim.AdamW(groups(m))
    loader=torch.utils.data.DataLoader(ImageFolder(config.train_root,'train',518),batch_size=config.BATCH_SIZE,shuffle=True)
    x,y,*_=next(iter(loader))
    x,y=x.cuda(),y.cuda()
    for ep in (1,2):
        stage(m,opt,ep)
        assert m.decoder.merge.training
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda'):
            outputs=m(x,True)
        total,parts=losses(outputs,y,x)
        print('stage',ep,'parts',parts.tolist(),count_parameters(m))
        total.backward()
        active=[(n,p) for n,p in m.named_parameters() if p.requires_grad]
        missing=[n for n,p in active if p.grad is None]
        assert not missing,missing
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),.5,error_if_nonfinite=True)
        for key in ('.cra.pair.', '.dtd.expand.', '.cra.gain', '.dtd.gain', '.merge.', '.stage_projectors.', '.up.weight', 'block_adapter_scales'):
            assert any(p.grad.abs().sum()>0 for n,p in active if key in n),key
        assert not any(p.grad is not None for p in m.backbone.backbone.parameters())
        assert torch.isfinite(total) and torch.isfinite(parts).all()
        opt.step()
        print('gradient norm',float(norm),'peak MiB',torch.cuda.max_memory_reserved()//2**20)
        del outputs,total
    print('PASS EVA-only initialization, inference and two full-batch optimization steps')

if __name__=='__main__': main()
