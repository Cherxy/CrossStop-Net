import argparse
import time
from itertools import islice
import json
import math
import os
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'

import cv2
import numpy as np
import py_sod_metrics
import torch
import torch.nn.functional as F
from torch import distributed as dist, optim
from torch.backends import cudnn
from torch.utils.data import DataLoader

import config
from datasets import ImageFolder
from misc import AvgMeter, count_parameters, set_seed
from model import SaliencyModel

os.environ['HF_HUB_CACHE'] = os.path.dirname(config.local_eva02_weight_path)
cudnn.benchmark = False


def validate(model, val_loader, device, amp, limit):
    model.eval()
    SM = py_sod_metrics.Smeasure()
    MAE = py_sod_metrics.MAE()
    FM = py_sod_metrics.Fmeasure()
    EM = py_sod_metrics.Emeasure()
    error = pixels = intersection = predicted = foreground = 0
    image_maes = []
    val_images = 0

    with torch.inference_mode():
        for inputs, _, shapes, names, gt_paths in islice(val_loader, limit):
            inputs = inputs.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=amp):
                pred = model(inputs)
            orig_h, orig_w = shapes[0][0].item(), shapes[0][1].item()
            scores = F.interpolate(pred.float(), size=(orig_h, orig_w), mode='bilinear',
                                   align_corners=False).sigmoid()[0, 0].cpu().numpy()
            if not np.isfinite(scores).all():
                raise RuntimeError(f'Non-finite validation prediction: {names[0]}')
            gt_np = cv2.imread(gt_paths[0], cv2.IMREAD_GRAYSCALE)
            if gt_np is None or gt_np.shape != scores.shape:
                raise ValueError(f'Invalid validation mask: {gt_paths[0]}')
            target = gt_np > 128
            res = np.rint(scores * 255).astype(np.uint8)
            SM.step(res, gt_np)
            MAE.step(res, gt_np)
            FM.step(res, gt_np)
            EM.step(res, gt_np)
            val_images += 1
            image_maes.append(float(np.abs(scores - target).mean(dtype=np.float64)))
            binary = scores >= 0.5
            error += np.abs(scores - target).sum(dtype=np.float64)
            pixels += target.size
            intersection += np.count_nonzero(binary & target)
            predicted += np.count_nonzero(binary)
            foreground += np.count_nonzero(target)

    return {
        'sm': float(SM.get_results()['sm']) if val_images else 0.0,
        'sod_mae': float(MAE.get_results()['mae']) if val_images else 1.0,
        'max_f': float(FM.get_results()['fm']['curve'].max()) if val_images else 0.0,
        'max_e': float(EM.get_results()['em']['curve'].max()) if val_images else 0.0,
        'mae': float(np.mean(image_maes)),
        'pixel_mae': float(error / pixels),
        'mean_e': float(EM.get_results()['em']['curve'].mean()),
        'dice': 2 * intersection / (predicted + foreground) if predicted + foreground else 1.0,
        'val_images': val_images,
    }



from objectives import losses
from memory import enable_recompute
from inference_data import EvalImages
import random


def groups(model):
    buckets = {True: [], False: []}
    for name, p in model.named_parameters():
        if p.requires_grad:
            buckets[p.ndim > 1 and 'norm' not in name].append(p)
    return [dict(params=params, weight_decay=config.WEIGHT_DECAY if decay else 0.)
            for decay, params in buckets.items()]


def stage(model, opt, epoch):
    model.train()
    ratio = (epoch - 1) / (config.EPOCHS - 1)
    lr = config.LR * (0.05 + 0.95 * (1 + math.cos(math.pi * ratio)) / 2)
    for group in opt.param_groups:
        group['lr'] = lr


def save(obj,path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    args=parser.parse_args()
    out=Path(config.CKPT_PATH)
    out.mkdir(exist_ok=args.resume,parents=True)
    set_seed(config.SEED)
    cv2.setNumThreads(1)
    tr=ImageFolder(config.train_root,mode='train',trainsize=config.SCALE)
    va=EvalImages(config.val_root,mode='test',trainsize=config.SCALE)
    assert len(tr)==4040 and len(va)==250
    dl=DataLoader(tr,batch_size=config.BATCH_SIZE,num_workers=4,shuffle=True,pin_memory=True)
    vl=DataLoader(va,batch_size=1,num_workers=4,pin_memory=True)
    model=SaliencyModel()
    assert model.backbone.load_report['loaded']
    assert all(not p.requires_grad for p in model.backbone.backbone.parameters())
    assert count_parameters(model)['trainable'] == 3157130
    print('Initialization', config.INITIALIZATION, 'resume', args.resume)
    model.cuda()
    print('Parameters',count_parameters(model),'train',len(tr),'val',len(va))
    enable_recompute(model)
    opt=optim.AdamW(groups(model),lr=config.LR)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024)
    hist=[]
    last=out/'Model_Last.pth'
    if args.resume:
        ck=torch.load(last,map_location='cpu',weights_only=True,mmap=True)
        assert ck['exp_name'] == config.EXP_NAME
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        scaler.load_state_dict(ck['amp'])
        hist=ck['history']
        torch.random.set_rng_state(ck['rng'])
        torch.cuda.set_rng_state(ck['cuda_rng'])
        random.setstate(ck['python'])
        assert len(hist)==ck['epoch']
        del ck
    else:
        (out/'config.json').write_text(json.dumps({k:v for k,v in vars(config).items()
          if k.isupper() or k in ['train_root','val_root','test_root']},indent=2))
    for epoch in range(len(hist)+1,config.EPOCHS+1):
        stage(model,opt,epoch)
        print(time.strftime('%F %T'),'Starting',epoch,'lr', [g['lr'] for g in opt.param_groups],
              'params',count_parameters(model)['trainable'])
        opt.zero_grad(set_to_none=True)
        start=time.monotonic()
        totals=torch.zeros(6,device='cuda',dtype=torch.float64)
        samples=0
        acc=config.ACCUMULATE
        for i,(x,y,*_) in enumerate(dl,1):
            x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True)
            with torch.amp.autocast('cuda'):
                output=model(x,return_aux=True)
            loss,parts=losses(output,y,x)
            if not torch.isfinite(loss): raise FloatingPointError((epoch,i,parts))
            length=min(acc,len(dl)-((i-1)//acc)*acc)
            scaler.scale(loss/length).backward()
            if i%acc==0 or i==len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),config.CLIP_GRAD)
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale()<1e-5: raise FloatingPointError('AMP scale collapsed')
                opt.zero_grad(set_to_none=True)
            totals+=x.size(0)*torch.cat([loss.detach().reshape(1),parts])
            samples+=x.size(0)
            del loss,parts,output
            if i==1 or i%40==0 or i==len(dl):
                print(time.strftime('%F %T'),f'Epoch {epoch}/{config.EPOCHS} batch {i}/{len(dl)}',
                      'loss/seg/cra/dtd/rank/pairs', [round(v,5) for v in (totals/samples).tolist()],
                      'AMP',scaler.get_scale(),'peak MiB',torch.cuda.max_memory_reserved()//2**20)
        val=validate(model,vl,'cuda',True,None)
        assert val['val_images']==250 and all(math.isfinite(v) for v in val.values())
        fields=('train_loss','seg','relation','transition','competition','pairs_per_batch')
        row=dict(epoch=epoch,**dict(zip(fields,(totals/samples).tolist())),**val,
                 duration=time.monotonic()-start)
        hist.append(row)
        best=max(hist,key=lambda r:r['sm'])
        state=dict(epoch=epoch,model=model.state_dict(),metrics=row,exp_name=config.EXP_NAME)
        if best['epoch']==epoch: save(state,out/'Model_Best.pth')
        save(dict(**state,opt=opt.state_dict(),amp=scaler.state_dict(),history=hist,
                  rng=torch.random.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
                  python=random.getstate()),last)
        tmp=out/'metrics.tmp'
        tmp.write_text(''.join(json.dumps(r)+'\n' for r in hist))
        tmp.replace(out/'metrics.jsonl')
        print(time.strftime('%F %T'),row,'best',best['epoch'],best['sm'])
    assert len(hist)==config.EPOCHS


if __name__=='__main__':
    run()
