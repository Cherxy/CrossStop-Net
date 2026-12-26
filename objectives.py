"""All targets are derived after joint geometric augmentation. No GT at inference."""
import torch
import torch.nn.functional as F
import config
from model.relations import endpoints
from loss import SaliencyLoss


def balanced(logits, target):
    # Average per-present-class losses, including fractional relation labels.
    mass = target.sum((0,2,3))
    sums = -(target*logits.log_softmax(1)).sum((0,2,3))
    return (sums/mass.clamp_min(1e-6)).sum()/(mass>0).sum().clamp_min(1)


def competition(edge, y, rgb, margin):
    # Horizontal rays. For vertical rays the caller transposes H and W.
    # Left-to-right: 8 FG followed by 8 BG. Reverse direction uses Enter.
    mag = (rgb[:,:,:,1:]-rgb[:,:,:,:-1]).square().sum(1,keepdim=True)
    strongest, idx = F.max_pool2d(mag,(1,7),1,return_indices=True)
    inside = F.avg_pool2d(y,(1,8),1)
    def gather(s,i):
        return s.flatten(2).gather(2,i.flatten(2)).reshape_as(i)
    middle = mag[...,7:-7]
    # Exit scores against Continue. Reverse the direction for a right-side FG.
    terms = []
    for cls, before, after, side in ((2,1,0,slice(None,-8)),(1,0,1,slice(8,None))):
        valid = ((inside[...,:-8]==before) & (inside[...,8:]==after) &
                 (strongest[...,side]>middle))
        score = edge[:,cls:cls+1]-edge[:,0:1]
        distractor = gather(score,idx[...,side])
        loss = F.softplus(margin+distractor-score[...,7:-7])
        terms.append(((loss*valid).sum(),valid.sum()))
    return terms


def losses(output, y, x):
    z, stages, edges = output
    assert len(stages)==4 and y.shape==z.shape
    seg = SaliencyLoss()(z,y)
    occupancy = F.avg_pool2d(y,14,14)
    rela, trans, pairs = [], [], []
    for d,(a,b) in enumerate(endpoints(occupancy)):
        target = torch.cat((a*b,a*(1-b)+(1-a)*b,(1-a)*(1-b)),1)
        rela.extend(balanced(s[d],target) for s in stages)
    rgb = x.float()*x.new_tensor([.229,.224,.225])[None,:,None,None]
    for d,(a,b) in enumerate(endpoints(y)):
        target = torch.cat((1-(a-b).abs(),(1-a)*b,a*(1-b)),1)
        trans.append(balanced(edges[d],target))
        args = (edges[d],y,rgb)
        if d:
            args = tuple(t.transpose(2,3) for t in args)
        pairs.extend(competition(*args,config.MARGIN))
    count = sum(v for _,v in pairs)
    rank = sum(v for v,_ in pairs)/count.clamp_min(1)
    aux = [torch.stack(rela).mean(),torch.stack(trans).mean(),rank]
    total = seg+sum(w*l for w,l in zip(config.AUX,aux))
    return total, torch.stack([seg,*aux,count]).detach()
