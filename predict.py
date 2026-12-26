"""Standalone inference. No labels, training files required."""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF
import config
from datasets import resize_and_pad, IMG_EXTS
from checkpoint import load_model


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('source',type=Path,help='Image or directory of images')
    ap.add_argument('output',type=Path,help='New output directory')
    ap.add_argument('--checkpoint',type=Path,default=Path(config.PAPER_WEIGHTS))
    ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=ap.parse_args()
    files=[args.source] if args.source.is_file() else sorted(
        p for p in args.source.rglob('*') if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not files: ap.error('No supported images')
    model=load_model(args.checkpoint, args.device)
    args.output.mkdir(parents=True,exist_ok=False)
    for file in files:
        rel=Path(file.name) if args.source.is_file() else file.relative_to(args.source)
        with Image.open(file) as im:
            w,h=im.size
            x=TF.to_tensor(resize_and_pad(im.convert('RGB'),config.SCALE))
        x=TF.normalize(x,[.485,.456,.406],[.229,.224,.225])[None].to(args.device)
        with torch.autocast('cuda',enabled=x.is_cuda and config.AMP):
            z=model(x)
        p=F.interpolate(z.float(),(h,w),mode='bilinear',align_corners=False).sigmoid()[0,0]
        if not torch.isfinite(p).all(): raise FloatingPointError(file)
        for mode,mask in [('soft',(p*255).round()),('binary',(p>.5)*255)]:
            output=args.output/mode/rel.with_name(rel.name+'.png')
            output.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(mask.byte().cpu().numpy()).save(output)
    print('Saved',len(files),'probability maps and binary masks to',args.output)

if __name__=='__main__': main()
