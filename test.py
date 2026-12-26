import argparse
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from inference_data import EvalImages as ImageFolder
from checkpoint import load_model

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_CACHE'] = os.path.dirname(config.local_eva02_weight_path)


def forward_tta(model, inputs):
    logits_sum = 0.0
    count = 0
    for scale in config.TEST_SCALES:
        if scale == 1.0:
            scaled = inputs
        else:
            size = [int(round(inputs.shape[-2] * scale)), int(round(inputs.shape[-1] * scale))]
            scaled = F.interpolate(inputs, size=size, mode='bilinear', align_corners=False)
        with torch.amp.autocast('cuda', enabled=config.AMP):
            pred = model(scaled)
        pred = F.interpolate(pred, size=inputs.shape[-2:], mode='bilinear', align_corners=False)
        logits_sum = logits_sum + pred
        count += 1

        if config.TEST_FLIP:
            with torch.amp.autocast('cuda', enabled=config.AMP):
                pred_flip = model(torch.flip(scaled, dims=[3]))
            pred_flip = torch.flip(pred_flip, dims=[3])
            pred_flip = F.interpolate(pred_flip, size=inputs.shape[-2:], mode='bilinear', align_corners=False)
            logits_sum = logits_sum + pred_flip
            count += 1
    return logits_sum / max(count, 1)


def main():
    parser = argparse.ArgumentParser(description='Generate CrossStop-Net benchmark predictions.')
    parser.add_argument('--scale', type=int, default=config.SCALE)
    parser.add_argument('--checkpoint', default=config.PAPER_WEIGHTS)
    args = parser.parse_args()
    ckpt_path = args.checkpoint
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'Checkpoint not found at: {ckpt_path}')

    model = load_model(ckpt_path, 'cuda')

    for dataset_name in config.TEST_DATASETS:
        print(f'\n[*] Inferencing on Dataset: {dataset_name}')
        dataset_root = os.path.join(config.test_root, dataset_name)
        if not os.path.exists(dataset_root):
            raise FileNotFoundError(dataset_root)

        test_set = ImageFolder(dataset_root, mode='test', trainsize=args.scale)
        if len(test_set) != config.SPLIT_COUNTS[dataset_name]:
            raise ValueError(f'Unexpected count in {dataset_name}')
        test_loader = DataLoader(test_set, batch_size=1, shuffle=False,
                                 num_workers=config.NUM_WORKERS_VAL, pin_memory=True)

        save_path = os.path.join(config.RESULTS_ROOT, config.EXP_NAME, dataset_name)
        binary_path = os.path.join(config.RESULTS_ROOT, config.EXP_NAME, 'binary', dataset_name)
        os.makedirs(save_path, exist_ok=True)
        os.makedirs(binary_path, exist_ok=True)

        with torch.no_grad():
            for inputs, _, shapes, img_names, _ in tqdm(test_loader, desc=f'Testing {dataset_name}', ncols=100, mininterval=10):
                inputs = inputs.cuda(non_blocking=True)
                pred = forward_tta(model, inputs)
                orig_h, orig_w = shapes[0][0].item(), shapes[0][1].item()
                res = F.interpolate(pred.float(), size=(orig_h, orig_w), mode='bilinear', align_corners=False)
                res = torch.sigmoid(res)
                scores = res[0, 0].cpu().numpy()
                if not np.isfinite(scores).all():
                    raise FloatingPointError(img_names[0])
                save_name = os.path.splitext(img_names[0])[0] + '.png'
                for folder, data in [(save_path, np.rint(scores * 255).astype(np.uint8)),
                                     (binary_path, (scores > 0.5).astype(np.uint8) * 255)]:
                    if not cv2.imwrite(os.path.join(folder, save_name), data):
                        raise OSError(save_name)

    print('\n[*] Inference completed successfully!')


if __name__ == '__main__':
    main()
