import math
import os
import random
from typing import Optional, Tuple

import torch
import torch.utils.data as data
from PIL import Image
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

import config

IMG_EXTS = ('.jpg', '.png', '.jpeg', '.bmp', '.tif', '.tiff')


def resolve_path(base_dir, root_dir, rel_path):
    if not rel_path:
        return None
    for cand in [
        os.path.join(base_dir, rel_path),
        os.path.join(base_dir, rel_path.lstrip('/\\')),
        os.path.join(root_dir, rel_path.lstrip('/\\')),
        rel_path,
    ]:
        if os.path.exists(cand):
            return cand
    return None


def find_subdir(base: str, candidates: Tuple[str, ...]) -> Optional[str]:
    for c in candidates:
        p = os.path.join(base, c)
        if os.path.isdir(p):
            return p
    return None


def get_pair_by_prefix(folder: str, prefix: str) -> Optional[str]:
    for ext in IMG_EXTS:
        p = os.path.join(folder, prefix + ext)
        if os.path.exists(p):
            return p
    return None


def make_dataset(roots, mode='train'):
    if isinstance(roots, str):
        roots = [roots]
    dataset_pairs = []
    rgb_names = ('Imgs', 'RGB', 'image', 'images', 'V', 'Left')
    gt_names = ('GT', 'GroundTruth', 'gt', 'masks', 'mask', 'ground-truth')

    for data_dir in roots:
        if not os.path.exists(data_dir):
            continue
        txt_path = os.path.join(data_dir, f'{mode}.txt')
        if os.path.exists(txt_path):
            with open(txt_path, 'r', encoding='utf-8') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) < 2:
                        continue
                    img_path = resolve_path(data_dir, data_dir, parts[0])
                    gt_path = resolve_path(data_dir, data_dir, parts[1])
                    if img_path and gt_path:
                        dataset_pairs.append((img_path, gt_path))
        else:
            p_rgb = find_subdir(data_dir, rgb_names)
            p_gt = find_subdir(data_dir, gt_names)
            if p_rgb and p_gt:
                images = sorted([x for x in os.listdir(p_rgb) if x.lower().endswith(IMG_EXTS)])
                for img_name in images:
                    prefix = os.path.splitext(img_name)[0]
                    gt_path = get_pair_by_prefix(p_gt, prefix)
                    if gt_path:
                        dataset_pairs.append((os.path.join(p_rgb, img_name), gt_path))
    return dataset_pairs


def resize_and_pad(img: Image.Image, target_size: int, is_mask: bool = False):
    if not config.KEEP_RATIO:
        interp = InterpolationMode.NEAREST if is_mask else InterpolationMode.BILINEAR
        return TF.resize(img, [target_size, target_size], interpolation=interp)

    w, h = img.size
    scale = min(target_size / max(h, 1), target_size / max(w, 1))
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    interp = InterpolationMode.NEAREST if is_mask else InterpolationMode.BILINEAR
    resized = TF.resize(img, [new_h, new_w], interpolation=interp)

    pad_h = target_size - new_h
    pad_w = target_size - new_w
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    fill = config.MASK_PAD_VALUE if is_mask else config.PAD_VALUE
    return TF.pad(resized, [left, top, right, bottom], fill=fill)


class ImageFolder(data.Dataset):
    def __init__(self, root, mode='train', trainsize=512):
        self.mode = mode
        self.trainsize = trainsize
        self.imgs = make_dataset(root, mode=mode)
        if len(self.imgs) == 0:
            raise RuntimeError(f'No valid image-mask pairs found in {root} | mode={mode}')

    def _sync_transform(self, img, mask):
        img = resize_and_pad(img, self.trainsize, is_mask=False)
        mask = resize_and_pad(mask, self.trainsize, is_mask=True)

        if self.mode == 'train':
            if random.random() > 0.5:
                img, mask = TF.hflip(img), TF.hflip(mask)
            if random.random() > 0.5:
                angle = random.choice([90, 180, 270])
                img = TF.rotate(img, angle, interpolation=InterpolationMode.BILINEAR)
                mask = TF.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)
            if random.random() > 0.5:
                img = TF.adjust_brightness(img, random.uniform(0.85, 1.15))
                img = TF.adjust_contrast(img, random.uniform(0.85, 1.15))
                img = TF.adjust_saturation(img, random.uniform(0.9, 1.1))

        img = TF.to_tensor(img)
        mask = (TF.to_tensor(mask) > 0.5).float()
        img = TF.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        return img, mask

    def __getitem__(self, index):
        img_path, gt_path = self.imgs[index]
        with Image.open(img_path) as opened:
            image = opened.convert('RGB')
        with Image.open(gt_path) as opened:
            mask = opened.convert('L')
        if image.size != mask.size:
            raise ValueError(f'Image and mask dimensions differ: {img_path}')

        orig_size = mask.size
        img, target = self._sync_transform(image, mask)
        return img, target, torch.tensor([orig_size[1], orig_size[0]]), os.path.basename(img_path), gt_path

    def __len__(self):
        return len(self.imgs)
