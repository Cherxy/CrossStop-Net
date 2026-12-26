"""Evaluation only. The original label dimensions define the output grid."""
from pathlib import Path
from PIL import Image
import torch
from torchvision.transforms import functional as TF
from datasets import ImageFolder, resize_and_pad


class EvalImages(ImageFolder):
    def __getitem__(self, index):
        if self.mode != 'test':
            raise ValueError('EvalImages requires mode=test')
        image_path, mask_path = self.imgs[index]
        with Image.open(image_path) as image:
            rgb = resize_and_pad(image.convert('RGB'), self.trainsize, is_mask=False)
        with Image.open(mask_path) as mask:
            width, height = mask.size
        x = TF.normalize(TF.to_tensor(rgb), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        return x, 0, torch.tensor([height, width]), Path(image_path).name, mask_path
