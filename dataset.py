import os
import glob
import torch

import torchvision.transforms.v2 as T

from torch.utils.data import Dataset
from PIL import Image

TRANSFORM_OUT = T.Compose([
    T.Normalize(mean=[-1.0, -1.0, -1.0], std=[2.0, 2.0, 2.0]),          # [-1, 1] -> [0, 1]  (inverse of train normalize)
    T.ToPILImage(),                                                     # (C, H, W) float -> PIL
])

class ImageDataset(Dataset):
    def __init__(self, folder_path: str, resolution: int = 256, transform=None, trigger_word: str = None):
        self.images = glob.glob(os.path.join(folder_path, '*.png'))  # Assuming images are in PNG format
        # prompts are in txt files with the same name as the image
        self.labels = [os.path.splitext(os.path.basename(img))[0] for img in self.images]
        self.prompts = []
        for label in self.labels:
            prompt_path = os.path.join(folder_path, f'{label}.txt')
            if os.path.exists(prompt_path):
                with open(prompt_path, 'r') as f:
                    self.prompts.append(f.read().strip())
            else:
                self.prompts.append('')  # Default to empty prompt if not found

        def transform_prompt(prompt: str):
            if trigger_word:
                return f'{trigger_word} {prompt}'
            # remove \n
            prompt = prompt.strip()
            return prompt.replace('\n', ' ')

        self.transform = transform if transform else T.Compose([
            T.PILToTensor(),                                                    # uint8 (C, H, W) in [0, 255]
            T.Resize((resolution, resolution)),                                 # resize before float conversion
            T.ToDtype(torch.float32, scale=True),                               # -> float32 in [0.0, 1.0]
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),             # -> float32 in [-1.0, 1.0]
        ])

        for idx, img_path in enumerate(self.images):
            if not os.path.exists(img_path):
                raise FileNotFoundError(f"Image file not found: {img_path}")
            
            image = Image.open(img_path).convert('RGB')
            image = self.transform(image)

            self.images[idx] = image
        self.prompts = list(map(transform_prompt, self.prompts))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        prompts = self.prompts[idx]
        return image, prompts