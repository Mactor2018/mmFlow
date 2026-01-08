import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import random
from torchvision import transforms

def center_crop_arr(pil_image, image_size):
    """
    Center cropping implementation from ADM.
    https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/guided_diffusion/image_datasets.py#L126
    """
    # ... implementation details ...
    pass


class PST900Dataset(Dataset):
    def __init__(self, data_root, image_size=256, transform=None):
        """
        data_root: e.g. /home/zyr/datasets/PST900_RGBT/train
        image_size: int or tuple (H, W). If tuple, resize to (H, W). If int, center crop to (S, S).
        """
        self.rgb_dir = os.path.join(data_root, 'rgb')
        self.thermal_dir = os.path.join(data_root, 'thermal')
        self.label_dir = os.path.join(data_root, 'labels')
        
        self.files = sorted([f for f in os.listdir(self.rgb_dir) if f.endswith('.png') or f.endswith('.jpg')])
        self.image_size = image_size
        
        # 定义基础变换
        if isinstance(image_size, (tuple, list)):
            self.spatial_transform = transforms.Compose([
                transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
            ])
        else:
            self.spatial_transform = transforms.Compose([
                transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
                # transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
            ])
        
        # 定义模态特定的归一化
        self.rgb_norm = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        self.thermal_norm = transforms.Normalize(mean=[0.5], std=[0.5])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_name = self.files[idx]
        rgb_path = os.path.join(self.rgb_dir, file_name)
        thermal_path = os.path.join(self.thermal_dir, file_name)
        
        # 尝试加载，带重试计数防止无限递归
        max_retries = min(10, len(self))  # 最多重试10次或数据集大小
        for retry in range(max_retries):
            try:
                rgb = Image.open(rgb_path).convert('RGB')
                thermal = Image.open(thermal_path).convert('L')
                break  # 成功加载，跳出循环
            except Exception as e:
                print(f"Error loading {file_name}: {e}")
                # 尝试下一张
                idx = (idx + 1) % len(self)
                file_name = self.files[idx]
                rgb_path = os.path.join(self.rgb_dir, file_name)
                thermal_path = os.path.join(self.thermal_dir, file_name)
        else:
            # 所有重试都失败了，返回一个空白张量
            print(f"Failed to load any image after {max_retries} retries, returning zeros")
            if isinstance(self.image_size, (tuple, list)):
                h, w = self.image_size
            else:
                h = w = self.image_size
            x = torch.zeros(4, h, w)
            y = torch.tensor(0, dtype=torch.long)
            return x, y

        # 确保 RGB 和 Thermal 的随机变换一致
        seed = np.random.randint(2147483647) 
        
        random.seed(seed)
        torch.manual_seed(seed)
        rgb = self.spatial_transform(rgb)
        
        random.seed(seed)
        torch.manual_seed(seed)
        thermal = self.spatial_transform(thermal)
        
        # 独立归一化
        rgb = self.rgb_norm(rgb)
        thermal = self.thermal_norm(thermal)
        
        # 拼接为 4 通道: (4, H, W)
        x = torch.cat([rgb, thermal], dim=0)
        
        # 返回 dummy label (0)，因为目前是生成任务，或者 y 用来做 condition 但这里先置 0
        y = torch.tensor(0, dtype=torch.long)
        
        return x, y

