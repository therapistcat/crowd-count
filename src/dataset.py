import torch
from torch.utils.data import Dataset
import os
import glob
from PIL import Image
import cv2
import numpy as np
import h5py
from torchvision import transforms

class CrowdDataset(Dataset):
    def __init__(self, root_path, transform=None, train=True):
        self.root_path = root_path
        self.transform = transform
        self.train = train
        # Assumes images are .jpg and density maps are .h5 (pre-generated)
        all_img_paths = glob.glob(os.path.join(root_path, '*.jpg'))
        self.img_paths = []
        for img_path in all_img_paths:
            gt_path = img_path.replace('.jpg', '.h5').replace('images', 'ground_truth')
            if os.path.exists(gt_path):
                self.img_paths.append(img_path)
        print(f"Loaded {len(self.img_paths)} images with ground truth.")
        
    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, index):
        img_path = self.img_paths[index]
        gt_path = img_path.replace('.jpg', '.h5').replace('images', 'ground_truth')
        
        img = Image.open(img_path).convert('RGB')
        
        gt_file = h5py.File(gt_path, 'r')
        target = np.asarray(gt_file['density'])
        
        if self.transform:
            img = self.transform(img)
            
        target = cv2.resize(target, (target.shape[1]//8, target.shape[0]//8), interpolation = cv2.INTER_CUBIC)*64
        
        return img, torch.from_numpy(target.copy())