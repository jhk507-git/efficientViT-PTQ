from torch.utils.data import Dataset
import cv2

class ADE20KCalib(Dataset):
    def __init__(self, img_list_file, img_size=512):
        with open(img_list_file) as f:
            self.imgs = [line.strip() for line in f if line.strip()]
        self.img_size = img_size
    def __len__(self): return len(self.imgs)
    def __getitem__(self, idx):
        path = self.imgs[idx]
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        img = img.astype('float32')/255.0
        img = (img - 0.5)/0.5
        return img.transpose(2,0,1)

import glob, os, cv2
import numpy as np
import torch
from torch.utils.data import Dataset

class ADE20KVal(Dataset):
    def __init__(self, ade_root: str, img_size=512, split='validation', limit=0):
        img_dir = os.path.join(ade_root, 'images', split)
        ann_dir = os.path.join(ade_root, 'annotations', split)
        self.pairs = []
        for img_path in sorted(glob.glob(os.path.join(img_dir, '*.jpg'))):
            base = os.path.splitext(os.path.basename(img_path))[0]
            ann_path = os.path.join(ann_dir, base + '.png')
            if os.path.exists(ann_path):
                self.pairs.append((img_path, ann_path))
        if limit and len(self.pairs) > limit:
            self.pairs = self.pairs[:limit]
        self.img_size = img_size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        ip, lp = self.pairs[idx]
        img = cv2.imread(ip, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        img = img.astype('float32')/255.0
        img = (img - 0.5)/0.5                             # 캘리브와 동일 정규화
        img = torch.from_numpy(img.transpose(2,0,1))      # (3,H,W)

        lab = cv2.imread(lp, cv2.IMREAD_GRAYSCALE)        # 0..149, 미표기는 255일 수 있음
        lab = cv2.resize(lab, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        lab = torch.from_numpy(lab.astype(np.int64))      # (H,W)
        return img, lab
