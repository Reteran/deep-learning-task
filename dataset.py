import torch
from torch import nn
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import pandas as pd
from PIL import Image

class sign_data(Dataset):
    def __init__(self, root, csv_name, transform=None):
        self.root = root
        self.df = pd.read_csv(f'{root}/{csv_name}')
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(f'{self.root}/{row['Path']}').convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, int(row['ClassId'])

