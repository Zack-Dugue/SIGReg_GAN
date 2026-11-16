from pathlib import Path
import lightning.pytorch as pl
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

class TinyVal(Dataset):
    def __init__(self, root, transform):
        self.root = root
        self.transform = transform
        self.files = [line.split('\t')[0] for line in (root/'val_annotations.txt').read_text().splitlines()]
    def __len__(self): return len(self.files)
    def __getitem__(self, index):
        with Image.open(self.root/'images'/self.files[index]) as im:
            return self.transform(im.convert('RGB')), 0

class CelebAImages(Dataset):
    def __init__(self, root, split, transform):
        self.transform = transform
        partition = {'train':'0','valid':'1','test':'2'}[split]
        candidates = [root, root/'celeba']
        found = next(((r/'list_eval_partition.txt', images)
                      for r in candidates for images in (r/'img_align_celeba',r/'img_align_celeba'/'img_align_celeba')
                      if (r/'list_eval_partition.txt').is_file() and images.is_dir()), None)
        if found is None:
            raise FileNotFoundError('CelebA needs list_eval_partition.txt and img_align_celeba/ under data-dir/celeba/ or data-dir/')
        annotation, images = found
        self.files = [images/tokens[0] for line in annotation.read_text().splitlines()
                      if len(tokens := line.split()) == 2 and tokens[1] == partition]
        if not self.files or not self.files[0].is_file() or not self.files[-1].is_file():
            raise FileNotFoundError('CelebA images referenced by list_eval_partition.txt were not found')
    def __len__(self): return len(self.files)
    def __getitem__(self, index):
        with Image.open(self.files[index]) as im:
            return self.transform(im.convert('RGB')), 0

class ImageData(pl.LightningDataModule):
    def __init__(self, name, root, batch_size, workers):
        super().__init__()
        self.name, self.root = name, Path(root)
        self.batch_size, self.workers = batch_size, workers
    def setup(self, stage=None):
        norm = [transforms.ToTensor(),transforms.Normalize((.5,)*3,(.5,)*3)]
        if self.name == 'tiny_imagenet':
            root = self.root/'tiny-imagenet-200'
            if not (root/'val'/'val_annotations.txt').is_file():
                raise FileNotFoundError(f'Extract tiny-imagenet-200 under {self.root}')
            self.train_ds = datasets.ImageFolder(root/'train', transforms.Compose([
                transforms.RandomCrop(64,padding=4,padding_mode='reflect'),transforms.RandomHorizontalFlip(),*norm]))
            self.val_ds = TinyVal(root/'val', transforms.Compose(norm))
        elif self.name == 'celeba':
            common = [transforms.CenterCrop(178), transforms.Resize((64,64),antialias=True)]
            self.train_ds = CelebAImages(self.root,'train',transforms.Compose(common+[transforms.RandomHorizontalFlip(),*norm]))
            self.val_ds = CelebAImages(self.root,'valid',transforms.Compose(common+norm))
        else: raise ValueError(f'Unknown dataset: {self.name}')
    def train_dataloader(self):
        return DataLoader(self.train_ds,batch_size=self.batch_size,shuffle=True,drop_last=True,
                          num_workers=self.workers,pin_memory=True,persistent_workers=self.workers>0)
    def val_dataloader(self):
        return DataLoader(self.val_ds,batch_size=self.batch_size,shuffle=False,
                          num_workers=self.workers,pin_memory=True,persistent_workers=self.workers>0)
