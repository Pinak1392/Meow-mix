from torch.utils.data import Dataset
from librosa import load
import os

def audio_loader(path, sample_rate):
    return load(path, sr=sample_rate)

class UnsupervisedDataset(Dataset):
    def __init__(self, directory, loader_func, transform=None, **kwargs):
        self.baseDir = directory
        self.paths = os.listdir(directory)
        self.len = len(self.paths)
        self.load = loader_func
        self.loader_kwargs = kwargs

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        return self.load(self.baseDir + "/" + self.paths[idx], **self.loader_kwargs)
