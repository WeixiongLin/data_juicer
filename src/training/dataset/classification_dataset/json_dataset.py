import json
import torch
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler, IterableDataset, get_worker_info
from PIL import Image

from ..data_info import DataInfo
from ..csv_dataset import _get_csv_dataset
from ..rw_jsonlines import read_jsonl, write_jsonl



class ClassificationJsonDataset(Dataset):
    def __init__(self, input_filename, transforms, img_key, caption_key, tokenizer=None):
        with open(input_filename, 'r') as f:
            self.data_list = json.load(f)
        self.transforms = transforms
        self.tokenize = tokenizer
        self.img_key = img_key

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        # raise RuntimeError( self.transforms )
        sample = self.data_list[idx]
        image_path = sample[self.img_key]
        image_tensor = self.transforms(Image.open(image_path))
        # sample.update({self.img_key: image_tensor})

        new_sample = sample.copy()
        new_sample[self.img_key] = image_tensor
        # raise RuntimeError( new_sample.keys() )
        return new_sample


def get_json_dataset(args, dataset_path, dataset_split, preprocess_fn, is_train, epoch=0, tokenizer=None):
    dataset = ClassificationJsonDataset(dataset_path, preprocess_fn, img_key='image', caption_key='', tokenizer=None)
    # raise RuntimeError( len(dataset), dataset[0] )

    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None

    if dataset_split is not None:
        dataset = dataset[dataset_split]

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        # num_workers=2,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)
