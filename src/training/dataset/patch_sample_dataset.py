from .data_info import DataInfo

from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler, IterableDataset, get_worker_info
from torch.utils.data.distributed import DistributedSampler
import torch

from PIL import Image
import logging
import pandas as pd
import jsonlines

from .rw_jsonlines import read_jsonl, write_jsonl


class PatchDataset(Dataset):
    def __init__(
        self, input_filename, transforms, img_key, caption_key, patch_key,
        num_patches_keep, num_top_patches, full_patch_num,
        sep="\t", tokenizer=None,
    ):
        logging.debug(f'Loading jsonl Patch data from {input_filename}.')

        data_list = read_jsonl(input_filename)
        self.images, self.captions, self.patchs = [], [], []
        for item in data_list:
            self.images.append(item[img_key])
            self.captions.append(item[caption_key])
            self.patchs.append(item[patch_key])
        # end for

        self.transforms = transforms
        self.num_patches_keep = num_patches_keep
        self.num_top_patches = num_top_patches
        self.full_patch_num = full_patch_num
        logging.debug('Done loading data.')

        self.tokenize = tokenizer

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        images = self.transforms(Image.open(str(self.images[idx])))
        texts = self.tokenize([str(self.captions[idx])])[0]
        patchs = torch.tensor(self.patchs[idx])
        # [3, 224, 224], [77]
        # NOTE 试试看对于 patch100
        # 1. top50 的 patch 保留
        # 2. 剩下 50 patch 都从剩下的 (196 - 50) 个 patch 中 random sampling 产生

        # raise RuntimeError( self.num_patches_keep, self.num_top_patches, self.full_patch_num )
        top_patch_indice = torch.arange(self.num_top_patches)
        rand = torch.randn(self.full_patch_num - self.num_top_patches)
        rand_patch_indices = self.num_top_patches + rand.topk(self.num_patches_keep - self.num_top_patches, dim=-1).indices
        patch_indice = torch.cat([top_patch_indice, rand_patch_indices])
        # raise RuntimeError( top_patch_indice, rand_patch_indices, patch_indice )
        new_patchs = patchs[patch_indice]
        # raise RuntimeError( patchs, patch_indice, new_patchs )
        # print( f'\033[32mrand_patch_indices\033[0m: {rand_patch_indices}' )
        # raise RuntimeError( 'stop' )

        return {'image': images, 'text': texts, 'patch': new_patchs}


def _get_patch_dataset(args, input_filename, preprocess_fn, is_train, epoch=0, tokenizer=None):
    dataset = PatchDataset(
        input_filename,
        preprocess_fn,
        img_key=args.csv_img_key,
        caption_key=args.csv_caption_key,
        patch_key=args.csv_patch_key,
        num_patches_keep=args.patch_sample['num_patches_keep'],
        num_top_patches=args.patch_sample['num_top_patches'],
        full_patch_num=args.patch_sample['full_patch_num'],
        sep=args.csv_separator,
        tokenizer=tokenizer,
    )
    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def get_patch_sample_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    input_filename = args.train_data if is_train else args.val_data
    assert input_filename
    return _get_patch_dataset(args, input_filename, preprocess_fn, is_train, epoch, tokenizer)
