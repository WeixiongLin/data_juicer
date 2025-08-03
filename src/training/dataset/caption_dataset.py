from .data_info import DataInfo

import transformers
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler, IterableDataset, get_worker_info
from torch.utils.data.distributed import DistributedSampler
import torch

from PIL import Image
import logging
import pandas as pd
import jsonlines

from .rw_jsonlines import read_jsonl, write_jsonl


def pad_token(tokens: torch.Tensor, max_seq_len = 100):
    padding = max_seq_len - tokens.shape[0]
    if padding > 0:
        tokens = torch.cat((tokens, torch.zeros(padding, dtype=torch.int64) - 1))
    elif padding < 0:
        tokens = tokens[:self.max_seq_len]
    mask = tokens.ge(0)  # mask is zero where we out of sequence
    tokens[~mask] = 0
    mask = mask.float()
    # raise RuntimeError( tokens.shape, mask.shape, tokens, mask )
    return tokens, mask


class PatchDataset(Dataset):
    def __init__(self, input_filename, transforms, img_key, caption_key, patch_key, sep="\t", tokenizer=None):
        logging.debug(f'Loading jsonl Patch data from {input_filename}.')

        data_list = read_jsonl(input_filename)[:50]
        self.images, self.image_ids, self.captions, self.patchs = [], [], [], []
        for item in data_list:
            self.images.append(item[img_key])
            self.captions.append(item[caption_key])
            self.patchs.append(item[patch_key])
            self.image_ids.append(item['image_id'])
        # end for

        self.transforms = transforms
        logging.debug('Done loading data.')

        self.tokenize = tokenizer

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        images = self.transforms(Image.open(str(self.images[idx])))
        encoded_text = self.tokenize([str(self.captions[idx])])

        if isinstance(encoded_text, transformers.tokenization_utils_base.BatchEncoding):
            input_ids = encoded_text['input_ids'][0]
        elif isinstance(encoded_text, torch.Tensor):
            input_ids = encoded_text[0]
        else:
            raise RuntimeError( type(encoded_text) )

        input_ids = torch.tensor(input_ids)
        padded_ids, masks = pad_token( input_ids )
        patchs = torch.tensor(self.patchs[idx])
        # [3, 224, 224], [77]
        # raise RuntimeError(images.shape, texts, patchs)
        return {
            'image': images, 'image_id': self.image_ids[idx],
            'patch': patchs, 'text': padded_ids, 'text_mask': masks,
            'raw_text': self.captions[idx],
        }


def _get_patch_dataset(args, input_filename, preprocess_fn, is_train, epoch=0, tokenizer=None):
    dataset = PatchDataset(
        input_filename,
        preprocess_fn,
        img_key=args.csv_img_key,
        caption_key=args.csv_caption_key,
        patch_key=args.csv_patch_key,
        sep=args.csv_separator,
        tokenizer=tokenizer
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


def get_patch_caption_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    input_filename = args.train_data if is_train else args.val_data
    assert input_filename
    return _get_patch_dataset(args, input_filename, preprocess_fn, is_train, epoch, tokenizer)
