'''
Select image patches with DINO-S
'''
# %% 0. Import Packages
# import clip
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as pth_transforms
from einops import rearrange

import pandas as pd
from PIL import Image
import numpy as np

import jsonlines
import argparse

from typing import Sequence
from tqdm import tqdm
import random
import os
import sys

import vision_transformer as vits


CC3M_PATH = 'path/to/cc3m'
SAVE_PATH = 'path/to/data/save'


# %% 1. Define CONST
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arch', default='vit_small', type=str,
        choices=['vit_tiny', 'vit_small', 'vit_base'], help='Architecture (support only ViT atm).')
    parser.add_argument("--image_size", default=(480, 480), type=int, nargs="+", help="Resize image.")
    parser.add_argument('--patch_size', default=8, type=int, help='Patch resolution of the model.')
    parser.add_argument('--pretrained_weights', default='', type=str,
        help="Path to pretrained weights to load.")
    parser.add_argument("--checkpoint_key", default="teacher", type=str,
        help='Key to use in the checkpoint (example: "teacher")')
    parser.add_argument('--data-split', type=str, choices=['train', 'validation'])
    parser.add_argument('--patch-num', type=int, choices=[25, 49, 64, 81, 100])
    parser.add_argument("--threshold", type=float, default=None, help="""We visualize masks
        obtained by thresholding the self-attention maps to keep xx% of the mass.""")
    args = parser.parse_args()
    return args


def read_jsonl(file_path):
    data_list = []
    with jsonlines.open(file_path) as reader:
        for obj in reader:
            data_list.append(obj)
    return data_list

def write_jsonl(data_list, save_path, mode='w'):
    with jsonlines.open(save_path, mode=mode) as writer:
        for data in data_list:
            writer.write(data)



# 计算 heat_map
def extract_attention(model, img, caption: str, patch_num: int) -> torch.Tensor:
    img = img.to(device)
    # raise RuntimeError(model)

    # make the image divisible by the patch size
    b, c, w, h = img.shape
    w, h = w - w % args.patch_size, h - h % args.patch_size
    img = img[:, :w, :h]
    # raise RuntimeError( img.shape, w, h )

    w_featmap = img.shape[-2] // args.patch_size
    h_featmap = img.shape[-1] // args.patch_size

    attentions = model.get_last_selfattention(img.to(device))
    # raise RuntimeError('last attentions shape', attentions.shape)  # [1, 6, 901, 901]

    nh = attentions.shape[1] # number of head

    # we keep only the output patch attention
    attentions = attentions[:, :, 0, 1:].reshape(b, nh, -1)

    if args.threshold is not None:
        # we keep only a certain percentage of the mass
        val, idx = torch.sort(attentions)
        val /= torch.sum(val, dim=1, keepdim=True)
        cumval = torch.cumsum(val, dim=1)
        th_attn = cumval > (1 - args.threshold)
        idx2 = torch.argsort(idx)
        for head in range(nh):
            th_attn[head] = th_attn[head][idx2[head]]
        th_attn = th_attn.reshape(nh, w_featmap, h_featmap).float()
        # interpolate
        th_attn = nn.functional.interpolate(th_attn.unsqueeze(0), scale_factor=args.patch_size, mode="nearest")[0].cpu().numpy()

    attentions = attentions.reshape(b, nh, w_featmap, h_featmap)  # [256, 6, 30, 30]

    """
    if False:
        attentions = nn.functional.interpolate(attentions.unsqueeze(0), scale_factor=args.patch_size, mode="nearest")  # [1, gh, w, h]
    else:
        attentions = attentions.unsqueeze(0)
    """

    avg_attentions = torch.mean(attentions, dim=1)  # [256, 14, 14]
    # raise RuntimeError(avg_attentions.shape)

    # attentions = attentions.cpu().numpy()  # [6, 480, 480]
    # avg_attentions = avg_attentions[0].cpu().numpy()  # [480, 480]
    heat_maps = avg_attentions

    return heat_maps
# end def


def buid_model(arch, patch_size, pretrained_weights, checkpoint_key):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    # build model
    model = vits.__dict__[arch](patch_size=patch_size, num_classes=0)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    model.to(device)
    if os.path.isfile(pretrained_weights):
        state_dict = torch.load(pretrained_weights, map_location="cpu")
        if checkpoint_key is not None and checkpoint_key in state_dict:
            print(f"Take key {checkpoint_key} in provided checkpoint dict")
            state_dict = state_dict[checkpoint_key]
        # remove `module.` prefix
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        # remove `backbone.` prefix induced by multicrop wrapper
        state_dict = {k.replace("backbone.", ""): v for k, v in state_dict.items()}
        msg = model.load_state_dict(state_dict, strict=False)
        print('Pretrained weights found at {} and loaded with msg: {}'.format(args.pretrained_weights, msg))
    else:
        print("Please use the `--pretrained_weights` argument to indicate the path of the checkpoint to evaluate.")
        url = None
        if arch == "vit_small" and args.patch_size == 16:
            url = "dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth"
        elif arch == "vit_small" and args.patch_size == 8:
            url = "dino_deitsmall8_300ep_pretrain/dino_deitsmall8_300ep_pretrain.pth"  # model used for visualizations in our paper
        elif arch == "vit_base" and args.patch_size == 16:
            url = "dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth"
        elif arch == "vit_base" and args.patch_size == 8:
            url = "dino_vitbase8_pretrain/dino_vitbase8_pretrain.pth"
        if url is not None:
            print("Since no pretrained weights have been provided, we load the reference pretrained DINO weights.")
            state_dict = torch.hub.load_state_dict_from_url(url="https://dl.fbaipublicfiles.com/dino/" + url)
            model.load_state_dict(state_dict, strict=True)
        else:
            print("There is no reference weights available for this model => We use random weights.")
    # end if
    return model
# end def


class CC3MDataset(Dataset):
    def __init__(self, images: Sequence[str], texts: Sequence[str]):
        assert len(images) == len(texts)
        self.images = images
        self.texts = texts

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_path = self.images[idx]

        # open image
        with open(image_path, 'rb') as f:
            img = Image.open(f)
            img = img.convert('RGB')
        transform = pth_transforms.Compose([
            pth_transforms.Resize(args.image_size),
            pth_transforms.ToTensor(),
            pth_transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        image = transform(img)

        caption = self.texts[idx]
        return {'image': image, 'caption': caption, 'image_path': image_path}
    
# end class


# %%

if __name__ == '__main__':
    args = parse_args()
    model = buid_model(
        arch=args.arch, patch_size=args.patch_size,
        pretrained_weights=args.pretrained_weights,
        checkpoint_key=args.checkpoint_key
    )

    DATA_SPLIT = args.data_split

    PATCH_NUM = args.patch_num

    MODEL_NAME = 'RN50'
    device = "cuda" if torch.cuda.is_available() else "cpu"

    SOURCE_FILE_NAME = {
        'train': 'train_full.csv',
        'validation': 'validation_full.csv',
    }[args.data_split]

    df = pd.read_csv(f'{CC3M_PATH}/{SOURCE_FILE_NAME}', sep=',')
    data_images = df['image'].tolist()
    data_captions = df['caption'].tolist()
    # raise RuntimeError(len(data_images), len(data_captions))

    assert len(data_images) == len(data_captions), 'image & caption num dont match'

    DATA_SIZE = len(data_images)
    BATCH_SIZE = 256

    data_list = []

    dataset = CC3MDataset(data_images, data_captions)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=8)
    # batch = next(iter(dataloader))

    # for idx in tqdm(range(DATA_SIZE)):
    for batch in tqdm(dataloader):
        images, captions = batch['image'], batch['caption']
        image_paths = batch['image_path']
        # raise RuntimeError(images.shape, image_paths)
        # image_path, caption = data_images[idx], data_captions[idx]
        # image = Image.open(image_path)
        heat_maps = extract_attention(model, images, caption=captions, patch_num=PATCH_NUM)

        for image_path, caption, heat_map in zip(image_paths, captions, heat_maps):
            flat_heat = heat_map.flatten()
            sorted_heat, sorted_indices = torch.sort(flat_heat, descending=True)
            sampled_indice = sorted_indices[:PATCH_NUM]
            sampled_indice_list = sampled_indice.tolist()

            data_list.append({
                'image': image_path,
                'caption': caption,
                'patch': sampled_indice_list,
            })
        # end for
    # end for


    print('\033[32mdata_images\033[0m', len(data_images), data_images[0])
    print('\033[32mdata_captions\033[0m', len(data_captions), data_captions[0])

    write_jsonl(data_list, save_path=f'{SAVE_PATH}/patch_{PATCH_NUM}_{DATA_SPLIT}.jsonl')
