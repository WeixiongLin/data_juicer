import ast
import json
import logging
import math
import os
import random
import braceexpand
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torchvision.datasets as datasets
import webdataset as wds
from PIL import Image
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler, IterableDataset, get_worker_info

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None

from .dataset import (
    DataInfo, SharedEpoch,
    get_csv_dataset, get_json_dataset, get_jsonl_dataset, get_patch_dataset,
    get_imagenet, get_retrieval_dataset, get_classification_dataset,
    get_dataset_fn,
)

    

def get_data(args, preprocess_fns, epoch=0, tokenizer=None):
    preprocess_train, preprocess_val = preprocess_fns
    data = {}   

    if args.train_data or args.dataset_type == "synthetic":
        data["train"] = get_dataset_fn(args.train_data, args.dataset_type)(
            args, preprocess_train, is_train=True, epoch=epoch, tokenizer=tokenizer)

    if args.val_data:
        data["val"] = get_dataset_fn(args.val_data, args.dataset_type)(
            args, preprocess_val, is_train=False, tokenizer=tokenizer)

    if args.imagenet_val is not None:
        data["imagenet-val"] = get_imagenet(args, preprocess_fns, "val")

    if args.imagenet_v2 is not None:
        data["imagenet-v2"] = get_imagenet(args, preprocess_fns, "v2")

    for retrieval_dataname in args.zeroshot_retrieval_dataset:
        data[retrieval_dataname] = get_retrieval_dataset(
            args, retrieval_dataname
        )(args=args, preprocess_fn=preprocess_val, is_train=False, tokenizer=tokenizer)

    # raise RuntimeError( args.zeroshot_classification_dataset )
    for classification_dataname in args.zeroshot_classification_dataset:
        data[classification_dataname] = get_classification_dataset(
            args, classification_dataname
        )(args=args, preprocess_fn=preprocess_val, is_train=False, tokenizer=tokenizer)
        # raise RuntimeError( classification_dataname, data[classification_dataname] )

    return data
