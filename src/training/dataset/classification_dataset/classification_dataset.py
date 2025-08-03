from functools import partial

from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler, IterableDataset, get_worker_info
from datasets import load_dataset
from .hf_dataset import get_hf_dataset
from .json_dataset import get_json_dataset
from .jsonl_dataset import get_jsonl_dataset


def get_zeroshot_dataset_fn(dataset_path, dataset_type, dataset_split):
    if dataset_type == "hf":
        return partial(get_hf_dataset, dataset_path=dataset_path, dataset_split=dataset_split)
    if dataset_type == "json":  # 这个通常没有 patch
        return partial(get_json_dataset, dataset_path=dataset_path, dataset_split=dataset_split)
    if dataset_type == "jsonl":  # 这个是包含 patch 的
        return partial(get_jsonl_dataset, dataset_path=dataset_path, dataset_split=dataset_split)


def get_classification_dataset(args, classification_dataname):
    if classification_dataname not in [
        "imagenet-r", "imagenet-a", "imagenet-1k",
        "imagenet-r-nopatch", "imagenet-a-nopatch", "imagenet-1k-nopatch",
    ]:
        raise RuntimeError(classification_dataname)

    dataset_info = args.zeroshot_classification_dataset
    dataset_path = dataset_info[classification_dataname].get('dataset_path', None)
    dataset_type = dataset_info[classification_dataname].get('dataset_type', None)
    dataset_split = dataset_info[classification_dataname].get('dataset_split', None)

    return get_zeroshot_dataset_fn(dataset_path, dataset_type, dataset_split)
