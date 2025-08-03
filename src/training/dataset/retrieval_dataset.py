from functools import partial
from .csv_dataset import _get_csv_dataset
from .jsonl_dataset import _get_jsonl_dataset
from .patch_dataset import _get_patch_dataset
from .json_dataset import _get_json_dataset


def get_zeroshot_dataset_fn(data_path, dataset_type):
    if dataset_type == "webdataset":
        return get_wds_dataset
    elif dataset_type == "csv":
        return partial(_get_csv_dataset, input_filename=data_path)
    elif dataset_type == "json":
        return partial(_get_json_dataset, input_filename=data_path)
    elif dataset_type == 'jsonl':
        return partial(_get_jsonl_dataset, input_filename=data_path)
    elif dataset_type == 'patch':
        return partial(_get_patch_dataset, input_filename=data_path)
    elif dataset_type == "synthetic":
        return get_synthetic_dataset
    elif dataset_type == "auto":
        ext = data_path.split('.')[-1]
        if ext in ['csv', 'tsv']:
            return get_csv_dataset
        elif ext in ['tar']:
            return get_wds_dataset
        else:
            raise ValueError(
                f"Tried to figure out dataset type, but failed for extension {ext}.")
    else:
        raise ValueError(f"Unsupported dataset type: {dataset_type}")


def get_retrieval_dataset(args, retrieval_dataname):
    if retrieval_dataname not in ["flickr-1k", "mscoco-5k", "bts-infer"]:
        raise RuntimeError(retrieval_dataname)

    dataset_info = args.zeroshot_retrieval_dataset
    # raise RuntimeError( retrieval_dataname, dataset_info )

    data_path = dataset_info[retrieval_dataname]['data_path']
    dataset_type = dataset_info[retrieval_dataname]['dataset_type']
    # raise RuntimeError( data_path, dataset_type )

    return get_zeroshot_dataset_fn(data_path, dataset_type)

