from ..data_info import DataInfo
from ..csv_dataset import _get_csv_dataset


def get_hf_dataset(args, dataset_path, dataset_split, preprocess_fn, is_train, epoch=0, tokenizer=None):
    dataset = load_dataset(dataset_path)
    # raise RuntimeError( dataset['test'], len(dataset['test']), dataset['test'][0] )

    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None

    if dataset_split is not None:
        dataset = dataset[dataset_split]

    def _preprocess_fn(samples):
        # raise RuntimeError( samples.keys(), type(samples) )
        samples['image'] = [preprocess_fn(img) for img in samples['image']]
        return samples

    dataset.set_transform(_preprocess_fn)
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
