import logging

import torch
import torch.nn.functional as F
from open_clip import get_input_dtype, get_tokenizer

from ..distributed import is_master
from ..precision import get_autocast
from ..metrics import get_clip_metrics, maybe_compute_generative_loss


import jsonlines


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



def run_retrieval(model, dataloader, epoch, args):
    metrics = {}
    if not is_master(args):
        return metrics

    autocast = get_autocast(args.precision)
    input_dtype = get_input_dtype(args.precision)

    device = torch.device(args.device)
    model.eval()

    num_samples = 0
    samples_per_val = dataloader.num_samples
    cumulative_loss = 0.0
    cumulative_gen_loss = 0.0
    all_image_features, all_text_features = [], []
    all_cos_sim = []

    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            images, text = batch["image"], batch["text"]
            images = images.to(device=args.device, dtype=input_dtype)
            text = text.to(args.device)

            with autocast():
                # model_out = model(images, texts)
                # raise RuntimeError( model )
                model_out = model(batch)
                # raise RuntimeError( model_out.keys() )
                image_features = model_out["image_features"]
                text_features = model_out["text_features"]
                # raise RuntimeError( image_features.shape, text_features.shape )
                image_features = F.normalize(image_features, dim=-1)
                text_features = F.normalize(text_features, dim=-1)
                cos_sim = F.cosine_similarity(image_features, text_features, dim=1)
                # raise RuntimeError( cos_sim )
                batch_size = images.shape[0]
                all_cos_sim.append(cos_sim.cpu())
            # end with

            num_samples += batch_size
            if is_master(args) and (i % 100) == 0:
                logging.info(
                    f"Eval Epoch: {epoch} [{num_samples} / {samples_per_val}]\t"
                )

        # end for
    # end torch.no_grad

    return all_cos_sim


def inter_sim_score(retrieval_dataname: str, model, data, epoch, args, tokenizer=None):
    logging.info('inter_sim_score')
    logging.info(f'>>> {retrieval_dataname} <<<')

    if tokenizer is None:
        tokenizer = get_tokenizer(args.model)
    autocast = get_autocast(args.precision)

    results = {}

    if retrieval_dataname in data:
        all_cos_sim = run_retrieval(model, data[retrieval_dataname].dataloader, epoch, args)
        cos_sim_tensor = torch.cat(all_cos_sim)
    # end if

    dataset_info = args.zeroshot_retrieval_dataset
    data_path = dataset_info[retrieval_dataname]['data_path']
    dataset_type = dataset_info[retrieval_dataname]['dataset_type']
    write_path = dataset_info[retrieval_dataname]['write_path']
    # raise RuntimeError( data_path, dataset_type, write_path )

    source_data = read_jsonl(data_path)
    new_data = []
    cos_sim_list = cos_sim_tensor.tolist()
    # for sample in source_data:
    for sample, cos_sim in zip(source_data, cos_sim_list):
        sample['sim_score'] = cos_sim
        new_data.append( sample )
        # raise RuntimeError( new_data )
    # end for
    write_jsonl(new_data, write_path)

    logging.info(f'>>> {retrieval_dataname} <<<')

    return results
