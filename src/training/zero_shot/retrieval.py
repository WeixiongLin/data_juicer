import logging

import torch
import torch.nn.functional as F
from open_clip import get_input_dtype, get_tokenizer

from ..distributed import is_master
from ..precision import get_autocast
from ..metrics import get_clip_metrics, maybe_compute_generative_loss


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

    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            images, text = batch["image"], batch["text"]
            images = images.to(device=args.device, dtype=input_dtype)
            text = text.to(args.device)

            with autocast():
                # model_out = model(images, texts)
                # raise RuntimeError( model )
                model_out = model(batch)
                image_features = model_out["image_features"]
                text_features = model_out["text_features"]
                logit_scale = model_out["logit_scale"]
                # features are accumulated in CPU tensors, otherwise GPU memory exhausted quickly
                # however, system RAM is easily exceeded and compute time becomes problematic
                all_image_features.append(image_features.cpu())
                all_text_features.append(text_features.cpu())
                logit_scale = logit_scale.mean()
                logits_per_image = logit_scale * image_features @ text_features.t()
                logits_per_text = logits_per_image.t()

                batch_size = images.shape[0]
                labels = torch.arange(batch_size, device=device).long()
                total_loss = (
                    F.cross_entropy(logits_per_image, labels) +
                    F.cross_entropy(logits_per_text, labels)
                ) / 2
                gen_loss = maybe_compute_generative_loss(model_out)
            # end with

            cumulative_loss += total_loss * batch_size
            num_samples += batch_size

            if is_master(args) and (i % 100) == 0:
                logging.info(
                    f"Eval Epoch: {epoch} [{num_samples} / {samples_per_val}]\t"
                    f"Clip Loss: {cumulative_loss / num_samples:.6f}\t")

        # end for
    # end torch.no_grad

    val_metrics = get_clip_metrics(
        image_features=torch.cat(all_image_features),
        text_features=torch.cat(all_text_features),
        logit_scale=logit_scale.cpu(),
    )
    loss = cumulative_loss / num_samples
    metrics.update(
        {**val_metrics, "clip_val_loss": loss.item(), "epoch": epoch, "num_samples": num_samples}
    )

    return metrics


def zero_shot_retrieval(retrieval_dataname: str, model, data, epoch, args, tokenizer=None):
    logging.info('zero_shot_retrieval')
    logging.info(f'>>> {retrieval_dataname} <<<')

    if tokenizer is None:
        tokenizer = get_tokenizer(args.model)
    autocast = get_autocast(args.precision)

    results = {}

    if retrieval_dataname in data:
        retrieval_metrics = run_retrieval(model, data[retrieval_dataname].dataloader, epoch, args)
        retrieval_metrics = {f'{retrieval_dataname}/{name}': val for name, val in retrieval_metrics.items()}
        results.update(retrieval_metrics)

    logging.info(f'>>> {retrieval_dataname} <<<')

    return results

