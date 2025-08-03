import logging

import torch
import torch.nn.functional as F
from tqdm import tqdm

from ..precision import get_autocast
from ..metrics import get_clip_metrics, maybe_compute_generative_loss

from .retrieval import zero_shot_retrieval
from .sim_score import inter_sim_score
from .classification import zero_shot_classification



def zero_shot_eval_backup(model, data, epoch, args, tokenizer=None):
    if 'imagenet-val' not in data and 'imagenet-v2' not in data:
        return {}
    if args.zeroshot_frequency == 0:
        return {}
    if (epoch % args.zeroshot_frequency) != 0 and epoch != args.epochs:
        return {}
    if args.distributed and not args.horovod:
        model = model.module

    logging.info('Starting zero-shot imagenet.')
    if tokenizer is None:
        tokenizer = get_tokenizer(args.model)

    logging.info('Building zero-shot classifier')
    autocast = get_autocast(args.precision)
    with autocast():
        classifier = build_zero_shot_classifier(
            model,
            tokenizer=tokenizer,
            classnames=IMAGENET_CLASSNAMES,
            templates=OPENAI_IMAGENET_TEMPLATES,
            num_classes_per_batch=10,
            device=args.device,
            use_tqdm=True,
        )

    logging.info('Using classifier')
    results = {}
    if 'imagenet-val' in data:
        top1, top5 = run(model, classifier, data['imagenet-val'].dataloader, args)
        results['imagenet-zeroshot-val-top1'] = top1
        results['imagenet-zeroshot-val-top5'] = top5
    if 'imagenet-v2' in data:
        top1, top5 = run(model, classifier, data['imagenet-v2'].dataloader, args)
        results['imagenetv2-zeroshot-val-top1'] = top1
        results['imagenetv2-zeroshot-val-top5'] = top5

    logging.info('Finished zero-shot imagenet.')

    return results


def zero_shot_eval(model, data, epoch, args, tokenizer=None):
    if args.zeroshot_frequency == 0:
        return {}
    if (epoch % args.zeroshot_frequency) != 0 and epoch != args.epochs:
        return {}
    if args.distributed and not args.horovod:
        model = model.module

    retrieval_metrics = {}
    for retrieval_dataname in args.zeroshot_retrieval_dataset:
        if retrieval_dataname in ['bts-infer']:
            inter_sim_score(retrieval_dataname, model, data, epoch, args, tokenizer)
            continue
        retrieval_metrics.update(zero_shot_retrieval(retrieval_dataname, model, data, epoch, args, tokenizer))

    classification_metrics = {}
    for classification_dataname in args.zeroshot_classification_dataset:
        classification_metrics.update(zero_shot_classification(classification_dataname, model, data, epoch, args, tokenizer))

    metrics = {}
    metrics.update(retrieval_metrics)
    metrics.update(classification_metrics)
    metrics = {"0shot/" + name: val for name, val in metrics.items()}

    return metrics

