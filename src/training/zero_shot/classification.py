import logging
import json

import torch
import torch.nn.functional as F

from tqdm import tqdm

from open_clip import get_input_dtype, get_tokenizer, build_zero_shot_classifier, \
    IMAGENET_CLASSNAMES, IMAGENET_R_CLASSNAMES, IMAGENET_A_CLASSNAMES, \
    OPENAI_IMAGENET_TEMPLATES
from ..precision import get_autocast
from ..metrics import get_clip_metrics, maybe_compute_generative_loss
from collections import defaultdict



import matplotlib.pyplot as plt
def draw_hist(scores):
    # 使用plt.hist()绘制直方图
    plt.hist(scores, bins=20, color='blue', alpha=0.7)

    # 添加标题和标签
    plt.title('ACC Distribution')
    plt.xlabel('ACC')
    plt.ylabel('#Class')
    # 显示图表
    plt.savefig('/mnt/share/weixionglin/tldr/code/open_clip/acc_distribution.png')


def accuracy(output, target, topk=(1,)):
    pred = output.topk(max(topk), 1, True, True)[1].t()
    # raise RuntimeError( pred.shape, target.shape )  # [topk, B], [B]
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    return [float(correct[:k].reshape(-1).float().sum(0, keepdim=True).cpu().numpy()) for k in topk]


def accuracy_per_class(
    output, target,
    topk=(1,), acc_per_class: defaultdict = None, num_class_sample: defaultdict = None,
):
    pred = output.topk(max(topk), 1, True, True)[1].t()
    # raise RuntimeError( pred.shape, target.shape )  # [topk, B], [B]
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    acc = [float(correct[:k].reshape(-1).float().sum(0, keepdim=True).cpu().numpy()) for k in topk]
    # print(f'\033[32mpred\033[0m: {pred}')
    # print(f'\033[32mtarget\033[0m: {target}')
    # print(f'\033[32mcorrect\033[0m: {correct}')

    for k in topk:
        correct_per_sample = correct[:5].sum(0)  # [B]
        # print(f'\033[32mcorrect_per_sample\033[0m: {correct_per_sample}')
        for idx, class_id in enumerate(target.tolist()):
            acc_per_class[class_id] += correct_per_sample[idx].item()
            num_class_sample[class_id] += 1
    # end for

    # raise RuntimeError( acc_per_class )
    # raise RuntimeError( acc )
    # return acc_per_class


def run_classification_imagenetr(model, classifier, dataloader, args):
    autocast = get_autocast(args.precision)
    input_dtype = get_input_dtype(args.precision)

    with torch.no_grad():
        top1, top5, n = 0., 0., 0.

        pbar = tqdm(total=len(dataloader), desc='run classification')
        for i, batch in enumerate(dataloader):
            images = batch['image']
            # raise RuntimeError( batch.keys() )
            target = batch['class_label_imagenet_r']
            # raise RuntimeError( images.shape, target.shape, patch_ids.shape )
            images = images.to(device=args.device, dtype=input_dtype)
            target = target.to(device=args.device, dtype=input_dtype)

            patch_ids = batch['patch']
            patch_ids = patch_ids.to(device=args.device, dtype=input_dtype)
            # target = target.to(args.device)
            with autocast():
                # predict
                image_features = model.encode_image(image=images, patch=patch_ids)
                # output = model(batch)
                # image_features = output['image_features'] if isinstance(output, dict) else output[0]
                # raise RuntimeError( image_features.shape, classifier.shape )
                logits = 100. * image_features @ classifier  # shape = [B, class_num]
                # raise RuntimeError( logits.shape )

            # measure accuracy
            acc1, acc5 = accuracy(logits, target, topk=(1, 5))
            top1 += acc1
            top5 += acc5
            n += images.size(0)
            pbar.update(1)
        # end for

    top1 = (top1 / n)
    top5 = (top5 / n)

    # raise RuntimeError(top1, top5)
    return top1, top5


def run_classification_imagenetr_nopatch(model, classifier, dataloader, args):
    autocast = get_autocast(args.precision)
    input_dtype = get_input_dtype(args.precision)

    with torch.no_grad():
        top1, top5, n = 0., 0., 0.

        pbar = tqdm(total=len(dataloader), desc='run classification')
        for i, batch in enumerate(dataloader):
            images = batch['image']
            target = batch['class_label_imagenet_r']
            images = images.to(device=args.device, dtype=input_dtype)
            target = target.to(device=args.device, dtype=input_dtype)
            with autocast():
                image_features = model.encode_image(image=images)
                logits = 100. * image_features @ classifier  # shape = [B, class_num]

            acc1, acc5 = accuracy(logits, target, topk=(1, 5))
            top1 += acc1
            top5 += acc5
            n += images.size(0)
            pbar.update(1)
        # end for

    top1 = (top1 / n)
    top5 = (top5 / n)

    return top1, top5


def run_classification_imageneta(model, classifier, dataloader, args):
    autocast = get_autocast(args.precision)
    input_dtype = get_input_dtype(args.precision)

    with torch.no_grad():
        top1, top5, n = 0., 0., 0.

        pbar = tqdm(total=len(dataloader), desc='run classification')
        for i, batch in enumerate(dataloader):
            images = batch['image']
            # raise RuntimeError( batch.keys() )
            target = batch['class_label_imagenet_a']
            patch_ids = batch['patch']
            images = images.to(device=args.device, dtype=input_dtype)
            target = target.to(device=args.device, dtype=input_dtype)
            patch_ids = patch_ids.to(device=args.device, dtype=input_dtype)
            # target = target.to(args.device)
            with autocast():
                # predict
                image_features = model.encode_image(image=images, patch=patch_ids)
                # output = model(batch)
                # image_features = output['image_features'] if isinstance(output, dict) else output[0]
                # raise RuntimeError( image_features.shape, classifier.shape )
                logits = 100. * image_features @ classifier  # shape = [B, class_num]
                # raise RuntimeError( logits.shape )

            # measure accuracy
            acc1, acc5 = accuracy(logits, target, topk=(1, 5))
            top1 += acc1
            top5 += acc5
            n += images.size(0)
            pbar.update(1)
        # end for

    top1 = (top1 / n)
    top5 = (top5 / n)

    # raise RuntimeError(top1, top5)
    return top1, top5


def run_classification_imageneta_nopatch(model, classifier, dataloader, args):
    autocast = get_autocast(args.precision)
    input_dtype = get_input_dtype(args.precision)

    with torch.no_grad():
        top1, top5, n = 0., 0., 0.

        pbar = tqdm(total=len(dataloader), desc='run classification')
        for i, batch in enumerate(dataloader):
            images = batch['image']
            # raise RuntimeError( batch.keys() )
            target = batch['class_label_imagenet_a']
            images = images.to(device=args.device, dtype=input_dtype)
            target = target.to(device=args.device, dtype=input_dtype)
            with autocast():
                image_features = model.encode_image(image=images)
                logits = 100. * image_features @ classifier  # shape = [B, class_num]

            # measure accuracy
            acc1, acc5 = accuracy(logits, target, topk=(1, 5))
            top1 += acc1
            top5 += acc5
            n += images.size(0)
            pbar.update(1)
        # end for

    top1 = (top1 / n)
    top5 = (top5 / n)

    return top1, top5



def run_classification(model, classifier, dataloader, args):
    autocast = get_autocast(args.precision)
    input_dtype = get_input_dtype(args.precision)

    with torch.no_grad():
        top1, top5, n = 0., 0., 0.
        acc_per_class = defaultdict(int)
        num_class_sample = defaultdict(int)

        pbar = tqdm(total=len(dataloader), desc='run classification')
        for i, batch in enumerate(dataloader):
            # images = batch['image']
            # target = batch['class_label_imagenet_a']
            images, target = batch['image'], batch['class_label_imagenet_1k']
            patch_ids = batch['patch']
            # raise RuntimeError( len(batch), images.shape, target.shape )
            # [64, 3, 224, 224], [64]
            images = images.to(device=args.device, dtype=input_dtype)
            target = target.to(device=args.device, dtype=input_dtype)
            # target = target.to(args.device)
            with autocast():
                # predict
                image_features = model.encode_image(image=images, patch=patch_ids)
                # output = model(batch)
                # image_features = output['image_features'] if isinstance(output, dict) else output[0]
                # raise RuntimeError( image_features.shape, classifier.shape )
                logits = 100. * image_features @ classifier  # shape = [B, class_num]
                # raise RuntimeError( logits.shape )

            # measure accuracy
            acc1, acc5 = accuracy(logits, target, topk=(1, 5))
            accuracy_per_class(
                logits, target, acc_per_class=acc_per_class, num_class_sample=num_class_sample,
            )
            top1 += acc1
            top5 += acc5
            n += images.size(0)
            pbar.update(1)
        # end for

    top1 = (top1 / n)
    top5 = (top5 / n)
    """
    topk_per_class = defaultdict(int)
    for key in acc_per_class:
        topk_per_class[key] = acc_per_class[key] / num_class_sample[key]
    file = json.dumps(topk_per_class, indent=1)
    with open("/mnt/share/weixionglin/tldr/code/open_clip/top1.json", 'w', newline='\n') as f:
        f.write(file)
    raise RuntimeError( topk_per_class )
    draw_hist( list(topk_per_class.values()) )
    raise RuntimeError(top1, top5)
    """
    return top1, top5


def run_classification_nopatch(model, classifier, dataloader, args):
    autocast = get_autocast(args.precision)
    input_dtype = get_input_dtype(args.precision)

    with torch.no_grad():
        top1, top5, n = 0., 0., 0.
        acc_per_class = defaultdict(int)
        num_class_sample = defaultdict(int)

        pbar = tqdm(total=len(dataloader), desc='run classification')
        for i, batch in enumerate(dataloader):
            images, target = batch['image'], batch['class_label_imagenet_1k']
            images = images.to(device=args.device, dtype=input_dtype)
            target = target.to(device=args.device, dtype=input_dtype)
            with autocast():
                image_features = model.encode_image(image=images)
                logits = 100. * image_features @ classifier  # shape = [B, class_num]

            # measure accuracy
            acc1, acc5 = accuracy(logits, target, topk=(1, 5))
            accuracy_per_class(
                logits, target, acc_per_class=acc_per_class, num_class_sample=num_class_sample,
            )
            top1 += acc1
            top5 += acc5
            n += images.size(0)
            pbar.update(1)
        # end for

    top1 = (top1 / n)
    top5 = (top5 / n)
    return top1, top5



def zero_shot_classification(classification_dataname, model, data, epoch, args, tokenizer=None):
    logging.info('zero_shot_classification')

    logging.info(f'>>> {classification_dataname} <<<')
    if tokenizer is None:
        tokenizer = get_tokenizer(args.model)

    logging.info('Building zero-shot classifier')
    autocast = get_autocast(args.precision)

    logging.info('Using classifier')
    results = {}

    if 'imagenet-r' in data:
        with autocast():
            classifier = build_zero_shot_classifier(
                model,
                tokenizer=tokenizer,
                classnames=IMAGENET_R_CLASSNAMES,
                templates=OPENAI_IMAGENET_TEMPLATES,
                num_classes_per_batch=10,
                device=args.device,
                use_tqdm=True,
            )

        # raise RuntimeError( data['imagenet-r'] )
        top1, top5 = run_classification_imagenetr(model, classifier, data['imagenet-r'].dataloader, args)
        results['imagenet-r/top1'] = top1
        results['imagenet-r/top5'] = top5
    # end if


    if 'imagenet-r-nopatch' in data:
        with autocast():
            classifier = build_zero_shot_classifier(
                model,
                tokenizer=tokenizer,
                classnames=IMAGENET_R_CLASSNAMES,
                templates=OPENAI_IMAGENET_TEMPLATES,
                num_classes_per_batch=10,
                device=args.device,
                use_tqdm=True,
            )

        top1, top5 = run_classification_imagenetr_nopatch(model, classifier, data['imagenet-r-nopatch'].dataloader, args)
        results['imagenet-r-nopatch/top1'] = top1
        results['imagenet-r-nopatch/top5'] = top5
    # end if


    if 'imagenet-a' in data:
        with autocast():
            classifier = build_zero_shot_classifier(
                model,
                tokenizer=tokenizer,
                classnames=IMAGENET_A_CLASSNAMES,
                templates=OPENAI_IMAGENET_TEMPLATES,
                num_classes_per_batch=10,
                device=args.device,
                use_tqdm=True,
            )
        top1, top5 = run_classification_imageneta(model, classifier, data['imagenet-a'].dataloader, args)
        results['imagenet-a/top1'] = top1
        results['imagenet-a/top5'] = top5
    # end if


    if 'imagenet-a-nopatch' in data:
        with autocast():
            classifier = build_zero_shot_classifier(
                model,
                tokenizer=tokenizer,
                classnames=IMAGENET_A_CLASSNAMES,
                templates=OPENAI_IMAGENET_TEMPLATES,
                num_classes_per_batch=10,
                device=args.device,
                use_tqdm=True,
            )
        top1, top5 = run_classification_imageneta_nopatch(model, classifier, data['imagenet-a-nopatch'].dataloader, args)
        results['imagenet-a-nopatch/top1'] = top1
        results['imagenet-a-nopatch/top5'] = top5
    # end if


    if 'imagenet-1k' in data:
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
        top1, top5 = run_classification(model, classifier, data['imagenet-1k'].dataloader, args)
        results['imagenet-1k/top1'] = top1
        results['imagenet-1k/top5'] = top5
    # end if


    if 'imagenet-1k-nopatch' in data:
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
        top1, top5 = run_classification_nopatch(model, classifier, data['imagenet-1k-nopatch'].dataloader, args)
        results['imagenet-1k-nopatch/top1'] = top1
        results['imagenet-1k-nopatch/top5'] = top5
    # end if


    if 'imagenet-val' in data:
        top1, top5 = run_classification(model, classifier, data['imagenet-val'].dataloader, args)
        results['imagenet-zeroshot-val-top1'] = top1
        results['imagenet-zeroshot-val-top5'] = top5

    if 'imagenet-v2' in data:
        top1, top5 = run_classification(model, classifier, data['imagenet-v2'].dataloader, args)
        results['imagenetv2-zeroshot-val-top1'] = top1
        results['imagenetv2-zeroshot-val-top5'] = top5

    logging.info(f'>>> Finished {classification_dataname} <<<')

    return results
