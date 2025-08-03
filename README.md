# DataJuicer


## Data Process

Process data with DataJuicer for better data efficiency.
```bash
python3 ./data_process/generate_img_path.py
```



## Train Model

Train model with processed data.

```bash
torchrun \
    --nnodes=8 --nproc_per_node=1 \
    --node_rank=$RANK \
    --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
    src/training/main.py \
    --save-frequency 1 \
    --report-to "tensorboard" \
    --train-data /train/data/path.jsonl \
    --val-data /val/data/path.jsonl \
    --csv-img-key "image" \
    --csv-caption-key "caption" \
    --csv-patch-key "patch" \
    --csv-separator "," \
    --dataset-type "patch" \
    --warmup 2000 \
    --batch-size=128 \
    --lr 5e-4 \
    --epochs=50 \
    --workers=8 \
    --model Patch-ViT-B-16 \
    --seed 0 \
    --local-loss \
    --gather-with-grad \
    --logs /path/to/log/save \
    --zeroshot-frequency 1 \
    --zeroshot-retrieval-dataset '''{
        "mscoco-5k": {"data_path": "datapath/to/test_5k_mscoco_2014.jsonl", "dataset_type": "patch"},
        "flickr-1k": {"data_path": "datapath/to/flickr/validation.jsonl", "dataset_type": "patch"}}''' \
    --zeroshot-classification-dataset '''{
        "imagenet-1k": {"dataset_path": "datapath/to/val.jsonl", "dataset_type": "jsonl", "dataset_split": null},
        "imagenet-r": {"dataset_path": "datapath/to/testset.jsonl", "dataset_type": "jsonl", "dataset_split": null},
        "imagenet-a": {"dataset_path": "datapath/to/testset.jsonl", "dataset_type": "jsonl", "dataset_split": null}}''' \
    --name exp_name \
```
