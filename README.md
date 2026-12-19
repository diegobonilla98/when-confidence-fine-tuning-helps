# When Does Confidence Fine-Tuning Improve the Predictions We Actually Deliver?

[Article outline](ARTICLE.md) · [Figure](evidence/comparison.pdf) · [Evidence tables](evidence) · [Code](experiments)

This repository supports a first-person article about an idea that changed during testing. The central distinction is between scoring the original prediction, scoring the prediction selected after calibration, and measuring task performance.

## Reading the evidence

- The four tables in `evidence/early` preserve the historical CIFAR replay and the resolution and attention examples. These tables are archival. Their retired training pipelines are omitted. IM and LS used different learning rates.
- `official.csv` independently checks aggregate COCO results using faster-coco-eval. `ap.csv` includes the guard partition and separately fitted IoU variants. In `det_scores.csv`, indices 0 through 9 indicate IoUs 0.50 through 0.95. The avg target is the fraction of applicable thresholds passed. Fixed and own identify which proposals were scored. `plus` denotes direct + offset. `simple` is the two-parameter control. `controls.csv` has the additional offline baselines.
- The general and matched tables cover image and token prediction. The logistic comparison is an extra offline readout. In the interval tables, differences are reference minus candidate. Positive favors the candidate for loss and favors the reference for accuracy. Intervals condition on one fitted split.
- COCO used every retained detection in the evaluated pipeline. DETR used the highest valid foreground class per query at 640 short side capped at 960. YOLO11n used a 640 square input, one class per anchor, .001 initial threshold, .7 class-aware NMS and 100 detections maximum. `preclip.csv` tests suppression before clipping. These are split-specific results.

## Rebuilding the final experiments

No model weights or datasets are distributed. Use a fresh working copy of experiments, run scripts from that directory, and store external assets outside version control. The original host used torch 2.11.0+cu130, torchvision 0.26.0, ultralytics 8.4.164, transformers 5.17.0, scipy 1.17.1, scikit-learn 1.8.0 and faster-coco-eval 1.8.1. The scripts also use pyarrow, OpenCV, Pillow, numpy, matplotlib and pycocotools.

- Supply COCO val2017 at /mnt/hdd/coco2017 and ImageNet-1K validation parquet shards at /mnt/hdd/ImageNet1k/data. The split manifest holds image byte hashes only. The classification build recovers the 5,200 calibration examples in source order without old caches. It expects the original 14-shard layout, with calibration starting in shard 9 and evaluation in 12–13.
- Put the [DETR code](https://github.com/facebookresearch/detr/tree/29901c51d7fe8712168b8d0d64351170bc0f83e0) in ../official, [DETR-R50](https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth) at ../detr.pth and [YOLO11n](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) at yolo11n.pt.
- Obtain the [ImageNetV2 matched-frequency archive](https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz) as imv2.tar.gz. Use [GPT-2](https://huggingface.co/openai-community/gpt2) in ../gpt2 and [DistilGPT-2](https://huggingface.co/distilbert/distilgpt2) in distil, including GPT-2 tokenizer.json. Use [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/main/wikitext-2-raw-v1) validation and test parquet files as validation.parquet and ../wiki.parquet. [AG News test](https://huggingface.co/datasets/fancyzhx/ag_news/tree/main/data) goes in news.parquet.
- Run the following on a CUDA machine with room for at least 14 GB of YOLO features plus other caches. Compare outputs with the evidence directory. To redraw only the article graphic, run `python ../experiments/figure.py` from evidence.

```bash
export PYTHONPATH=../official
python extract.py
python detect.py
python score_det.py
python controls.py
python official_eval.py
python other.py
python general.py
python matched.py
python native.py
python audit.py
```

The packaged code keeps comparisons required to interpret the results. It makes no claim of clinical validation, new state of the art or universal mAP preservation.
