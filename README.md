# Licence Plate Detector — LightlyStudio + LightlyTrain

End-to-end licence plate detection pipeline: data curation in LightlyStudio v1.0.0, training with LightlyTrain (PicoDet-S), and model evaluation with per-sample TP/FP/FN metrics.

## Overview

This repository walks through building a licence plate detector from scratch using the [Car Plate Detection](https://www.kaggle.com/datasets/andrewmvd/car-plate-detection) dataset from Kaggle. You will convert Pascal VOC annotations to COCO format, train a PicoDet-S model pretrained on COCO, and evaluate predictions inside LightlyStudio v1.0.0 — a just-released version with model evaluation as its flagship feature. The key differentiator from other tutorials: embedding-based data curation happens *before* labeling, and the full evaluation loop (confusion matrix, per-sample error sorting, live inference operator) runs entirely inside the GUI without writing extra scripts.

## Demo

![Licence plate detection results](inference_results.png)

*PicoDet-S (COCO pretrained) — 61.4% mAP@50 on 433-image dataset, trained in 8.5 minutes on an RTX 5070 Ti Laptop*

## Full Pipeline

```
┌─────────────────┐     ┌──────────────────────────┐     ┌─────────────────────────┐
│  Kaggle Dataset │────▶│   LightlyStudio v1.0.0   │────▶│   LightlyTrain          │
│  433 PNG images │     │   Curate + Label          │     │   PicoDet-S (COCO)      │
│  Pascal VOC XML │     │   Embedding-based curation│     │   165 steps, 8.5 min    │
└─────────────────┘     └──────────────────────────┘     └────────────┬────────────┘
                                                                       │
                         ┌─────────────────────────┐                  │
                         │   LightlyStudio v1.0.0   │◀─────────────────┘
                         │   Evaluation             │     ┌─────────────────────────┐
                         │   Sort by FP/FN          │◀────│   Inference             │
                         │   Confusion matrix        │     │   918 predictions       │
                         │   Inference operator      │     │   threshold=0.1         │
                         └─────────────────────────┘     └─────────────────────────┘
```

## Dataset

**[Car Plate Detection](https://www.kaggle.com/datasets/andrewmvd/car-plate-detection)** by andrewmvd on Kaggle.

- 433 PNG images with 471 bounding box annotations
- Pascal VOC XML format, class name: `licence` (British spelling)
- Conversion to COCO JSON is handled by `prepare_train_val.py` (~20 lines using `xml.etree.ElementTree`)

```bash
kaggle datasets download -d andrewmvd/car-plate-detection -p data/ --unzip
```

### Scaling Up

Once your baseline is working, consider larger datasets:

| Dataset | Size | Notes |
|---------|------|-------|
| [UFPR-ALPR](https://web.inf.ufpr.br/vri/databases/ufpr-alpr/) | 4,500 frames | Requires registration |
| [GLPD](https://arxiv.org/abs/2405.10949) | 5M+ images, 74 countries | mAP@50=94.85% with YOLOv5m |

## Results

| Model | Pretrained | Steps | Time | mAP@50 | mAP@50-95 | GPU Mem |
|-------|-----------|-------|------|--------|-----------|--------|
| PicoDet-S | COCO | 165 | 8.5 min | **61.4%** | **24.4%** | 4.4 GB |
| PicoDet-S | scratch | 165 | 8.9 min | 1.9% | 0.46% | 3.8 GB |

Training ran on an RTX 5070 Ti Laptop (12 GB VRAM). The pretrained backbone makes an enormous difference on a 433-image dataset — 61.4% vs. 1.9% mAP@50 with identical hyperparameters.

## Requirements

- Python 3.9+
- `lightly-studio>=1.0.0`
- `lightly-train`
- `torch`
- `torchvision`
- `opencv-python`
- `matplotlib`
- `pycocotools`
- `kaggle`

Install everything at once:

```bash
pip install -r requirements.txt
```

## Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/matthiasheller/licence-plate-detector.git
   cd licence-plate-detector
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the notebook** (recommended — walks through every step interactively)
   ```bash
   jupyter notebook 01_intro.ipynb
   ```

   Or use the standalone scripts:

4. **Download the dataset**
   ```bash
   kaggle datasets download -d andrewmvd/car-plate-detection -p data/ --unzip
   ```

5. **Convert annotations and split into train/val**
   ```bash
   python prepare_train_val.py
   ```
   Converts Pascal VOC XML to COCO JSON and creates an 80/20 train/val split.

6. **Train the model**
   ```bash
   python train_license_plate.py
   ```
   Trains PicoDet-S (COCO pretrained) for 165 steps with `batch_size=32`. Expect ~8.5 minutes on a modern GPU.

7. **Launch the evaluation GUI**
   ```bash
   python start_license_plate_eval.py
   ```
   Opens LightlyStudio v1.0.0 with ground-truth and predictions loaded. Sort by FP or FN to find failure cases immediately.

## Repository Structure

```
licence-plate-detector/
├── 01_intro.ipynb                  # Step-by-step notebook walkthrough of the full pipeline
├── train_license_plate.py          # LightlyTrain training script (PicoDet-S, COCO format)
├── start_license_plate_eval.py     # Launch LightlyStudio v1.0.0 evaluation GUI
├── prepare_train_val.py            # XML -> COCO JSON conversion + train/val split
├── run_inference.py                # Run trained model over images, write predictions.json
├── requirements.txt                # Python dependencies
└── inference_results.png           # Example inference output
```

## Model Evaluation (LightlyStudio v1.0.0)

LightlyStudio v1.0.0 ships model evaluation as its flagship feature. After running `start_license_plate_eval.py`, the GUI loads both the ground-truth annotation source and the model predictions side by side. Every image receives per-sample TP, FP, and FN counts — so you can sort the entire dataset by prediction error in one click and jump straight to the images where the model fails.

Practical debugging workflow:

- **Sort by FP** to find images where the model predicts plates that do not exist (shadows, bumpers, text on signs).
- **Sort by FN** to find images where real plates were missed (motion blur, extreme angles, occlusion).
- Use the **confusion matrix** to understand class-level error distribution (only one class here, but the structure scales to multi-class ALPR).
- Register the **inference operator** to run the trained model live on any image subset inside the GUI — no separate inference script needed.

In this demo: 433 samples evaluated, 471 ground-truth boxes, 918 predictions at `threshold=0.1`.

```python
from lightly_studio.evaluation.image_dataset_evaluate import ObjectDetectionEvaluationConfig

result = dataset.evaluate().object_detection(
    name="licence-plate-eval",
    gt_annotation_source="ground_truth",
    pred_annotation_source="predictions",
    config=ObjectDetectionEvaluationConfig(iou_threshold=0.5, classwise=True),
)
# result.sample_count=433, result.gt_annotation_count=471, result.pred_annotation_count=918
```

## Extending to Full ALPR

This repository covers detection only — bounding boxes around licence plates. **Part 2** will add OCR to read the plate characters, completing a full Automatic Licence Plate Recognition (ALPR) pipeline. Stay tuned.

## License

MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgements

- Dataset: [Car Plate Detection](https://www.kaggle.com/datasets/andrewmvd/car-plate-detection) by andrewmvd on Kaggle, released under CC BY-SA 4.0.
- GLPD benchmark: [arXiv 2405.10949](https://arxiv.org/abs/2405.10949).
- Training powered by [LightlyTrain](https://github.com/lightly-ai/lightly-train) and [LightlyStudio](https://www.lightly.ai).
