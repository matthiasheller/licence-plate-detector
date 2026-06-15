"""
LightlyStudio v1.0.0 model evaluation demo.

Steps:
  1. Run PicoDet inference on all 433 images -> save COCO predictions JSON
  2. Load ground truth + predictions into LightlyStudio with separate annotation sources
  3. Run object detection evaluation (TP/FP/FN per sample)
  4. Register the inference operator for live re-prediction in the GUI
  5. Start the GUI

Usage:
    python start_license_plate_eval.py
"""
from __future__ import annotations

import json
from pathlib import Path

import lightly_studio as ls
from lightly_studio import db_manager
from lightly_studio.evaluation.image_dataset_evaluate import ObjectDetectionEvaluationConfig
from lightly_studio.examples.coco_plugins_demo.lightly_train_inference_operator import (
    LightlyTrainObjectDetectionInferenceOperator,
)
from lightly_studio.plugins.operator_registry import operator_registry

DATA_DIR   = Path("license_plate_detector/real_dataset")
IMAGES_DIR = DATA_DIR / "images_local"
GT_JSON    = DATA_DIR / "instances.json"
PRED_JSON  = DATA_DIR / "predictions_coco.json"
CHECKPOINT = Path("license_plate_detector/training_output/exported_models/exported_best.pt")


# ---------------------------------------------------------------------------
# Step 1: run inference on all images and save COCO predictions JSON
# ---------------------------------------------------------------------------

def generate_predictions(
    images_dir: Path,
    gt_json: Path,
    out_path: Path,
    threshold: float = 0.1,
) -> None:
    import lightly_train
    from PIL import Image

    print(f"Loading model from {CHECKPOINT} ...")
    model = lightly_train.load_model(str(CHECKPOINT), device="cuda")

    coco_gt = json.loads(gt_json.read_text())
    fname_to_id = {im["file_name"]: im["id"] for im in coco_gt["images"]}

    results = []
    ann_id = 1
    for fname, img_id in fname_to_id.items():
        img_path = images_dir / fname
        img = Image.open(img_path).convert("RGB")
        pred = model.predict(img, threshold=threshold)
        boxes  = pred["bboxes"].tolist()
        scores = pred["scores"].tolist()
        for (x1, y1, x2, y2), score in zip(boxes, scores):
            results.append({
                "id":          ann_id,
                "image_id":    img_id,
                "category_id": 1,
                "bbox":        [x1, y1, x2 - x1, y2 - y1],
                "score":       round(score, 4),
                "area":        (x2 - x1) * (y2 - y1),
                "iscrowd":     0,
            })
            ann_id += 1

    pred_coco = {
        "images":      coco_gt["images"],
        "categories":  coco_gt["categories"],
        "annotations": results,
    }
    out_path.write_text(json.dumps(pred_coco, indent=2))
    n_det = len(results)
    n_img = len(fname_to_id)
    print(f"Saved {n_det} predictions across {n_img} images -> {out_path}")


# ---------------------------------------------------------------------------
# Inference operator with checkpoint pre-configured
# ---------------------------------------------------------------------------

class LicensePlateInferenceOperator(LightlyTrainObjectDetectionInferenceOperator):
    name: str = "Licence plate detector (PicoDet-S COCO)"
    description: str = "Runs PicoDet inference and adds licence plate predictions as annotations."

    @property
    def parameters(self):
        params = super().parameters
        for p in params:
            if p.name == "model_name":
                p.default = str(CHECKPOINT.resolve())
            if p.name == "score_threshold":
                p.default = 0.1
        return params


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # 1. Generate predictions if not cached
    if not PRED_JSON.exists():
        generate_predictions(IMAGES_DIR, GT_JSON, PRED_JSON)
    else:
        n = len(json.loads(PRED_JSON.read_text())["annotations"])
        print(f"Using cached predictions ({n} detections) -> {PRED_JSON}")

    # 2. Connect to a fresh database
    db_path = str(DATA_DIR / "lightly_studio_eval.db")
    print("\nConnecting to database...")
    db_manager.connect(db_file=db_path, cleanup_existing=True)

    # 3. Load images (no annotations yet)
    print("Loading images...")
    dataset = ls.ImageDataset.create()
    dataset.add_images_from_path(path=str(IMAGES_DIR))
    print(f"Loaded {sum(1 for _ in dataset)} images")

    # 4. Load ground truth as annotation source "ground_truth"
    print("Loading ground truth annotations...")
    dataset.add_annotations_from_coco(
        annotations_json=str(GT_JSON),
        images_root=str(IMAGES_DIR),
        annotation_source="ground_truth",
    )

    # 5. Load predictions as annotation source "predictions"
    print("Loading model predictions...")
    dataset.add_annotations_from_coco(
        annotations_json=str(PRED_JSON),
        images_root=str(IMAGES_DIR),
        annotation_source="predictions",
    )

    # 6. Run evaluation — computes TP/FP/FN per sample
    print("Running object detection evaluation...", flush=True)
    try:
        result = dataset.evaluate().object_detection(
            name="picodet-licence-plate",
            gt_annotation_source="ground_truth",
            pred_annotation_source="predictions",
            config=ObjectDetectionEvaluationConfig(iou_threshold=0.5, classwise=True),
        )
        print(f"Evaluation complete: {result.sample_count} samples, "
              f"{result.gt_annotation_count} GT boxes, {result.pred_annotation_count} predictions",
              flush=True)
    except Exception as e:
        print(f"Evaluation error: {type(e).__name__}: {e}", flush=True)

    # 7. Register inference operator
    print("Registering inference operator...")
    operator_registry.register(operator=LicensePlateInferenceOperator())

    # 8. Start GUI
    print("\nStarting LightlyStudio v1.0.0 ...")
    print("Tip: use the Evaluation panel to sort images by TP/FP/FN and find failure cases.\n")
    ls.start_gui()
