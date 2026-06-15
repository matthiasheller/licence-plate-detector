"""Run inference with trained PicoDet on val images and display results."""
import json
import math
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import lightly_train
from PIL import Image

CHECKPOINT = Path("license_plate_detector/training_output/exported_models/exported_best.pt")
VAL_JSON   = Path("license_plate_detector/real_dataset/val.json")
IMAGES_DIR = Path("license_plate_detector/real_dataset/images_local")
CONF_THRESH = 0.1
N_IMAGES    = 9

if __name__ == "__main__":
    print("Loading model...")
    model = lightly_train.load_model(str(CHECKPOINT), device="cuda")

    val = json.loads(VAL_JSON.read_text())
    image_files = [im["file_name"] for im in val["images"][:N_IMAGES]]

    cols = 3
    rows = math.ceil(N_IMAGES / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4))
    axes = [ax for row in axes for ax in row]

    for ax, fname in zip(axes, image_files):
        img_path = IMAGES_DIR / fname
        img = Image.open(img_path).convert("RGB")  # drop alpha channel if present
        pred = model.predict(img, threshold=CONF_THRESH)

        ax.imshow(img)
        boxes  = pred["bboxes"].tolist()
        scores = pred["scores"].tolist()
        for (x1, y1, x2, y2), score in zip(boxes, scores):
            w, h = x2 - x1, y2 - y1
            rect = patches.Rectangle((x1, y1), w, h, linewidth=2,
                                      edgecolor="lime", facecolor="none")
            ax.add_patch(rect)
            ax.text(x1, y1 - 4, f"{score:.2f}", color="lime", fontsize=8,
                    bbox=dict(facecolor="black", alpha=0.5, pad=1, edgecolor="none"))
        ax.set_title(fname, fontsize=8)
        ax.axis("off")

    for ax in axes[N_IMAGES:]:
        ax.axis("off")

    plt.suptitle("PicoDet-S (COCO pretrained) — licence plate detections", fontsize=12)
    plt.tight_layout()
    out = Path("license_plate_detector/inference_results.png")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    print(f"Saved to {out}")
    plt.show()
