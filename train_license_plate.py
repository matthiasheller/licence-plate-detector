"""Train LT-DETR on the Car Plate Detection dataset for 15 epochs."""
import math
import os
from pathlib import Path

import lightly_train

DATA_DIR = Path("license_plate_detector/real_dataset")
OUT_DIR  = Path("license_plate_detector/training_output")

BATCH_SIZE      = 32
TRAIN_IMAGES    = 346
EPOCHS          = 15
STEPS_PER_EPOCH = math.ceil(TRAIN_IMAGES / BATCH_SIZE)  # 11
TOTAL_STEPS     = EPOCHS * STEPS_PER_EPOCH               # 165

if __name__ == "__main__":
    # Clean stale mmap files only in the main process, not in spawned workers
    os.environ["LIGHTLY_TRAIN_CACHE_DIR"] = str(Path.home() / ".cache" / "lightly-train")
    _data_cache = Path.home() / ".cache" / "lightly-train" / "data"
    _data_cache.mkdir(parents=True, exist_ok=True)
    for f in _data_cache.glob("*.mmap"):
        try:
            f.unlink()
        except OSError:
            pass

    print(f"LT-DETR training — {EPOCHS} epochs × {STEPS_PER_EPOCH} steps = {TOTAL_STEPS} total steps")
    print(f"Dataset : {DATA_DIR}")
    print(f"Output  : {OUT_DIR}")
    print()

    lightly_train.train_object_detection(
        out=str(OUT_DIR),
        data={
            "format": "coco",
            "train": {
                "annotations": str((DATA_DIR / "train.json").resolve()),
                "images":      str((DATA_DIR / "images_local").resolve()),
            },
            "val": {
                "annotations": str((DATA_DIR / "val.json").resolve()),
                "images":      str((DATA_DIR / "images_local").resolve()),
            },
        },
        model="picodet-s-coco",
        steps=TOTAL_STEPS,
        batch_size=BATCH_SIZE,
        num_workers=0,       # single-process loading — avoids Windows paging file OOM
        accelerator="cuda",
        precision="bf16-mixed",
        overwrite=True,
    )

    print("\nTraining complete. Checkpoint saved to:", OUT_DIR / "checkpoints" / "last.ckpt")
