import json, random
from pathlib import Path

random.seed(42)
data_dir = Path("license_plate_detector/real_dataset")
coco = json.loads((data_dir / "instances.json").read_text())

images = coco["images"][:]
random.shuffle(images)
split = int(len(images) * 0.8)
train_ids = {im["id"] for im in images[:split]}
val_ids   = {im["id"] for im in images[split:]}

def filter_coco(coco, keep_ids):
    imgs = [im for im in coco["images"] if im["id"] in keep_ids]
    anns = [a  for a  in coco["annotations"] if a["image_id"] in keep_ids]
    return {**coco, "images": imgs, "annotations": anns}

train_coco = filter_coco(coco, train_ids)
val_coco   = filter_coco(coco, val_ids)

(data_dir / "train.json").write_text(json.dumps(train_coco))
(data_dir / "val.json").write_text(json.dumps(val_coco))

print(f"Train: {len(train_coco['images'])} images, {len(train_coco['annotations'])} annotations")
print(f"Val:   {len(val_coco['images'])} images, {len(val_coco['annotations'])} annotations")
