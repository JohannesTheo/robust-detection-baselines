import argparse
from pathlib import Path
import zipfile
import json


def merge_parts(part_list):

    merged_annotations = {}
    for part in part_list:
        with open(part, 'r') as f:
            anns = json.load(f)

        if len(merged_annotations.keys()) == 0:
            merged_annotations = anns
        else:
            assert merged_annotations['info'] == anns['info'], f"Different 'info' in part {part}"
            assert merged_annotations['categories'] == anns['categories'], f"Different 'categories' in part {part}"
            merged_annotations['licenses'].extend(anns['licenses'])
            merged_annotations['images'].extend(anns['images'])
            merged_annotations['annotations'].extend(anns['annotations'])

    return merged_annotations


def describe(annotation_dict):

        cats_in_anns = set([a['category_id'] for a in annotation_dict['annotations']])
        img_with_anns= set([a['image_id'] for a in annotation_dict['annotations']])
        crowds = len([a for a in annotation_dict['annotations'] if a['iscrowd']])
        print(
            f"Categories: {len(cats_in_anns)}/{len(annotation_dict['categories'])}, "
            f"Images (with anns): {len(annotation_dict['images'])} ({len(img_with_anns)}), "
            f"Annotations: {len(annotation_dict['annotations'])}, "
            f"Crowds {crowds}"
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Extract and merge sama-coco", add_help=True)
    parser.add_argument('--dir', type=str, required=True, help="directory of zip files")
    args = parser.parse_args()

    SAMA_COCO_DIR = Path(args.dir).expanduser().resolve()
    val_zip = SAMA_COCO_DIR / "sama-coco-val.zip"
    train_zip = SAMA_COCO_DIR / "sama-coco-train.zip"

    assert val_zip.exists() and val_zip.is_file(), f"Can't find sama-coco-val.zip in {SAMA_COCO_DIR}"
    assert train_zip.exists() and train_zip.is_file(), f"Can't find sama-coco-train.zip in {SAMA_COCO_DIR}"

    tmp_dir = SAMA_COCO_DIR / 'tmp'
    print(f"Create: {tmp_dir}")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    tmp_root = tmp_dir.resolve()
    for f in [val_zip, train_zip]:
        print(f"Extract: {f}")
        with zipfile.ZipFile(f, 'r') as zip_ref:
            for member in zip_ref.infolist():
                target = (tmp_root / member.filename).resolve()
                if tmp_root not in target.parents and target != tmp_root:
                    raise ValueError(f"Unsafe path in zip archive '{f}': {member.filename}")
            zip_ref.extractall(tmp_dir)

    val_parts = []
    train_parts = []
    for f in tmp_dir.iterdir():
        if f.is_file() and f.suffix == ".json":
            if 'val' in f.name:
                val_parts.append(f)
            elif 'train' in f.name:
                train_parts.append(f)

    assert len(val_parts) == 5, f"Expected 5 json files for val but found: {len(val_parts)}"
    assert len(train_parts) == 119, f"Expected 119 json files for train but found: {len(train_parts)}"

    print("Merge: val")
    merged_val = merge_parts(val_parts)
    describe(merged_val)
    print("Merge: train")
    merged_train = merge_parts(train_parts)
    describe(merged_train)

    assert len(merged_val['annotations']) + len(merged_train['annotations']) == 1115464, "Sama-COCO should have 1115464 annotations in total, something is wrong."

    annotation_dir = SAMA_COCO_DIR / "annotations"
    annotation_dir.mkdir(parents=True, exist_ok=True)

    for out_name, annotations in [("instances_val2017.json", merged_val),
                                  ("instances_train2017.json", merged_train)]:

        out_file = annotation_dir / out_name
        print(f"Save: {out_file}")
        with open(out_file, 'w') as f:
            json.dump(annotations, f)

    print(f"Remove: {tmp_dir}")
    for f in tmp_dir.iterdir():
        f.unlink()
    tmp_dir.rmdir()

    print("Please manually download or link the image folders train2017 and val2017")
