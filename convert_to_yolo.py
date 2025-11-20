#!/usr/bin/env python3
"""
convert_to_yolo.py

Convertit des annotations Pascal VOC (XML), COCO (JSON) ou TXT (xmin ymin xmax ymax)
vers le format YOLO: <class_id> <x_center> <y_center> <width> <height> (valeurs normalisées).

Usage (PowerShell):
    python .\convert_to_yolo.py --annotations "Moroccan-Vehicle-Registration-Plates/dataset/annotations" --images "Moroccan-Vehicle-Registration-Plates/dataset/images" --classes "Moroccan-Vehicle-Registration-Plates/obj.names" --out yolo_labels

Le script détecte automatiquement les fichiers XML, JSON (COCO) et TXT.
Si vous avez déjà des fichiers YOLO (valeurs normalisées), ils seront copiés vers le dossier de sortie.
"""

import os
import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import glob
import shutil
from typing import List, Tuple

try:
    from PIL import Image
except Exception:
    Image = None


def read_classes(path: str) -> List[str]:
    if not path:
        return []
    with open(path, 'r', encoding='utf-8') as f:
        return [l.strip() for l in f.readlines() if l.strip()]


def to_yolo_norm(xmin: float, ymin: float, xmax: float, ymax: float, w: int, h: int) -> Tuple[float, float, float, float]:
    x_c = (xmin + xmax) / 2.0
    y_c = (ymin + ymax) / 2.0
    bw = xmax - xmin
    bh = ymax - ymin
    return x_c / w, y_c / h, bw / w, bh / h


def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)


def get_image_size(image_path: str) -> Tuple[int, int]:
    if Image:
        with Image.open(image_path) as im:
            return im.width, im.height
    else:
        # fallback: try to use OpenCV if environment has it (not imported to keep deps light)
        try:
            import cv2
            img = cv2.imread(image_path)
            if img is None:
                raise RuntimeError('cannot read image')
            h, w = img.shape[:2]
            return w, h
        except Exception:
            raise RuntimeError(f"Cannot determine image size for {image_path}. Install pillow or opencv-python.")


def xml_to_yolo(xml_path: str, classes: List[str], images_dir: str, out_dir: str):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find('size')
    if size is not None:
        w = int(size.find('width').text)
        h = int(size.find('height').text)
    else:
        # try to find the image to get size
        filename = root.find('filename').text if root.find('filename') is not None else None
        if not filename:
            raise RuntimeError(f"No size or filename in XML: {xml_path}")
        w, h = get_image_size(os.path.join(images_dir, filename))

    base = Path(xml_path).stem
    out_file = os.path.join(out_dir, base + '.txt')
    lines = []
    for obj in root.findall('object'):
        name = obj.find('name').text
        class_id = 0
        if classes and name in classes:
            class_id = classes.index(name)
        elif classes:
            # unknown class name: add warning and skip
            print(f"Warning: class '{name}' not found in classes file; using 0")
            class_id = 0

        bnd = obj.find('bndbox')
        xmin = float(bnd.find('xmin').text)
        ymin = float(bnd.find('ymin').text)
        xmax = float(bnd.find('xmax').text)
        ymax = float(bnd.find('ymax').text)
        x, y, bw, bh = to_yolo_norm(xmin, ymin, xmax, ymax, w, h)
        lines.append(f"{class_id} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}")

    if lines:
        with open(out_file, 'w', encoding='utf-8') as fo:
            fo.write('\n'.join(lines) + '\n')


def coco_to_yolo(json_path: str, classes: List[str], images_dir: str, out_dir: str):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    images = {img['id']: img for img in data.get('images', [])}
    categories = {cat['id']: cat['name'] for cat in data.get('categories', [])}

    grouped = {}
    for ann in data.get('annotations', []):
        img_id = ann['image_id']
        grouped.setdefault(img_id, []).append(ann)

    for img_id, anns in grouped.items():
        img = images.get(img_id)
        if img is None:
            continue
        filename = img['file_name']
        w = img.get('width') or get_image_size(os.path.join(images_dir, filename))[0]
        h = img.get('height') or get_image_size(os.path.join(images_dir, filename))[1]
        out_file = os.path.join(out_dir, Path(filename).stem + '.txt')
        lines = []
        for ann in anns:
            cat_name = categories.get(ann['category_id'], str(ann['category_id']))
            if classes and cat_name in classes:
                class_id = classes.index(cat_name)
            elif classes:
                print(f"Warning: COCO category '{cat_name}' not in classes file; using 0")
                class_id = 0
            else:
                class_id = ann.get('category_id', 0)

            # COCO bbox is [x,y,width,height] in pixels
            x, y, bw, bh = ann['bbox']
            x_c = (x + bw / 2.0) / w
            y_c = (y + bh / 2.0) / h
            bw_n = bw / w
            bh_n = bh / h
            lines.append(f"{class_id} {x_c:.6f} {y_c:.6f} {bw_n:.6f} {bh_n:.6f}")

        if lines:
            with open(out_file, 'w', encoding='utf-8') as fo:
                fo.write('\n'.join(lines) + '\n')


def txt_to_yolo(txt_path: str, images_dir: str, out_dir: str):
    # Try to detect format of the TXT and convert if needed.
    base = Path(txt_path).stem
    out_file = os.path.join(out_dir, base + '.txt')
    with open(txt_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]
    if not lines:
        return

    # Heuristic: if second number <= 1.0 -> likely already YOLO normalized
    first_vals = lines[0].split()
    vals = []
    for v in first_vals:
        try:
            vals.append(float(v))
        except:
            pass

    # If already YOLO (5 values, values in (0,1)) -> copy
    if len(vals) >= 5 and all(0.0 <= x <= 1.0 for x in vals[1:5]):
        shutil.copy(txt_path, out_file)
        return

    # If line has 4 numbers -> assume xmin ymin xmax ymax in pixels
    out_lines = []
    image_path_candidates = []
    # try to find matching image file
    for ext in ('.jpg', '.jpeg', '.png', '.bmp'):
        p = os.path.join(images_dir, base + ext)
        if os.path.exists(p):
            image_path_candidates.append(p)
    image_path = image_path_candidates[0] if image_path_candidates else None
    if image_path is None:
        # try to find any image starting with base
        glob_matches = glob.glob(os.path.join(images_dir, base + '.*'))
        image_path = glob_matches[0] if glob_matches else None

    if image_path is None:
        print(f"Warning: cannot find image for {base}, required to convert pixel bboxes. Skipping.")
        return

    w, h = get_image_size(image_path)
    for line in lines:
        parts = line.split()
        nums = []
        for p in parts:
            try:
                nums.append(float(p))
            except:
                pass
        if len(nums) == 4:
            xmin, ymin, xmax, ymax = nums
            x, y, bw, bh = to_yolo_norm(xmin, ymin, xmax, ymax, w, h)
            class_id = 0
            out_lines.append(f"{class_id} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}")
        elif len(nums) == 5:
            # maybe class_id xmin ymin xmax ymax -> convert
            class_id = int(nums[0])
            xmin, ymin, xmax, ymax = nums[1:5]
            x, y, bw, bh = to_yolo_norm(xmin, ymin, xmax, ymax, w, h)
            out_lines.append(f"{class_id} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}")
        else:
            print(f"Unrecognized TXT line in {txt_path}: {line}")

    if out_lines:
        with open(out_file, 'w', encoding='utf-8') as fo:
            fo.write('\n'.join(out_lines) + '\n')


def main(args):
    annotations = args.annotations
    images_dir = args.images
    classes_file = args.classes
    out_dir = args.out
    ensure_dir(out_dir)
    classes = read_classes(classes_file) if classes_file else []

    # If annotations is a single file and is json -> COCO
    if os.path.isfile(annotations) and annotations.lower().endswith('.json'):
        coco_to_yolo(annotations, classes, images_dir, out_dir)
        print('COCO -> YOLO conversion finished.')
        return

    # Otherwise treat annotations as a folder
    for entry in sorted(os.listdir(annotations)):
        path = os.path.join(annotations, entry)
        if os.path.isdir(path):
            continue
        lower = entry.lower()
        try:
            if lower.endswith('.xml'):
                xml_to_yolo(path, classes, images_dir, out_dir)
            elif lower.endswith('.json'):
                coco_to_yolo(path, classes, images_dir, out_dir)
            elif lower.endswith('.txt'):
                txt_to_yolo(path, images_dir, out_dir)
            else:
                # ignore other types
                continue
        except Exception as e:
            print(f"Error processing {path}: {e}")

    print('Conversion finished. Labels written to:', out_dir)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Convert annotations to YOLO txt format.')
    p.add_argument('--annotations', required=True, help='Path to annotations folder or COCO json file')
    p.add_argument('--images', required=True, help='Path to images folder (used to get sizes)')
    p.add_argument('--classes', required=False, default=None, help='Optional path to classes file (one class per line)')
    p.add_argument('--out', required=False, default='yolo_labels', help='Output folder for YOLO txt files')
    args = p.parse_args()
    main(args)
