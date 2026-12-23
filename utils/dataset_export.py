"""
The three dataset exporters (YOLO, Pascal VOC, COCO) as plain functions: the pictures to export (`records`, from
`find_workspace_images`), the folders of labels and the classes are passed in, so the desktop window and the web server
use the very same code and nothing here reads the desktop's workspace globals. No tkinter.

`records` = [{'source': path, 'filename': name, 'base': name without extension}] of every dataset folder of the workspace.
`augment` (augmentation.Augmenter) and `preprocess` (export_preprocess.Preprocess) are optional. `rng` shuffles the
pictures before the split (pass random.Random(seed) for a repeatable split).
`skeleton` (utils/skeleton.py, the Pose task): YOLO gets kpt_shape / flip_idx in data.yml and every label line the
skeleton's points; COCO gets keypoints (read from the YOLO labels in `labels_dir`) and the category's keypoint names
and skeleton. A mirrored augmented copy swaps left and right points.
`tags` (split_tags.Tags of the workspace, optional): the pictures go to the part they are tagged with; the untagged get
a tag first (at the given shares, mixed by `rng`) and keep it, so the next export puts them in the same part. Without
`tags` the split is made from the shares alone, as before. Either way the export folder gets `jelibox_splits.json`
(which picture is in which part) for Add Workspace to read back.
"""
import copy
import json
import os
import random
import shutil
import xml.etree.ElementTree as ET

from PIL import Image

from .augment_geometry import coco_annotation, voc_xml_write, yolo_label_text
from .augmentation import write_image
from . import split_tags


def _save_manifest(target, workspace, parts):
    """jelibox_splits.json: which picture went to which part (never a reason to fail an export)."""
    try:
        split_tags.write_manifest(target, parts, workspace)
    except OSError as exc:
        print(f"[EXPORT] Could not write {split_tags.MANIFEST_NAME}: {exc}")


def find_workspace_images(datasets_root, workspace, image_exts):
    """Every picture of the workspace's dataset folders (<workspace>-1, -2 ...), folders and files sorted by name."""
    prefix = workspace + '-'
    records = []
    if not os.path.isdir(datasets_root):
        return records
    folders = sorted(folder for folder in os.listdir(datasets_root)
                     if folder.startswith(prefix) and os.path.isdir(os.path.join(datasets_root, folder)))
    for folder in folders:
        folder_path = os.path.join(datasets_root, folder)
        for filename in sorted(os.listdir(folder_path)):
            if filename.lower().endswith(image_exts):
                records.append({'source': os.path.join(folder_path, filename), 'filename': filename,
                                'base': os.path.splitext(filename)[0]})
    return records


def labels_to_voc(records, labels_dir, classes, out_dir):
    """VOC XML (Jelibox's schema) of every labelled picture, built from one task's YOLO labels into `out_dir`: what
    export_voc / export_coco read. Pictures without a label or whose size cannot be read get no XML."""
    from .annotation_io import build_voc_xml, image_size, prettify_xml, read_label
    os.makedirs(out_dir, exist_ok=True)
    for record in records:
        size = image_size(record['source'])
        if not size:
            continue
        found = read_label(labels_dir, record['filename'], list(classes), *size)
        if found is None:
            continue
        boxes, polygons = found
        with open(os.path.join(out_dir, record['base'] + '.xml'), 'w', encoding='utf-8') as f:
            f.write(prettify_xml(build_voc_xml(record['filename'], (size[1], size[0], 3), boxes, polygons)))
    return out_dir


def export_classes(records, labels_dir, workspace, classes, target, train_pct, valid_pct, progress_cb=None, csv=False,
                   preprocess=None, rng=random, tags=None):
    """Image Classification export. Folders (YOLO-cls / ImageNet): <target>/<train|valid|test>/<class>/<picture>, every
    class folder in every part. CSV: <target>/<train|valid|test>/<picture> + <target>/labels.csv (filename,class,split).
    Only pictures that have a class are exported."""
    from .annotation_io import read_class
    labelled = []
    for r in records:
        cls = read_class(labels_dir, r['filename'], list(classes))
        if cls:
            labelled.append((r, cls))
    if not labelled:
        raise ValueError(f'No picture of workspace {workspace} has a class yet')
    if tags is not None:
        parts = split_tags.partition(labelled, lambda item: item[0]['filename'], tags, train_pct, valid_pct, rng)
    else:
        rng.shuffle(labelled)
        n_train = int(round(len(labelled) * train_pct / 100.0))
        n_valid = min(int(round(len(labelled) * valid_pct / 100.0)), len(labelled) - n_train)
        parts = (labelled[:n_train], labelled[n_train:n_train + n_valid], labelled[n_train + n_valid:])
    rows, done = [], 0
    exported = {'train': [], 'valid': [], 'test': []}
    for split, items in zip(('train', 'valid', 'test'), parts):
        if not csv:
            for name in classes:
                os.makedirs(os.path.join(target, split, name), exist_ok=True)
        for record, cls in items:
            folder = os.path.join(target, split) if csv else os.path.join(target, split, cls)
            os.makedirs(folder, exist_ok=True)
            pre_img, _tf = preprocess.original(record['source']) if preprocess else (None, None)
            destination = os.path.join(folder, record['filename'])
            if pre_img is not None:
                write_image(destination, pre_img)
            else:
                shutil.copy2(record['source'], destination)
            rows.append((f"{split}/{record['filename']}", cls, split))
            exported[split].append(record['filename'])
            done += 1
            if progress_cb:
                progress_cb(done, len(labelled), f'Exporting... {done}/{len(labelled)}')
    if csv:
        import csv as csv_module
        with open(os.path.join(target, 'labels.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv_module.writer(f)
            writer.writerow(['filename', 'class', 'split'])
            writer.writerows(rows)
    _save_manifest(target, workspace, exported)
    return target


def pose_coco_annotations(labels_dir, record, image_width, image_height, classes, categories, kpts):
    """COCO annotation dicts (bbox, area, keypoints, num_keypoints) of a picture's Pose label."""
    from .annotation_io import read_label
    found = read_label(labels_dir, record['filename'], list(classes), image_width, image_height, "pose")
    annotations = []
    for box in (found or ([], []))[0]:
        x1, y1, x2, y2, cls, points = box
        points = (points + [[0, 0, 0]] * kpts)[:kpts]
        annotations.append({'category_id': categories[cls], 'bbox': [x1, y1, x2 - x1, y2 - y1],
                            'area': (x2 - x1) * (y2 - y1), 'iscrowd': 0, 'segmentation': [],
                            'keypoints': [c for p in points for c in p], 'num_keypoints': sum(1 for p in points if p[2])})
    return annotations


def read_coco_annotations(xml_path, image_width, image_height, categories):
    """Convert Jelibox VOC objects into COCO annotation dictionaries."""
    annotations = []
    if not os.path.exists(xml_path):
        return annotations

    try:
        root = ET.parse(xml_path).getroot()
    except (ET.ParseError, OSError) as exc:
        print(f"[COCO] Could not read {xml_path}: {exc}")
        return annotations

    for obj in root.findall('object'):
        name_elem = obj.find('name')
        class_name = (name_elem.text or '').strip() if name_elem is not None else ''
        if not class_name or class_name not in categories:
            continue

        polygon = obj.find('polygon')
        segmentation = []
        points = []
        if polygon is not None:
            point_elements = polygon.findall('point')
            if point_elements:
                for point in point_elements:
                    x_elem = point.find('x')
                    y_elem = point.find('y')
                    if x_elem is not None and y_elem is not None:
                        points.append((float(x_elem.text), float(y_elem.text)))
            else:
                index = 1
                while polygon.find(f'x{index}') is not None and polygon.find(f'y{index}') is not None:
                    points.append((
                        float(polygon.find(f'x{index}').text),
                        float(polygon.find(f'y{index}').text)
                    ))
                    index += 1

        if len(points) >= 3:
            points = [
                (max(0.0, min(float(image_width), x)),
                 max(0.0, min(float(image_height), y)))
                for x, y in points
            ]
            segmentation = [[coord for point in points for coord in point]]
            xmin = min(point[0] for point in points)
            ymin = min(point[1] for point in points)
            xmax = max(point[0] for point in points)
            ymax = max(point[1] for point in points)
            area = 0.5 * abs(sum(
                points[index][0] * points[(index + 1) % len(points)][1] -
                points[(index + 1) % len(points)][0] * points[index][1]
                for index in range(len(points))
            ))
        else:
            bbox = obj.find('bndbox')
            if bbox is None:
                continue
            xmin = float(bbox.findtext('xmin', '0'))
            ymin = float(bbox.findtext('ymin', '0'))
            xmax = float(bbox.findtext('xmax', '0'))
            ymax = float(bbox.findtext('ymax', '0'))
            area = max(0.0, xmax - xmin) * max(0.0, ymax - ymin)

        xmin = max(0.0, min(float(image_width), xmin))
        ymin = max(0.0, min(float(image_height), ymin))
        xmax = max(xmin, min(float(image_width), xmax))
        ymax = max(ymin, min(float(image_height), ymax))
        annotations.append({
            'category_id': categories[class_name],
            'bbox': [xmin, ymin, xmax - xmin, ymax - ymin],
            'area': area,
            'segmentation': segmentation,
            'iscrowd': 0
        })

    return annotations


def export_coco(records, voc_dir, workspace, classes, target, train_pct, valid_pct, progress_cb=None, augment=None,
                preprocess=None, rng=random, tags=None, skeleton=None, labels_dir=None):
    """Export indexed workspace images and VOC annotations as COCO JSON."""
    if not records:
        raise ValueError(f'No images found for workspace {workspace} in datasetsInput')

    total = len(records)
    processed = 0
    if tags is not None:
        train_part, valid_part, test_part = split_tags.partition(records, lambda r: r['filename'], tags, train_pct, valid_pct, rng)
        splits = {'train': train_part, 'val': valid_part, 'test': test_part}
    else:
        rng.shuffle(records)
        train_count = int(round(total * (train_pct / 100.0)))
        valid_count = int(round(total * (valid_pct / 100.0)))
        if train_count + valid_count > total:
            valid_count = max(0, total - train_count)

        splits = {
            'train': records[:train_count],
            'val': records[train_count:train_count + valid_count],
            'test': records[train_count + valid_count:]
        }
    exported = {'train': [], 'valid': [], 'test': []}
    categories = {name: index + 1 for index, name in enumerate(classes)}
    xml_root = voc_dir

    for split_name, split_records in splits.items():
        image_dir = os.path.join(target, 'images', split_name)
        os.makedirs(image_dir, exist_ok=True)
        coco = {
            'info': {'description': f'Jelibox {workspace} dataset'},
            'licenses': [],
            'images': [],
            'annotations': [],
            'categories': [
                {'id': category_id, 'name': name, 'supercategory': 'object'}
                for name, category_id in categories.items()
            ]
        }
        if skeleton:                                          # COCO keypoints: point names and 1-based skeleton lines
            for category in coco['categories']:
                category.update(keypoints=list(skeleton['keypoints']), skeleton=[[a + 1, b + 1] for a, b in skeleton['edges']])
        flip_idx = skeleton['flip_idx'] if skeleton else None
        annotation_id = 1
        image_id = 0

        for record in split_records:
            image_id += 1
            try:
                with Image.open(record['source']) as image:
                    image_width, image_height = image.size
                output_name = record['filename']
                destination = os.path.join(image_dir, output_name)
                if os.path.exists(destination):
                    output_name = f"{os.path.basename(os.path.dirname(record['source']))}_{record['filename']}"
                    destination = os.path.join(image_dir, output_name)
                keep = augment is None or augment.keeps_original(split_name)
                pre_img, pre_tf = preprocess.original(record['source']) if preprocess else (None, None)
                src_w, src_h = image_width, image_height
                if pre_img is not None:
                    image_height, image_width = pre_img.shape[:2]
                if keep:
                    if pre_img is not None:
                        write_image(destination, pre_img)
                    else:
                        shutil.copy2(record['source'], destination)
            except (OSError, ValueError) as exc:
                print(f"[COCO] Skipping {record['source']}: {exc}")
                continue

            if skeleton:
                annotations = pose_coco_annotations(labels_dir, record, src_w, src_h, classes, categories,
                                                    len(skeleton['keypoints']))
            else:
                annotations = read_coco_annotations(os.path.join(xml_root, record['base'] + '.xml'), src_w, src_h, categories)
            if keep:
                exported['valid' if split_name == 'val' else split_name].append(output_name)
                coco['images'].append({
                    'id': image_id,
                    'file_name': output_name,
                    'width': image_width,
                    'height': image_height
                })
                for annotation in annotations:
                    shown = annotation if pre_tf is None else coco_annotation(annotation, pre_tf, flip_idx)
                    shown['id'] = annotation_id
                    shown['image_id'] = image_id
                    coco['annotations'].append(shown)
                    annotation_id += 1
            else:
                image_id -= 1

            # Photometric copies keep the exact same boxes/polygons
            if augment is not None:
                stem, ext = os.path.splitext(output_name)
                for suffix, aug_img, tf in augment.copies(record['source'], split_name):
                    image_id += 1
                    aug_name = f"{stem}{suffix}{ext}"
                    try:
                        write_image(os.path.join(image_dir, aug_name), aug_img)
                    except (OSError, ValueError) as exc:
                        print(f"[COCO] Could not write {aug_name}: {exc}")
                        image_id -= 1
                        continue
                    coco['images'].append({
                        'id': image_id,
                        'file_name': aug_name,
                        'width': aug_img.shape[1],
                        'height': aug_img.shape[0]
                    })
                    for annotation in annotations:
                        clone = copy.deepcopy(annotation) if tf is None else coco_annotation(annotation, tf, flip_idx)
                        clone['id'] = annotation_id
                        clone['image_id'] = image_id
                        coco['annotations'].append(clone)
                        annotation_id += 1

            processed += 1
            if progress_cb:
                progress_cb(processed, total, f'Exporting COCO... {processed}/{total}')

        annotation_dir = os.path.join(target, 'annotations')
        os.makedirs(annotation_dir, exist_ok=True)
        json_path = os.path.join(annotation_dir, f'instances_{split_name}.json')
        with open(json_path, 'w', encoding='utf-8') as json_file:
            json.dump(coco, json_file, indent=2)

    _save_manifest(target, workspace, exported)
    return target


def export_yolo(records, labels_dir, workspace, classes, target, train_pct, valid_pct, progress_cb=None, augment=None,
                preprocess=None, rng=random, tags=None, skeleton=None):
    """Export the workspace's YOLO labels as a train/val/test split, pulling
    source images straight from datasetsInput (never from a copied folder)."""
    images_by_base = {r['base']: r['source'] for r in records}

    label_files = [f for f in os.listdir(labels_dir) if f.endswith('.txt')] \
        if os.path.isdir(labels_dir) else []
    pairs = [(images_by_base[base], base + '.txt')
             for base in (os.path.splitext(f)[0] for f in label_files)
             if base in images_by_base]

    if not pairs:
        raise ValueError(f'No labeled images found for workspace {workspace}')

    n = len(pairs)
    if tags is not None:
        train_part, valid_part, test_part = split_tags.partition(pairs, lambda p: p[0], tags, train_pct, valid_pct, rng)
        splits = {'train': train_part, 'val': valid_part, 'test': test_part}
    else:
        rng.shuffle(pairs)
        n_train = int(round(n * (train_pct / 100.0)))
        n_valid = int(round(n * (valid_pct / 100.0)))
        if n_train + n_valid > n:
            n_valid = max(0, n - n_train)
        splits = {
            'train': pairs[:n_train],
            'val': pairs[n_train:n_train + n_valid],
            'test': pairs[n_train + n_valid:]
        }

    from .annotation_io import pad_pose_text
    kpts = len(skeleton['keypoints']) if skeleton else 0
    flip_idx = skeleton['flip_idx'] if skeleton else None

    def moved_label(src, dst, tf):
        """The label of a picture written for the export: padded to the skeleton (Pose), moved by `tf`."""
        with open(src, encoding='utf-8') as f:
            text = f.read()
        if kpts:
            text = pad_pose_text(text, kpts)
        with open(dst, 'w', encoding='utf-8') as f:
            f.write(text if tf is None else yolo_label_text(text, tf, flip_idx))

    processed = 0
    for split_name, split_pairs in splits.items():
        out_images = os.path.join(target, split_name, 'images')
        out_labels = os.path.join(target, split_name, 'labels')
        os.makedirs(out_images, exist_ok=True)
        os.makedirs(out_labels, exist_ok=True)
        for img_src, lbl_name in split_pairs:
            keep = augment is None or augment.keeps_original(split_name)
            pre_img, pre_tf = preprocess.original(img_src) if preprocess else (None, None)
            if keep:
                try:
                    if pre_img is not None:
                        write_image(os.path.join(out_images, os.path.basename(img_src)), pre_img)
                    else:
                        shutil.copy2(img_src, os.path.join(out_images, os.path.basename(img_src)))
                except Exception:
                    pass
                try:
                    moved_label(os.path.join(labels_dir, lbl_name), os.path.join(out_labels, lbl_name), pre_tf)
                except Exception:
                    pass

            # Augmented copies: photometric ones reuse the label as is, flips/rotations move it
            if augment is not None:
                stem, ext = os.path.splitext(os.path.basename(img_src))
                for suffix, aug_img, tf in augment.copies(img_src, split_name):
                    try:
                        write_image(os.path.join(out_images, f"{stem}{suffix}{ext}"), aug_img)
                        moved_label(os.path.join(labels_dir, lbl_name), os.path.join(out_labels, f"{stem}{suffix}.txt"), tf)
                    except Exception as exc:
                        print(f"[YOLO] Could not write augmented copy of {stem}: {exc}")

            processed += 1
            if progress_cb:
                progress_cb(processed, n, f'Exporting YOLO... {processed}/{n}')

    try:
        data_yml = os.path.join(target, 'data.yml')
        with open(data_yml, 'w') as fy:
            fy.write(f"train: {os.path.abspath(os.path.join(target, 'train', 'images'))}\n")
            fy.write(f"val:   {os.path.abspath(os.path.join(target, 'val', 'images'))}\n")
            fy.write(f"test:  {os.path.abspath(os.path.join(target, 'test', 'images'))}\n")
            fy.write(f"nc:    {len(classes)}\n")
            fy.write('names:\n')
            for i, name in enumerate(classes):
                fy.write(f"  {i}: {name}\n")
            if skeleton:
                fy.write(f"kpt_shape: [{kpts}, 3]\nflip_idx: {json.dumps(list(flip_idx))}\nkpt_names:\n")
                fy.write("".join(f"  {i}: {name}\n" for i, name in enumerate(skeleton['keypoints'])))
    except Exception:
        pass

    _save_manifest(target, workspace, {('valid' if k == 'val' else k): [p[0] for p in v] for k, v in splits.items()})
    return target


def export_voc(records, voc_dir, workspace, target, train_pct, valid_pct, progress_cb=None, augment=None,
               preprocess=None, rng=random, tags=None):
    """Export indexed workspace images and their VOC XML annotations."""
    images_found = [r['source'] for r in records]

    if not images_found:
        raise ValueError(f'No images found for workspace {workspace} in datasetsInput')

    n = len(images_found)
    if tags is not None:
        train_imgs, valid_imgs, test_imgs = split_tags.partition(images_found, lambda p: p, tags, train_pct, valid_pct, rng)
    else:
        rng.shuffle(images_found)
        n_train = int(round(n * (train_pct / 100.0)))
        n_valid = int(round(n * (valid_pct / 100.0)))
        if n_train + n_valid > n:
            n_valid = max(0, n - n_train)

        train_imgs = images_found[:n_train]
        valid_imgs = images_found[n_train:n_train + n_valid]
        test_imgs = images_found[n_train + n_valid:]

    processed = 0
    for split_name, imgs_list in (('train', train_imgs), ('valid', valid_imgs), ('test', test_imgs)):
        out_dir = os.path.join(target, split_name)
        os.makedirs(out_dir, exist_ok=True)
        for img_path in imgs_list:
            keep = augment is None or augment.keeps_original(split_name)
            pre_img, pre_tf = preprocess.original(img_path) if preprocess else (None, None)
            base = os.path.splitext(os.path.basename(img_path))[0]
            xml_path = os.path.join(voc_dir, base + '.xml')
            if keep:
                try:
                    if pre_img is not None:
                        write_image(os.path.join(out_dir, os.path.basename(img_path)), pre_img)
                    else:
                        shutil.copy2(img_path, os.path.join(out_dir, os.path.basename(img_path)))
                except Exception:
                    pass
                if os.path.exists(xml_path):
                    try:
                        if pre_tf is None:
                            shutil.copy2(xml_path, os.path.join(out_dir, base + '.xml'))
                        else:
                            voc_xml_write(xml_path, os.path.join(out_dir, base + '.xml'),
                                          os.path.basename(img_path), pre_tf)
                    except Exception:
                        pass

            # Augmented copies: same objects (moved with the image for flips/rotations)
            if augment is not None:
                img_stem, img_ext = os.path.splitext(os.path.basename(img_path))
                for suffix, aug_img, tf in augment.copies(img_path, split_name):
                    aug_name = f"{img_stem}{suffix}{img_ext}"
                    try:
                        write_image(os.path.join(out_dir, aug_name), aug_img)
                        if os.path.exists(xml_path):
                            voc_xml_write(xml_path, os.path.join(out_dir, f"{img_stem}{suffix}.xml"),
                                          aug_name, tf)
                    except Exception as exc:
                        print(f"[VOC] Could not write augmented copy of {img_stem}: {exc}")

            processed += 1
            if progress_cb:
                progress_cb(processed, n, f'Exporting Pascal VOC... {processed}/{n}')

    _save_manifest(target, workspace, {'train': train_imgs, 'valid': valid_imgs, 'test': test_imgs})
    return target
