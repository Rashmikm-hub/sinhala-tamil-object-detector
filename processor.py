import hashlib
import io
import json
import os
from datetime import datetime

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import YOLO

from labels import (
    COLOR_LABELS,
    OBJECT_LABELS,
    PATTERN_LABELS,
    POSITION_LABELS,
    POSTURE_LABELS,
    UI_TEXT,
)

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

model = YOLO("yolov8s.pt")


def fix_and_resize_image(raw_bytes):
    pil_img = Image.open(io.BytesIO(raw_bytes))
    pil_img = ImageOps.exif_transpose(pil_img)
    pil_img = pil_img.convert("RGB")
    max_side = 1280
    if max(pil_img.size) > max_side:
        pil_img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return pil_img


def check_duplicate(raw_bytes, pil_img, history):
    sha1 = hashlib.sha1(raw_bytes).hexdigest()
    phash = imagehash.phash(pil_img)

    for entry in history:
        if entry["sha1"] == sha1:
            return "exact", entry["filename"], entry["result"]
        if (phash - entry["phash"]) <= 6:
            return "near", entry["filename"], entry["result"]

    return None, None, None


def detect_dominant_color(bgr_crop, lang, ignore_skin=False, prefer_dark=False):
    if bgr_crop.size == 0:
        return COLOR_LABELS["black"][lang] if prefer_dark else COLOR_LABELS["gray"][lang]

    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    valid_mask = np.ones(h.shape, dtype=bool)
    if ignore_skin:
        ycrcb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2YCrCb)
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]
        skin_mask = (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)
        valid_mask &= ~skin_mask

    if prefer_dark:
        # For hair, ignore bright wall/background pixels
        valid_mask &= (v < 110)

    if np.sum(valid_mask) > 30:
        h = h[valid_mask]
        s = s[valid_mask]
        v = v[valid_mask]

    mean_v = float(np.mean(v))
    mean_s = float(np.mean(s))

    if mean_v < 55:
        key = "black"
    elif mean_s < 45 and mean_v > 180:
        key = "white"
    elif mean_s < 45:
        key = "gray"
    else:
        mask = (s > 35) & (v > 25)
        if np.any(mask):
            median_h = float(np.median(h[mask]))
            median_v = float(np.median(v[mask]))
        else:
            median_h = float(np.median(h))
            median_v = mean_v

        if median_h < 10 or median_h >= 170:
            key = "red"
        elif median_h < 22:
            key = "brown" if median_v < 130 else "orange"
        elif median_h < 35:
            key = "yellow"
        elif median_h < 85:
            key = "green"
        elif median_h < 135:
            key = "blue"
        elif median_h < 155:
            key = "purple"
        else:
            key = "pink"

    return COLOR_LABELS[key][lang]


def detect_dress_pattern(bgr_crop, lang):
    if bgr_crop.size == 0 or min(bgr_crop.shape[:2]) < 15:
        return PATTERN_LABELS["plain"][lang]

    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    # Enhance local contrast so polka dots & small prints stand out
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
    gray = clahe.apply(gray)
    edges = cv2.Canny(gray, 40, 120)
    edge_density = float(np.mean(edges > 0))

    grad_x = float(np.mean(np.abs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3))))
    grad_y = float(np.mean(np.abs(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3))))

    if edge_density < 0.03:
        key = "plain"
    elif (grad_x > grad_y * 1.45) or (grad_y > grad_x * 1.45):
        key = "striped"
    else:
        key = "patterned"

    return PATTERN_LABELS[key][lang]


def get_position(box, img_w, lang):
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2.0
    ratio = center_x / max(img_w, 1)
    if ratio < 0.35:
        return POSITION_LABELS["left"][lang]
    elif ratio > 0.65:
        return POSITION_LABELS["right"][lang]
    return POSITION_LABELS["center"][lang]


def get_posture(box, lang):
    x1, y1, x2, y2 = box
    w = max(x2 - x1, 1)
    h = max(y2 - y1, 1)
    return POSTURE_LABELS["standing"][lang] if (h / w) >= 1.75 else POSTURE_LABELS["sitting"][lang]


def detect_hair_color(bgr_person_crop, lang):
    if bgr_person_crop.size == 0:
        return COLOR_LABELS["black"][lang]
    h, w = bgr_person_crop.shape[:2]
    hair_crop = bgr_person_crop[0:max(int(h * 0.25), 1), int(w * 0.22):int(w * 0.78)]
    return detect_dominant_color(hair_crop, lang, ignore_skin=True, prefer_dark=True)


def detect_glasses(bgr_person_crop, lang):
    txt = UI_TEXT[lang]
    if bgr_person_crop.size == 0:
        return txt["glasses_no"]
    gray = cv2.cvtColor(bgr_person_crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    eye_roi = gray[int(h * 0.16):int(h * 0.48), int(w * 0.18):int(w * 0.82)]
    if eye_roi.size == 0:
        return txt["glasses_no"]

    # Lowered thresholds to reliably catch glasses frames & lens reflections
    edges = cv2.Canny(eye_roi, 45, 130)
    edge_density = float(np.mean(edges > 0))
    bright_spots = float(np.mean(eye_roi > 200))

    if edge_density > 0.045 or bright_spots > 0.015:
        return txt["glasses_yes"]
    return txt["glasses_no"]


def assess_and_enhance(cv_img, lang):
    txt = UI_TEXT[lang]
    warnings = []
    enhanced = False

    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray) / 255.0)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if brightness < 0.25:
        lab = cv2.cvtColor(cv_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        cv_img = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)
        enhanced = True
        warnings.append(txt["warn_dark"])
    elif np.mean(gray > 240) > 0.30 or brightness > 0.80:
        ycrcb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        cv_img = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        enhanced = True
        warnings.append(txt["warn_bright"])

    if blur_score < 80.0:
        warnings.append(txt["warn_blur"])

    noise_est = float(np.mean(np.abs(cv2.Laplacian(gray, cv2.CV_64F))))
    if noise_est > 25.0 and blur_score > 100.0:
        cv_img = cv2.bilateralFilter(cv_img, d=5, sigmaColor=50, sigmaSpace=50)
        enhanced = True
        warnings.append(txt["warn_noisy"])

    quality = {
        "brightness": round(brightness, 2),
        "blur_score": round(blur_score, 1),
        "enhanced": enhanced,
    }
    return cv_img, quality, warnings


def draw_native_boxes(pil_img, objects, lang):
    draw = ImageDraw.Draw(pil_img)
    font_path = UI_TEXT[lang]["font_path"]
    try:
        font = ImageFont.truetype(font_path, 22)
    except Exception:
        font = ImageFont.load_default()

    for obj in objects:
        x1, y1, x2, y2 = obj["box"]
        color_txt = obj.get("color", "")
        label_text = f"{obj['label']} {obj['index']} ({color_txt})" if color_txt else f"{obj['label']} {obj['index']}"
        draw.rectangle([x1, y1, x2, y2], outline=(16, 185, 129), width=3)

        bbox = draw.textbbox((x1, y1), label_text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        bg_y1 = max(0, y1 - text_h - 8)
        draw.rectangle([x1, bg_y1, x1 + text_w + 12, bg_y1 + text_h + 6], fill=(5, 150, 105))
        draw.text((x1 + 6, bg_y1 + 2), label_text, font=font, fill=(255, 255, 255))

    return pil_img


def analyze_image(raw_bytes, filename, lang, history):
    txt = UI_TEXT[lang]
    pil_img = fix_and_resize_image(raw_bytes)
    dup_type, dup_of, prev_result = check_duplicate(raw_bytes, pil_img, history)

    if dup_type == "exact":
        copied = json.loads(json.dumps(prev_result))
        copied["duplicate_of"] = dup_of
        copied["warnings"] = [txt["warn_exact_dup"]] + copied.get("warnings", [])
        return copied, None, True

    cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    img_h, img_w = cv_img.shape[:2]
    cv_img, quality, warnings = assess_and_enhance(cv_img, lang)

    if dup_type == "near":
        warnings.insert(0, txt["warn_near_dup"])

    results = model.predict(cv_img, conf=0.45, iou=0.45, verbose=False)[0]

    counts = {}
    objects = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        en_name = model.names[cls_id]
        native_name = OBJECT_LABELS.get(en_name, {}).get(lang, txt["fallback_label"])
        counts[native_name] = counts.get(native_name, 0) + 1
        idx = counts[native_name]
        conf = round(float(box.conf[0]), 2)
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        coords = [x1, y1, x2, y2]

        bw = max(x2 - x1, 1)
        bh = max(y2 - y1, 1)
        cx1 = min(max(x1 + int(bw * 0.15), 0), img_w)
        cx2 = min(max(x2 - int(bw * 0.15), 0), img_w)
        cy1 = min(max(y1 + int(bh * 0.15), 0), img_h)
        cy2 = min(max(y2 - int(bh * 0.15), 0), img_h)
        obj_crop = cv_img[cy1:cy2, cx1:cx2]

        obj_info = {
            "label": native_name,
            "index": idx,
            "confidence": conf,
            "box": coords,
            "color": detect_dominant_color(obj_crop, lang),
            "position": get_position(coords, img_w, lang),
        }

        if en_name == "person":
            ty1 = min(max(y1 + int(bh * 0.68), 0), img_h)
            ty2 = min(max(y1 + int(bh * 0.98), 0), img_h)
            tx1 = min(max(x1 + int(bw * 0.15), 0), img_w)
            tx2 = min(max(x2 - int(bw * 0.15), 0), img_w)
            dress_crop = cv_img[ty1:ty2, tx1:tx2]
            obj_info["dress_color"] = detect_dominant_color(dress_crop, lang, ignore_skin=True)
            obj_info["color"] = obj_info["dress_color"]
            obj_info["pattern"] = detect_dress_pattern(dress_crop, lang)
            obj_info["posture"] = get_posture(coords, lang)

            person_crop = cv_img[max(y1, 0):min(y2, img_h), max(x1, 0):min(x2, img_w)]
            obj_info["hair_color"] = detect_hair_color(person_crop, lang)
            obj_info["glasses"] = detect_glasses(person_crop, lang)

        objects.append(obj_info)

    if len(objects) >= 10:
        warnings.append(txt["warn_crowded"])

    annotated_pil = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))
    annotated_pil = draw_native_boxes(annotated_pil, objects, lang)

    result_json = {
        "language": lang,
        "total_objects": len(objects),
        "counts": counts,
        "objects": objects,
        "image_quality": quality,
        "warnings": warnings,
        "duplicate_of": dup_of if dup_type else None,
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    img_out = os.path.join(OUTPUT_DIR, f"{timestamp}_labelled.png")
    json_out = os.path.join(OUTPUT_DIR, f"{timestamp}_result.json")
    annotated_pil.save(img_out)
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(result_json, f, ensure_ascii=False, indent=2)

    history.append({
        "sha1": hashlib.sha1(raw_bytes).hexdigest(),
        "phash": imagehash.phash(pil_img),
        "filename": filename,
        "result": result_json,
    })

    return result_json, annotated_pil, False