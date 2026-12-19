
import cv2
import numpy as np
import json
import os
import glob

# ==============================
# PROJECT SETTINGS
# ==============================

IMAGE_FOLDER = "dataset/evaluation_frames"
ANNOTATION_FILE = "dataset/annotations.json"
OUTPUT_FOLDER = "dataset/output"

IOU_THRESHOLD = 0.5


# ==============================
# MERGE NEARBY BOXES
# ==============================

def merge_boxes(boxes, gap=25):
    boxes = [list(box) for box in boxes]

    changed = True

    while changed:
        changed = False
        merged = []

        while boxes:
            current = boxes.pop(0)
            x1, y1, w1, h1 = current

            i = 0

            while i < len(boxes):
                x2, y2, w2, h2 = boxes[i]

                close_x = (
                    x1 <= x2 + w2 + gap and
                    x1 + w1 + gap >= x2
                )

                close_y = (
                    y1 <= y2 + h2 + gap and
                    y1 + h1 + gap >= y2
                )

                if close_x and close_y:
                    new_x = min(x1, x2)
                    new_y = min(y1, y2)

                    new_right = max(x1 + w1, x2 + w2)
                    new_bottom = max(y1 + h1, y2 + h2)

                    current = [
                        new_x,
                        new_y,
                        new_right - new_x,
                        new_bottom - new_y
                    ]

                    x1, y1, w1, h1 = current

                    boxes.pop(i)
                    changed = True
                    i = 0

                else:
                    i += 1

            merged.append(current)

        boxes = merged

    return boxes


# ==============================
# POTHOLE DETECTION
# ==============================

def detect_potholes(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    blurred = cv2.GaussianBlur(
        enhanced,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blurred,
        80,
        180
    )

    # Use the full frame for this evaluation experiment.
    kernel = np.ones((3, 3), np.uint8)

    closed = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    contours, _ = cv2.findContours(
        closed,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidate_boxes = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < 500 or area > 15000:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        if h == 0:
            continue

        if w < 25 or h < 15:
            continue

        aspect_ratio = w / h

        if aspect_ratio < 0.5 or aspect_ratio > 3.5:
            continue

        candidate_boxes.append((x, y, w, h))

    return merge_boxes(candidate_boxes, gap=25)


# ==============================
# INTERSECTION OVER UNION
# ==============================

def calculate_iou(box_a, box_b):

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    x_left = max(ax1, bx1)
    y_top = max(ay1, by1)

    x_right = min(ax2, bx2)
    y_bottom = min(ay2, by2)

    intersection = (
        max(0, x_right - x_left) *
        max(0, y_bottom - y_top)
    )

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ==============================
# MATCH PREDICTIONS AND LABELS
# ==============================

def match_boxes(predictions, ground_truth):

    possible_matches = []

    for pred_index, pred in enumerate(predictions):

        for gt_index, gt in enumerate(ground_truth):

            iou = calculate_iou(pred, gt)

            if iou >= IOU_THRESHOLD:
                possible_matches.append(
                    (iou, pred_index, gt_index)
                )

    possible_matches.sort(reverse=True)

    used_predictions = set()
    used_ground_truth = set()

    matches = []

    for iou, pred_index, gt_index in possible_matches:

        if (
            pred_index not in used_predictions
            and gt_index not in used_ground_truth
        ):

            matches.append((pred_index, gt_index))

            used_predictions.add(pred_index)
            used_ground_truth.add(gt_index)

    tp = len(matches)
    fp = len(predictions) - tp
    fn = len(ground_truth) - tp

    return tp, fp, fn


# ==============================
# VISUAL COMPARISON
# ==============================

def visualize_comparison(filename, annotations):

    image_path = os.path.join(
        IMAGE_FOLDER,
        filename
    )

    image = cv2.imread(image_path)

    if image is None:
        print("Could not load comparison image.")
        return

    ground_truth = annotations.get(filename, [])

    predicted_xywh = detect_potholes(image)

    result = image.copy()

    # Ground truth boxes: GREEN
    for x1, y1, x2, y2 in ground_truth:

        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

    # Predicted boxes: RED
    for x, y, w, h in predicted_xywh:

        cv2.rectangle(
            result,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            3
        )

    output_path = os.path.join(
        OUTPUT_FOLDER,
        "comparison.jpg"
    )

    cv2.imwrite(output_path, result)

    print("Comparison saved:", output_path)


# ==============================
# MAIN EVALUATION
# ==============================

def main():

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    with open(ANNOTATION_FILE, "r") as file:
        annotations = json.load(file)

    total_tp = 0
    total_fp = 0
    total_fn = 0

    image_files = sorted(
        glob.glob(
            os.path.join(IMAGE_FOLDER, "*.jpg")
        )
    )

    if not image_files:
        print("No evaluation images found.")
        return

    for image_path in image_files:

        filename = os.path.basename(image_path)

        image = cv2.imread(image_path)

        if image is None:
            print("Could not load:", filename)
            continue

        predicted_xywh = detect_potholes(image)

        # Convert xywh to xyxy
        predictions = []

        for x, y, w, h in predicted_xywh:

            predictions.append([
                x,
                y,
                x + w,
                y + h
            ])

        # Ground truth is stored as xyxy
        ground_truth = annotations.get(filename, [])

        tp, fp, fn = match_boxes(
            predictions,
            ground_truth
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

        print(
            f"{filename}: "
            f"TP={tp}, FP={fp}, FN={fn}"
        )

    # Calculate metrics

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0 else 0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0 else 0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    print("\n========== EVALUATION RESULTS ==========")

    print("Total TP:", total_tp)
    print("Total FP:", total_fp)
    print("Total FN:", total_fn)

    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1_score:.4f}")

    print("========================================")

    visualize_comparison(
        "frame_0000.jpg",
        annotations
    )


if __name__ == "__main__":
    main()
