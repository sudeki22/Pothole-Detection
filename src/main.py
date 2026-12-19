
import cv2
import numpy as np


def merge_boxes(boxes, gap=25):
    """
    Merge nearby bounding boxes.
    """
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

def process_image(image_path):

    # 1. Read image
    image = cv2.imread(image_path)

    if image is None:
        print("Error: Image could not be loaded.")
        return

    # 2. Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 3. CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    enhanced = clahe.apply(gray)

    # 4. Gaussian Blur
    blurred = cv2.GaussianBlur(
        enhanced, (5, 5), 0
    )

    # 5. Canny Edge Detection
    edges = cv2.Canny(blurred, 80, 180)

    # 6. Region of Interest
    height, width = image.shape[:2]

    road_mask = np.zeros((height, width), dtype=np.uint8)

    road_polygon = np.array([[
        (int(width * 0.10), height),
        (int(width * 0.20), int(height * 0.30)),
        (int(width * 0.80), int(height * 0.30)),
        (int(width * 0.90), height)
    ]], dtype=np.int32)

    cv2.fillPoly(road_mask, road_polygon, 255)

    cv2.imwrite(
        "dataset/output/roi_mask.jpg",
        road_mask
    )

    edges = cv2.bitwise_and(
        edges, edges, mask=road_mask
    )

    # 7. Morphological Closing
    kernel = np.ones((3, 3), np.uint8)

    closed = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    # 8. Find Contours
    contours, _ = cv2.findContours(
        closed,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    
    # 9. Collect Candidate Regions
    result = image.copy()
    candidate_boxes = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < 500 or area > 15000:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        if w < 25 or h < 15:
            continue

        if h == 0:
            continue

        aspect_ratio = w / h

        if aspect_ratio < 0.5 or aspect_ratio > 3.5:
            continue

        candidate_boxes.append((x, y, w, h))

    # 10. Merge Nearby Bounding Boxes
    merged_boxes = merge_boxes(candidate_boxes, gap=25)

    # 11. Draw Final Candidate Regions
    for x, y, w, h in merged_boxes:
        cv2.rectangle(
            result,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            result,
            "Possible Pothole",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    candidate_count = len(merged_boxes)

    # 10. Save Results
    cv2.imwrite("dataset/output/edges.jpg", edges)
    cv2.imwrite("dataset/output/closed.jpg", closed)
    cv2.imwrite("dataset/output/detections.jpg", result)

    print("Processing completed!")
    print("Candidate regions:", candidate_count)
    print("Results saved in dataset/output/")


def process_video(video_path, output_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error: Video could not be opened.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        print("Error: Output video could not be created.")
        cap.release()
        return

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    road_mask = np.zeros((height, width), dtype=np.uint8)

    road_polygon = np.array([[
        (int(width * 0.10), height),
        (int(width * 0.20), int(height * 0.30)),
        (int(width * 0.80), int(height * 0.30)),
        (int(width * 0.90), height)
    ]], dtype=np.int32)

    cv2.fillPoly(road_mask, road_polygon, 255)

    kernel = np.ones((3, 3), np.uint8)

    frame_number = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        enhanced = clahe.apply(gray)

        blurred = cv2.GaussianBlur(
            enhanced, (5, 5), 0
        )

        edges = cv2.Canny(blurred, 80, 180)

        edges = cv2.bitwise_and(
            edges,
            edges,
            mask=road_mask
        )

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
            if w < 25 or h < 15:
                continue

            if h == 0:
                continue

            aspect_ratio = w / h

            if aspect_ratio < 0.5 or aspect_ratio > 3.5:
                continue

            candidate_boxes.append((x, y, w, h))

        merged_boxes = merge_boxes(
            candidate_boxes,
            gap=25
        )

        result = frame.copy()

        for x, y, w, h in merged_boxes:
            cv2.rectangle(
                result,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                result,
                "Possible Pothole",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        writer.write(result)
        frame_number += 1

        if frame_number % 100 == 0:
            print(
                f"Processed {frame_number}/{total_frames} frames"
            )

    cap.release()
    writer.release()

    print("Video processing completed!")
    print("Total processed frames:", frame_number)
    print("Output saved:", output_path)
if __name__ == "__main__":
    process_image("dataset/input/test.jpg")
    process_video(
        "dataset/input/road_video.mov",
        "dataset/output/detected_potholes.mp4"
    )
