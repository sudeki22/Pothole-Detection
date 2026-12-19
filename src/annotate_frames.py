
import cv2
import os
import json
import glob

INPUT_FOLDER = "dataset/evaluation_frames"
OUTPUT_FILE = "dataset/annotations.json"

window_name = "Pothole Annotation"

image = None
display_image = None
boxes = []
current_box = None
drawing = False

annotations = {}

# Load existing annotations if available
if os.path.exists(OUTPUT_FILE):
    with open(OUTPUT_FILE, "r") as f:
        annotations = json.load(f)


def mouse_callback(event, x, y, flags, param):
    global drawing, current_box, boxes, display_image

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        current_box = [x, y, x, y]

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        current_box[2] = x
        current_box[3] = y

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        current_box[2] = x
        current_box[3] = y

        x1, y1, x2, y2 = current_box

        if abs(x2 - x1) > 5 and abs(y2 - y1) > 5:
            boxes.append([
                min(x1, x2),
                min(y1, y2),
                max(x1, x2),
                max(y1, y2)
            ])

        current_box = None


def draw_boxes():
    result = image.copy()

    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(
            result, (x1, y1), (x2, y2),
            (0, 255, 0), 2
        )

    if current_box:
        x1, y1, x2, y2 = current_box
        cv2.rectangle(
            result, (x1, y1), (x2, y2),
            (0, 0, 255), 2
        )

    return result


files = sorted(glob.glob(os.path.join(INPUT_FOLDER, "*.jpg")))

cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback(window_name, mouse_callback)

for file_path in files:
    filename = os.path.basename(file_path)
    image = cv2.imread(file_path)

    if image is None:
        continue

    boxes = [
        list(box)
        for box in annotations.get(filename, [])
    ]

    current_box = None

    while True:
        display_image = draw_boxes()
        cv2.imshow(window_name, display_image)

        key = cv2.waitKey(20) & 0xFF

        if key == ord("n"):
            annotations[filename] = boxes

            with open(OUTPUT_FILE, "w") as f:
                json.dump(annotations, f, indent=4)

            print(filename, "saved:", len(boxes), "boxes")
            break

        elif key == ord("u"):
            if boxes:
                boxes.pop()

        elif key == ord("q"):
            annotations[filename] = boxes

            with open(OUTPUT_FILE, "w") as f:
                json.dump(annotations, f, indent=4)

            print("Annotations saved!")
            cv2.destroyAllWindows()
            exit()

cv2.destroyAllWindows()

print("All frames annotated!")
print("Annotations saved to:", OUTPUT_FILE)
