
import cv2
import os

video_path = "dataset/input/road_video.mov"
output_folder = "dataset/evaluation_frames"

os.makedirs(output_folder, exist_ok=True)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Video could not be opened.")
    exit()

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Select 20 evenly spaced frames
frame_indices = [
    int(i * (total_frames - 1) / 19)
    for i in range(20)
]

saved_count = 0

for index in frame_indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ret, frame = cap.read()

    if ret:
        filename = f"frame_{index:04d}.jpg"
        output_path = os.path.join(output_folder, filename)
        cv2.imwrite(output_path, frame)
        saved_count += 1

cap.release()

print("Frame extraction completed!")
print("Saved frames:", saved_count)
print("Output folder:", output_folder)
