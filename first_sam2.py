import os
import cv2
import numpy as np
import supervision as sv
from ultralytics import SAM

print("Loading SAM 2 model locally...")
# 1. Initialize SAM 2 locally using Ultralytics (bypasses API completely)
model = SAM("sam2_b.pt")

# 2. Grab an image and its corresponding label
image_dir = os.path.join("Aquarium-Combined-2", "test", "images")
labels_dir = os.path.join("Aquarium-Combined-2", "test", "labels")

image_name = os.listdir(image_dir)[0]
image_path = os.path.join(image_dir, image_name)
label_path = os.path.join(labels_dir, image_name.replace(".jpg", ".txt"))

image = cv2.imread(image_path)
print(f"Testing on image: {image_name}")

# 3. Read the first bounding box from the YOLO label file
with open(label_path, "r") as f:
    line = f.readline().strip().split()
    _, x_c, y_c, w, h = map(float, line) # YOLO format is normalized

# 4. Convert YOLO normalized coordinates back to exact pixels
img_h, img_w = image.shape[:2]
x_min = int((x_c - w / 2) * img_w)
y_min = int((y_c - h / 2) * img_h)
x_max = int((x_c + w / 2) * img_w)
y_max = int((y_c + h / 2) * img_h)
box = [x_min, y_min, x_max, y_max]

print(f"Feeding bounding box prompt to SAM 2: {box}")

# 5. Run SAM 2 inference using the bounding box as a prompt
results = model(image_path, bboxes=[box])

print("\n--- Inference Results ---")
# The result contains the pixel mask for the object
print(results[0].masks)