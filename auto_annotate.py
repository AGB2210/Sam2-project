import os
import cv2
from tqdm import tqdm
from ultralytics import SAM

# 1. Load SAM 2
model = SAM("sam2_b.pt")

image_dir = os.path.join("Aquarium-Combined-2", "test", "images")
labels_dir = os.path.join("Aquarium-Combined-2", "test", "labels")

# We will save the visualized masks here
output_dir = "auto_annotated_masks"
os.makedirs(output_dir, exist_ok=True)

print("Starting auto-annotation (Upgrading Boxes to Pixel Masks)...")

# 2. Loop through every image in the test folder
for image_name in tqdm(os.listdir(image_dir)):
    image_path = os.path.join(image_dir, image_name)
    label_path = os.path.join(labels_dir, image_name.replace(".jpg", ".txt"))
    
    if not os.path.exists(label_path):
        continue
        
    image = cv2.imread(image_path)
    img_h, img_w = image.shape[:2]
    
    # 3. Read ALL bounding boxes for this image
    boxes = []
    with open(label_path, "r") as f:
        for line in f.readlines():
            parts = line.strip().split()
            if len(parts) >= 5:
                _, x_c, y_c, w, h = map(float, parts[:5])
                x_min = int((x_c - w / 2) * img_w)
                y_min = int((y_c - h / 2) * img_h)
                x_max = int((x_c + w / 2) * img_w)
                y_max = int((y_c + h / 2) * img_h)
                boxes.append([x_min, y_min, x_max, y_max])
    
    if not boxes:
        continue
        
    # 4. Feed ALL boxes to SAM 2 simultaneously
    results = model(image, bboxes=boxes, verbose=False)
    
    # 5. Save the generated masks to our output folder
    output_image = results[0].plot()
    cv2.imwrite(os.path.join(output_dir, image_name), output_image)

print(f"\nAuto-annotation complete! Check the '{output_dir}' folder.")