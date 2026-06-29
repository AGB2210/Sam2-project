import os
import cv2
from tqdm import tqdm
from ultralytics import SAM

# 1. Load SAM 2
model = SAM("sam2_b.pt")

image_dir = os.path.join("Aquarium-Combined-2", "test", "images")
labels_dir = os.path.join("Aquarium-Combined-2", "test", "labels")

# 2. Create the export directory
yolo_out = os.path.join("sam2_dataset", "labels")
os.makedirs(yolo_out, exist_ok=True)

print("Exporting upgraded dataset to YOLO Segmentation format...")

# 3. Loop through images again to extract exact polygons
for image_name in tqdm(os.listdir(image_dir)):
    image_path = os.path.join(image_dir, image_name)
    label_path = os.path.join(labels_dir, image_name.replace(".jpg", ".txt"))
    
    if not os.path.exists(label_path):
        continue
        
    image = cv2.imread(image_path)
    img_h, img_w = image.shape[:2]
    
    boxes = []
    class_ids = []
    with open(label_path, "r") as f:
        for line in f.readlines():
            parts = line.strip().split()
            if len(parts) >= 5:
                class_ids.append(int(parts[0]))
                x_c, y_c, w, h = map(float, parts[1:5])
                x_min = int((x_c - w / 2) * img_w)
                y_min = int((y_c - h / 2) * img_h)
                x_max = int((x_c + w / 2) * img_w)
                y_max = int((y_c + h / 2) * img_h)
                boxes.append([x_min, y_min, x_max, y_max])
    
    if not boxes:
        continue
        
    results = model(image, bboxes=boxes, verbose=False)
    
    # 4. Save as YOLO polygon format: "class_id x1 y1 x2 y2 x3 y3..."
    out_path = os.path.join(yolo_out, image_name.replace(".jpg", ".txt"))
    with open(out_path, "w") as f:
        # SAM natively provides the mask polygons via .masks.xyn
        if results[0].masks is not None:
            for i, polygon_points in enumerate(results[0].masks.xyn):
                # Flatten the [x, y] pairs into a single space-separated string
                polygon_str = " ".join([f"{pt[0]:.5f} {pt[1]:.5f}" for pt in polygon_points])
                f.write(f"{class_ids[i]} {polygon_str}\n")

print(f"\nExport complete! The YOLO-seg text files are saved in: {yolo_out}")
print("Note: To export to COCO, we would pass these polygons through the supervision library (dataset.as_coco).")