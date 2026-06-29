import os
import cv2
import glob
from ultralytics import YOLO

# 1. Find the most recently trained segmentation model
runs_dir = os.path.join("runs", "segment")
latest_train_dir = max(glob.glob(os.path.join(runs_dir, 'train*')), key=os.path.getmtime)
model_path = os.path.join(latest_train_dir, "weights", "best.pt")

print(f"Loading student segmentation model from: {model_path}")
model = YOLO(model_path)

# 2. Pick a new image from the test set
image_dir = os.path.join("Aquarium-Combined-2", "test", "images")
test_image = os.listdir(image_dir)[2] # Pick the 3rd image
test_image_path = os.path.join(image_dir, test_image)

# 3. Run the model!
results = model(test_image_path)

# 4. YOLO's plot() function will automatically draw the colored pixel masks!
output_image = results[0].plot()

# 5. Save the result
output_path = "student_segmentation_prediction.jpg"
cv2.imwrite(output_path, output_image)

print(f"Success! Saved student prediction to: {output_path}")