import os
import shutil
from ultralytics import YOLO

print("Setting up dataset structure...")
# 1. Copy the images to match our exported labels
os.makedirs("sam2_dataset/images", exist_ok=True)
for img in os.listdir("Aquarium-Combined-2/test/images"):
    shutil.copy(os.path.join("Aquarium-Combined-2/test/images", img), 
                os.path.join("sam2_dataset/images", img))

# 2. Read the original class names from the dataset
original_yaml = os.path.join("Aquarium-Combined-2", "data.yaml")
with open(original_yaml, "r") as f:
    lines = f.readlines()

# 3. Create a new data.yaml pointing to our new SAM 2 dataset
new_yaml_path = os.path.join("sam2_dataset", "data.yaml")
with open(new_yaml_path, "w") as f:
    # We use forward slashes because Windows backslashes break YAML parsing!
    train_path = os.path.abspath('sam2_dataset/images').replace(os.sep, '/')
    f.write(f"train: {train_path}\n")
    f.write(f"val: {train_path}\n")
    # Hardcode the classes because the original yaml formatting confused the parser
    f.write(f"nc: 7\n")
    f.write(f"names: ['fish', 'jellyfish', 'penguin', 'shark', 'puffin', 'stingray', 'starfish']\n")

# 4. Load the YOLOv8 Nano Segmentation model
# Notice the "-seg" suffix!
model = YOLO("yolov8n-seg.pt")

print("Starting student model training...")

# 5. Train the model (with our Windows multiprocessing fix)
if __name__ == '__main__':
    results = model.train(
        data=new_yaml_path,
        epochs=100,
        imgsz=640,
        device="0",  # Change to "cpu" if no GPU
        workers=0
    )
    print("Training complete! Best weights saved to runs/segment/train/weights/best.pt")