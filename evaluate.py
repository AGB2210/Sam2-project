import os
import glob
from ultralytics import YOLO

# 1. Find our best weights
runs_dir = os.path.join("runs", "segment")
latest_train_dir = max(glob.glob(os.path.join(runs_dir, 'train*')), key=os.path.getmtime)
model_path = os.path.join(latest_train_dir, "weights", "best.pt")

print(f"Loading student segmentation model for evaluation...")
model = YOLO(model_path)

# 2. Run the validation loop
if __name__ == '__main__':
    # We pass the same data.yaml we created during training
    metrics = model.val(data="sam2_dataset/data.yaml", workers=0)
    
    # 3. Extract the key metrics (Notice we use .seg instead of .box)
    print("\n--- Evaluation Results (Segmentation) ---")
    print(f"Mask mAP50-95 (Strict):  {metrics.seg.map:.4f}")
    print(f"Mask mAP50    (Lenient): {metrics.seg.map50:.4f}")