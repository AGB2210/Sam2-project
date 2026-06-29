import os
from dotenv import load_dotenv
from roboflow import Roboflow

# Load your API key from .env
load_dotenv()
api_key = os.getenv("ROBOFLOW_API_KEY")

rf = Roboflow(api_key=api_key)

print("Downloading Aquarium dataset for SAM 2...")

# We will use the exact same dataset to demonstrate how SAM 2 
# can convert bounding boxes into pixel-perfect masks!
project = rf.workspace("brad-dwyer").project("aquarium-combined")
dataset = project.version(2).download("yolov8")

print(f"Dataset downloaded to: {dataset.location}")
