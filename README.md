# SAM 2.1 Dataset Upgrading Pipeline

This repository demonstrates how to use Meta's **Segment Anything Model 2.1 (SAM 2)** to automatically "upgrade" a basic bounding-box dataset into a high-fidelity **Instance Segmentation (Polygon)** dataset, which is then used to train a lightning-fast YOLOv8 student model.

## Pipeline Overview

1. **Dataset Acquisition**: Downloaded the Aquarium dataset (YOLOv8 Bounding Box format) from Roboflow Universe.
2. **Zero-Shot SAM 2 Inference**: Ran SAM 2 locally to prove it can accept bounding box prompts and generate pixel-perfect masks.
3. **Automated Upgrading**: Fed the entire dataset's bounding boxes into SAM 2 simultaneously to generate visual masks.
4. **Format Conversion**: Extracted the polygon coordinates from SAM 2's tensors and saved them into standard `YOLO-seg` text files.
5. **Student Training**: Trained a lightweight YOLOv8-nano Segmentation model on the newly generated polygon labels.
6. **Evaluation & Inference**: Achieved >0.96 mAP50 and demonstrated real-time mask generation without the heavy SAM 2 backbone.

## Prerequisites

- Python 3.10
- Conda (recommended for environment management)
- Roboflow API Key (for dataset downloading)

## Setup

1. Create and activate a conda environment:
   ```bash
   conda create -n sam2 python=3.10 -y
   conda activate sam2
   ```
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Create a `.env` file in the root directory and add your Roboflow API key:
   ```env
   ROBOFLOW_API_KEY="your_api_key_here"
   ```

## Usage

Run the scripts in the following order to execute the dataset upgrading pipeline:

1. `python download_dataset.py` - Fetches the initial bounding-box dataset.
2. `python first_sam2.py` - Tests SAM 2 on a single image and prints the tensor output.
3. `python auto_annotate.py` - Generates visual mask overlays for the whole dataset.
4. `python export_dataset.py` - Extracts polygons and saves them as YOLO-seg labels.
5. `python train.py` - Configures the new dataset structure and trains the YOLOv8-seg model.
6. `python evaluate.py` - Evaluates the student model's mask accuracy.
7. `python student_inference.py` - Runs lightning-fast mask prediction on a test image.
