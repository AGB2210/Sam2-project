import torch
import supervision as sv
from inference import get_model

print("PyTorch Version:", torch.__version__)
print("Supervision Version:", sv.__version__)
print("CUDA Available:", torch.cuda.is_available())
print("Ready to run Segment Anything 2.1!")
