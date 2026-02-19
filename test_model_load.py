from model_handler import TTSModelHandler
import torch

print("Initializing handler...")
handler = TTSModelHandler()
print(f"Target Device: {handler.device}")

print("Loading model...")
model = handler.load_model()

if model:
    print(f"Model Device: {model.device}")
    # print(f"Model Memory Footprint ...")
    if str(model.device).startswith("cuda"):
        print("SUCCESS: Model is on CUDA (GPU)!")
    else:
        print("WARNING: Model is on CPU.")
else:
    print("FAILED: Model did not load.")
