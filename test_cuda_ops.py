import torch

print(f"Torch: {torch.__version__}")
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Testing on {torch.cuda.get_device_name(0)}")
    try:
        x = torch.randn(1024, 1024, device=device, dtype=torch.float16)
        y = torch.randn(1024, 1024, device=device, dtype=torch.float16)
        print("Allocated tensors.")
        z = torch.matmul(x, y)
        print("Performed MatMul.")
        print("Success! Basic CUDA works.")
    except RuntimeError as e:
        print(f"FAILED: {e}")
else:
    print("CUDA not available.")
