import sys

print("Python:", sys.version)
try:
    import torch
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("VRAM GiB:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
except Exception as exc:
    print("PyTorch check failed:", exc)
try:
    import tokenizers
    print("tokenizers:", tokenizers.__version__)
except Exception as exc:
    print("tokenizers check failed:", exc)
try:
    import numpy
    print("NumPy:", numpy.__version__)
except Exception as exc:
    print("NumPy check failed:", exc)
