# test_load.py
import torch

MODEL_PATH = "best_model.pth"

print(f"PyTorch version: {torch.__version__}")

# Try different loading methods
try:
    # Method 1: Standard load
    checkpoint = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)
    print("✓ Method 1 worked (weights_only=False)")
    print(f"  Keys: {checkpoint.keys() if isinstance(checkpoint, dict) else 'state_dict'}")
except Exception as e:
    print(f"✗ Method 1 failed: {e}")

try:
    # Method 2: With pickle module explicitly
    import pickle
    checkpoint = torch.load(MODEL_PATH, map_location='cpu', pickle_module=pickle)
    print("✓ Method 2 worked (pickle_module)")
except Exception as e:
    print(f"✗ Method 2 failed: {e}")

try:
    # Method 3: Check if it's a zip file
    import zipfile
    with zipfile.ZipFile(MODEL_PATH, 'r') as z:
        print(f"✓ It's a valid zip with files: {z.namelist()[:5]}...")
except Exception as e:
    print(f"✗ Not a valid zip: {e}")