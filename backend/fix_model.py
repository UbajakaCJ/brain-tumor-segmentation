"""
Fix script for PyTorch model with incorrect zip structure.
The model is nested in a subfolder inside the zip, which PyTorch can't read.
"""

import zipfile
import tempfile
import shutil
import os
import torch

MODEL_PATH = "best_model.pth"
FIXED_PATH = "best_model_fixed.pth"

print(f"PyTorch version: {torch.__version__}")
print(f"Fixing model: {MODEL_PATH}")
print("-" * 50)

# Step 1: Extract the zip contents
with zipfile.ZipFile(MODEL_PATH, 'r') as z:
    files = z.namelist()
    print(f"Files in zip: {files[:10]}...")
    
    # Find the prefix (subfolder name)
    prefix = files[0].split('/')[0] + '/'
    print(f"Detected prefix: {prefix}")

# Step 2: Create a new zip with corrected structure
with tempfile.TemporaryDirectory() as tmpdir:
    # Extract everything
    with zipfile.ZipFile(MODEL_PATH, 'r') as z:
        z.extractall(tmpdir)
    
    # Find the extracted subfolder
    extracted_folder = os.path.join(tmpdir, prefix.rstrip('/'))
    
    if os.path.exists(extracted_folder):
        print(f"Found extracted folder: {extracted_folder}")
        
        # Create new zip with files at root level
        with zipfile.ZipFile(FIXED_PATH, 'w', zipfile.ZIP_DEFLATED) as new_zip:
            for root, dirs, files_in_dir in os.walk(extracted_folder):
                for file in files_in_dir:
                    file_path = os.path.join(root, file)
                    # Get the path relative to the extracted folder
                    arcname = os.path.relpath(file_path, extracted_folder)
                    new_zip.write(file_path, arcname)
                    print(f"  Added: {arcname}")
        
        print("-" * 50)
        print(f"✓ Created fixed model: {FIXED_PATH}")
        
        # Verify the fix
        print("\nVerifying fixed model...")
        try:
            checkpoint = torch.load(FIXED_PATH, map_location='cpu', weights_only=False)
            if isinstance(checkpoint, dict):
                print(f"✓ Model loaded successfully!")
                print(f"  Keys: {list(checkpoint.keys())}")
                if 'model_state_dict' in checkpoint:
                    print(f"  State dict keys: {len(checkpoint['model_state_dict'])} layers")
                if 'epoch' in checkpoint:
                    print(f"  Trained for: {checkpoint['epoch']} epochs")
                if 'val_dice' in checkpoint:
                    print(f"  Validation Dice: {checkpoint['val_dice']}")
            else:
                print(f"✓ Model loaded as state_dict with {len(checkpoint)} layers")
            
            print("\n" + "=" * 50)
            print(f"SUCCESS! Use '{FIXED_PATH}' as your model file.")
            print("=" * 50)
            
        except Exception as e:
            print(f"✗ Verification failed: {e}")
    else:
        print(f"✗ Could not find extracted folder")
