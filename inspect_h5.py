import h5py
import numpy as np

# Change this to your actual file path
# file_path = r"C:\path\to\your\volume_100_slice_75.h5"
file_path = r"C:\Users\ubaja\Downloads\volume_100_slice_106.h5"
# file_path = file_path.replace('\\', '/')

with h5py.File(file_path, 'r') as f:
    print("Keys in file:", list(f.keys()))
    
    for key in f.keys():
        data = f[key][:]
        print(f"\n{key}:")
        print(f"  Shape: {data.shape}")
        print(f"  Dtype: {data.dtype}")
        print(f"  Min: {data.min()}, Max: {data.max()}")