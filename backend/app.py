"""
Brain Tumor Segmentation API
FastAPI backend for U-Net based brain MRI segmentation
"""

import os
import io
import base64
import numpy as np
from typing import Optional
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import h5py
import tempfile

# ============================================================
# U-Net Model Architecture (from training script)
# ============================================================
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.conv(x)


class UNet2D(nn.Module):
    def __init__(self, in_channels=4, out_channels=3, features=[64, 128, 256, 512]):
        super().__init__()
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)
        
        # Encoder
        for feature in features:
            self.encoders.append(DoubleConv(in_channels, feature))
            in_channels = feature
        
        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        
        # Decoder
        for feature in reversed(features):
            self.decoders.append(nn.ConvTranspose2d(feature * 2, feature, 2, 2))
            self.decoders.append(DoubleConv(feature * 2, feature))
        
        # Output
        self.final_conv = nn.Conv2d(features[0], out_channels, 1)
    
    def forward(self, x):
        skip_connections = []
        
        # Encoder path
        for encoder in self.encoders:
            x = encoder(x)
            skip_connections.append(x)
            x = self.pool(x)
        
        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]
        
        # Decoder path
        for idx in range(0, len(self.decoders), 2):
            x = self.decoders[idx](x)  # Upsample
            skip = skip_connections[idx // 2]
            
            # Handle size mismatch
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:])
            
            x = torch.cat([skip, x], dim=1)
            x = self.decoders[idx + 1](x)  # DoubleConv
        
        return self.final_conv(x)


# ============================================================
# FastAPI Application
# ============================================================
app = FastAPI(
    title="Brain Tumor Segmentation API",
    description="AI-powered brain MRI tumor segmentation using U-Net",
    version="1.0.0"
)

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model instance
model: Optional[UNet2D] = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model path
MODEL_PATH = os.environ.get("MODEL_PATH", "best_model.pth")


class SegmentationResult(BaseModel):
    success: bool
    message: str
    original_image: Optional[str] = None  # Base64 encoded
    segmentation_mask: Optional[str] = None  # Base64 encoded
    overlay_image: Optional[str] = None  # Base64 encoded
    tumor_regions: Optional[dict] = None
    dice_scores: Optional[dict] = None


def load_model():
    """Load the trained U-Net model"""
    global model
    
    model = UNet2D(in_channels=4, out_channels=3)
    
    if os.path.exists(MODEL_PATH):
        try:
            checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            print(f"✓ Model loaded successfully from {MODEL_PATH}")
        except RuntimeError as e:
            if "corrupted" in str(e) or "invalid header" in str(e):
                print(f"✗ ERROR: Model file is corrupted: {MODEL_PATH}")
                print(f"  Please re-save your model or provide a valid .pth file")
                print(f"  Running in DEMO MODE with random weights...")
            else:
                raise e
        except Exception as e:
            print(f"✗ ERROR loading model: {e}")
            print(f"  Running in DEMO MODE with random weights...")
    else:
        print(f"⚠ Warning: No model found at {MODEL_PATH}")
        print(f"  Running in DEMO MODE with random weights...")
        print(f"  Set MODEL_PATH environment variable to your trained model.")
    
    model.to(device)
    model.eval()
    return model


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    load_model()
    print(f"Server started. Using device: {device}")


def preprocess_image(image_data: np.ndarray) -> torch.Tensor:
    """Preprocess input image for model inference"""
    # Ensure correct shape (240, 240, 4) or handle single channel
    if len(image_data.shape) == 2:
        # Single channel - replicate to 4 channels
        image_data = np.stack([image_data] * 4, axis=-1)
    elif len(image_data.shape) == 3 and image_data.shape[-1] == 3:
        # RGB image - add a fourth channel (duplicate one)
        extra_channel = image_data[:, :, 0:1]
        image_data = np.concatenate([image_data, extra_channel], axis=-1)
    elif len(image_data.shape) == 3 and image_data.shape[-1] == 1:
        # Single channel with dimension - replicate to 4
        image_data = np.concatenate([image_data] * 4, axis=-1)
    
    # Resize to 240x240 if needed
    if image_data.shape[0] != 240 or image_data.shape[1] != 240:
        from PIL import Image
        resized_channels = []
        for i in range(image_data.shape[-1]):
            channel = Image.fromarray(image_data[:, :, i].astype(np.uint8))
            channel = channel.resize((240, 240), Image.BILINEAR)
            resized_channels.append(np.array(channel))
        image_data = np.stack(resized_channels, axis=-1)
    
    # Data is already normalized from BraTS preprocessing - just convert to float32
    image_data = image_data.astype(np.float32)
    
    # Convert to channels-first and add batch dimension
    image_tensor = torch.from_numpy(image_data.transpose(2, 0, 1)).unsqueeze(0)
    
    return image_tensor


def normalize_for_display(image_data: np.ndarray) -> np.ndarray:
    """Normalize image data to 0-255 range for display"""
    # Handle each channel separately for better visualization
    if len(image_data.shape) == 3:
        result = np.zeros_like(image_data, dtype=np.float32)
        for i in range(image_data.shape[-1]):
            channel = image_data[:, :, i].astype(np.float32)
            # Normalize each channel to 0-1 using min-max scaling
            c_min, c_max = channel.min(), channel.max()
            if c_max > c_min:
                result[:, :, i] = (channel - c_min) / (c_max - c_min)
            else:
                result[:, :, i] = 0
        return (result * 255).astype(np.uint8)
    else:
        # Single channel
        img = image_data.astype(np.float32)
        img_min, img_max = img.min(), img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min)
        else:
            img = np.zeros_like(img)
        return (img * 255).astype(np.uint8)


def create_colored_overlay(original: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Create colored overlay of segmentation on original image"""
    # Colors for each tumor region (RGB)
    colors = {
        'ncr': [255, 0, 0],      # Red - Necrotic Core
        'ed': [0, 255, 0],       # Green - Edema
        'et': [0, 0, 255],       # Blue - Enhancing Tumor
    }
    
    # Normalize original to 0-255 for display
    original = normalize_for_display(original)
    
    # Ensure original is RGB (take first 3 channels or convert grayscale)
    if len(original.shape) == 2:
        original = np.stack([original] * 3, axis=-1)
    elif original.shape[-1] == 4:
        original = original[:, :, :3]
    elif original.shape[-1] == 1:
        original = np.concatenate([original] * 3, axis=-1)
    
    overlay = original.copy().astype(np.float32)
    
    # Apply each mask channel with its color
    for i, (name, color) in enumerate(colors.items()):
        if i < mask.shape[-1]:
            mask_channel = mask[:, :, i]
            for c in range(3):
                overlay[:, :, c] = np.where(
                    mask_channel > 0.5,
                    overlay[:, :, c] * (1 - alpha) + color[c] * alpha,
                    overlay[:, :, c]
                )
    
    return overlay.astype(np.uint8)


def numpy_to_base64(arr: np.ndarray, is_normalized: bool = False) -> str:
    """Convert numpy array to base64 encoded PNG"""
    if is_normalized:
        # Data needs normalization for display (like MRI data)
        arr = normalize_for_display(arr)
    elif arr.max() <= 1 and arr.min() >= 0:
        arr = (arr * 255).astype(np.uint8)
    else:
        arr = arr.astype(np.uint8)
    
    img = Image.fromarray(arr)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def calculate_tumor_stats(mask: np.ndarray) -> dict:
    """Calculate statistics for each tumor region"""
    total_pixels = mask.shape[0] * mask.shape[1]
    
    stats = {
        'ncr': {
            'name': 'Necrotic Core',
            'pixels': int(np.sum(mask[:, :, 0] > 0.5)),
            'percentage': float(np.sum(mask[:, :, 0] > 0.5) / total_pixels * 100),
            'color': '#FF0000'
        },
        'ed': {
            'name': 'Edema',
            'pixels': int(np.sum(mask[:, :, 1] > 0.5)),
            'percentage': float(np.sum(mask[:, :, 1] > 0.5) / total_pixels * 100),
            'color': '#00FF00'
        },
        'et': {
            'name': 'Enhancing Tumor',
            'pixels': int(np.sum(mask[:, :, 2] > 0.5)),
            'percentage': float(np.sum(mask[:, :, 2] > 0.5) / total_pixels * 100),
            'color': '#0000FF'
        }
    }
    
    # Total tumor
    total_tumor = stats['ncr']['pixels'] + stats['ed']['pixels'] + stats['et']['pixels']
    stats['total'] = {
        'name': 'Total Tumor',
        'pixels': total_tumor,
        'percentage': float(total_tumor / total_pixels * 100),
        'color': '#FFFFFF'
    }
    
    return stats


@app.get("/")
async def root():
    """API health check"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(device),
        "message": "Brain Tumor Segmentation API is running"
    }


@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "model_parameters": sum(p.numel() for p in model.parameters()) if model else 0
    }


@app.post("/segment", response_model=SegmentationResult)
async def segment_image(file: UploadFile = File(...)):
    """
    Segment brain MRI image for tumor regions.
    
    Accepts:
    - HDF5 files (.h5) with 'image' dataset
    - Standard image files (PNG, JPG, etc.)
    
    Returns segmentation mask with three channels:
    - NCR (Necrotic Core) - Red
    - ED (Edema) - Green  
    - ET (Enhancing Tumor) - Blue
    """
    global model
    
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Read file content
        content = await file.read()
        filename = file.filename.lower()
        
        # Handle different file types
        if filename.endswith('.h5') or filename.endswith('.hdf5'):
            # HDF5 file
            with tempfile.NamedTemporaryFile(suffix='.h5', delete=False) as tmp:
                tmp.write(content)
                tmp_path = tmp.name
            
            try:
                with h5py.File(tmp_path, 'r') as f:
                    image_data = f['image'][:]  # (240, 240, 4)
            finally:
                os.unlink(tmp_path)
        else:
            # Standard image file
            image = Image.open(io.BytesIO(content))
            image_data = np.array(image)
        
        # Preprocess
        input_tensor = preprocess_image(image_data).to(device)
        
        # Inference
        with torch.no_grad():
            output = model(input_tensor)
            prediction = torch.sigmoid(output).cpu().numpy()[0]  # (3, 240, 240)
        
        # Convert to (H, W, C) format
        prediction = prediction.transpose(1, 2, 0)  # (240, 240, 3)
        
        # Threshold predictions
        binary_mask = (prediction > 0.5).astype(np.float32)
        
        # Prepare visualization
        if len(image_data.shape) == 3 and image_data.shape[-1] >= 3:
            display_image = image_data[:, :, :3]
        elif len(image_data.shape) == 3:
            display_image = image_data[:, :, 0]
        else:
            display_image = image_data
        
        # Resize display image if needed
        if display_image.shape[0] != 240 or display_image.shape[1] != 240:
            # For normalized data, we need to handle resizing carefully
            display_image = normalize_for_display(display_image)
            if len(display_image.shape) == 2:
                display_image = np.array(Image.fromarray(display_image).resize((240, 240)))
            else:
                display_image = np.array(Image.fromarray(display_image).resize((240, 240)))
        
        # Create overlay (this handles normalization internally now)
        overlay = create_colored_overlay(image_data, binary_mask)
        
        # Calculate tumor statistics
        tumor_stats = calculate_tumor_stats(binary_mask)
        
        # Create mask visualization (colored)
        mask_colored = np.zeros((240, 240, 3), dtype=np.uint8)
        mask_colored[:, :, 0] = (binary_mask[:, :, 0] * 255).astype(np.uint8)  # Red - NCR
        mask_colored[:, :, 1] = (binary_mask[:, :, 1] * 255).astype(np.uint8)  # Green - ED
        mask_colored[:, :, 2] = (binary_mask[:, :, 2] * 255).astype(np.uint8)  # Blue - ET
        
        # Normalize display image for output - use the new function
        display_normalized = normalize_for_display(display_image)
        
        if len(display_normalized.shape) == 2:
            display_normalized = np.stack([display_normalized] * 3, axis=-1)
        
        return SegmentationResult(
            success=True,
            message="Segmentation completed successfully",
            original_image=numpy_to_base64(display_normalized),
            segmentation_mask=numpy_to_base64(mask_colored),
            overlay_image=numpy_to_base64(overlay),
            tumor_regions=tumor_stats
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Segmentation failed: {str(e)}")


@app.post("/segment-batch")
async def segment_batch(files: list[UploadFile] = File(...)):
    """Segment multiple images in batch"""
    results = []
    for file in files:
        try:
            result = await segment_image(file)
            results.append({"filename": file.filename, "result": result})
        except HTTPException as e:
            results.append({"filename": file.filename, "error": e.detail})
    
    return {"results": results}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
