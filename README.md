# 🧠 NeuroScan AI - Brain Tumor Segmentation MVP

AI-powered brain MRI tumor segmentation using U-Net deep learning. Automatically identifies and segments three types of tumor regions:

- **NCR (Necrotic Core)** - Dead tissue at tumor center (Red)
- **ED (Edema)** - Swelling around the tumor (Green)
- **ET (Enhancing Tumor)** - Active tumor tissue (Blue)

![NeuroScan AI Interface](docs/screenshot.png)

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- PyTorch 2.0+
- A trained U-Net model (`best_model.pth`) from the BraTS training script

### 1. Install Backend Dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 2. Add Your Trained Model

Copy your trained model to the backend folder:

```bash
cp /path/to/your/best_model.pth backend/
```

Or set the environment variable:

```bash
export MODEL_PATH=/path/to/your/best_model.pth
```

### 3. Start the Backend Server

```bash
cd backend
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`

### 4. Open the Frontend

Simply open `frontend/index.html` in your browser, or serve it:

```bash
cd frontend
python -m http.server 3000
```

Then visit `http://localhost:3000`

## 📁 Project Structure

```
brain-tumor-segmentation/
├── backend/
│   ├── app.py              # FastAPI server with U-Net model
│   ├── requirements.txt    # Python dependencies
│   ├── Dockerfile          # Container configuration
│   └── best_model.pth      # Your trained model (add this)
├── frontend/
│   ├── index.html          # React application
│   └── App.jsx             # React component (reference)
└── README.md
```

## 🔌 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/health` | GET | Detailed health status |
| `/segment` | POST | Segment a brain MRI image |
| `/segment-batch` | POST | Segment multiple images |

### Example API Usage

```python
import requests

# Upload and segment an image
with open('brain_scan.h5', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/segment',
        files={'file': f}
    )

result = response.json()
print(f"Tumor regions: {result['tumor_regions']}")
```

## 🖼️ Supported Input Formats

- **HDF5 files** (`.h5`, `.hdf5`) - From BraTS dataset preprocessing
- **Images** (`.png`, `.jpg`, `.jpeg`) - Standard medical images

For best results, use the preprocessed H5 files from your BraTS dataset that contain the 4-channel MRI data (T1, T1ce, T2, FLAIR).

## 🐳 Docker Deployment

Build and run with Docker:

```bash
cd backend
docker build -t neuroscan-api .
docker run -p 8000:8000 -v /path/to/model:/app/best_model.pth neuroscan-api
```

## ⚠️ Disclaimer

**For research and educational purposes only.** This tool is not intended for clinical diagnosis. Always consult qualified medical professionals for medical decisions.

## 📊 Model Architecture

The segmentation model uses a 2D U-Net architecture:

- **Encoder**: 4 levels with [64, 128, 256, 512] features
- **Bottleneck**: 1024 features
- **Decoder**: Symmetric to encoder with skip connections
- **Input**: 4-channel MRI (240×240×4)
- **Output**: 3-channel segmentation mask (240×240×3)

Total parameters: ~31 million

## 🏋️ Training Your Own Model

Use the provided `train_unet.py` script:

```bash
python train_unet.py
```

Configuration is in the `Config` class - adjust paths and hyperparameters as needed.

## 📝 License

MIT License - See LICENSE file for details.

## 🙏 Acknowledgments

- BraTS 2020 Challenge for the dataset
- MONAI Project for medical imaging tools
- FastAPI for the backend framework
