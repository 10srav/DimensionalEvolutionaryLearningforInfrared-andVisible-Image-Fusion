"""
DCEvo FastAPI Inference Service

REST API for infrared-visible image fusion.

Endpoints:
- POST /fuse: Fuse IR and visible images, return fused image + detections
- GET /health: Health check
- GET /metrics: Performance metrics

Usage:
    uvicorn api.main:app --host 0.0.0.0 --port 8000
"""

import os
import base64
import io
import time
from pathlib import Path
from typing import Optional, List, Dict, Any

import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import yaml

# Import model
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from models import DCEvo


# ============ Configuration ============
CONFIG_PATH = Path(__file__).parent.parent / 'configs' / 'config.yaml'
CHECKPOINT_PATH = Path(__file__).parent.parent / 'checkpoints' / 'best.pth'

# Load config
def load_config():
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, 'r') as f:
            return yaml.safe_load(f)
    return {}

config = load_config()

# ============ App Setup ============
app = FastAPI(
    title="DCEvo Fusion API",
    description="Infrared and Visible Image Fusion with Task-Driven Evolutionary Learning",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============ Global State ============
class ModelState:
    model: Optional[DCEvo] = None
    device: torch.device = torch.device('cpu')
    is_loaded: bool = False
    inference_count: int = 0
    total_time: float = 0.0

state = ModelState()


# ============ Response Models ============
class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2]

class FusionResponse(BaseModel):
    fused_image: str  # Base64 encoded PNG
    detections: List[Detection] = []
    inference_time_ms: float

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str

class MetricsResponse(BaseModel):
    inference_count: int
    average_time_ms: float
    total_time_s: float


# ============ Helper Functions ============
def load_model():
    """Load DCEvo model and weights."""
    state.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create model
    state.model = DCEvo(config=config)
    
    # Load checkpoint if available
    if CHECKPOINT_PATH.exists():
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=state.device, weights_only=False)
        result = state.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        if result.missing_keys:
            print(f"Note: {len(result.missing_keys)} keys not in checkpoint (e.g. detection/CDE modules) - using initialized weights")
        if result.unexpected_keys:
            print(f"Warning: {len(result.unexpected_keys)} unexpected keys in checkpoint")
        print(f"Loaded checkpoint from {CHECKPOINT_PATH}")
    else:
        print("Warning: No checkpoint found, using random weights")
    
    state.model.to(state.device)
    state.model.eval()
    state.is_loaded = True
    print(f"Model loaded on {state.device}")


def preprocess_image(
    image_bytes: bytes,
    grayscale: bool = False,
    target_size: tuple = (640, 640)
) -> torch.Tensor:
    """Preprocess uploaded image to tensor."""
    img = Image.open(io.BytesIO(image_bytes))
    
    if grayscale:
        img = img.convert('L')
    else:
        img = img.convert('RGB')
    
    img = img.resize((target_size[1], target_size[0]), Image.BILINEAR)
    
    # Convert to numpy and normalize
    arr = np.array(img, dtype=np.float32) / 255.0
    
    # Convert to tensor
    if grayscale:
        tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    else:
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
    
    return tensor


def tensor_to_base64(tensor: torch.Tensor) -> str:
    """Convert output tensor to base64 encoded PNG."""
    # Remove batch dimension and convert to numpy
    arr = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    
    # Scale to 0-255
    arr = (arr * 255).clip(0, 255).astype(np.uint8)
    
    # Convert to PIL Image
    if arr.shape[2] == 1:
        img = Image.fromarray(arr.squeeze(), mode='L')
    else:
        img = Image.fromarray(arr, mode='RGB')
    
    # Encode to base64
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    base64_str = base64.b64encode(buffer.getvalue()).decode('utf-8')
    
    return base64_str


# ============ Startup/Shutdown ============
@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    load_model()


# ============ Endpoints ============
@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if state.is_loaded else "loading",
        model_loaded=state.is_loaded,
        device=str(state.device)
    )


@app.get("/metrics", response_model=MetricsResponse)
async def metrics():
    """Get inference metrics."""
    avg_time = (state.total_time / state.inference_count * 1000) if state.inference_count > 0 else 0
    return MetricsResponse(
        inference_count=state.inference_count,
        average_time_ms=avg_time,
        total_time_s=state.total_time
    )


@app.post("/fuse", response_model=FusionResponse)
async def fuse(
    ir: UploadFile = File(..., description="Infrared image"),
    vis: UploadFile = File(..., description="Visible image"),
    run_detection: bool = Query(True, description="Run object detection on fused image")
):
    """
    Fuse infrared and visible images.
    
    Upload both IR and visible images, receive:
    - Fused image as base64 PNG
    - Object detection results (optional)
    - Inference time
    """
    if not state.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    
    start_time = time.time()
    
    try:
        # Read and preprocess images
        ir_bytes = await ir.read()
        vis_bytes = await vis.read()
        
        target_size = tuple(config.get('data', {}).get('image_size', [640, 640]))
        
        ir_tensor = preprocess_image(ir_bytes, grayscale=True, target_size=target_size)
        vis_tensor = preprocess_image(vis_bytes, grayscale=False, target_size=target_size)
        
        ir_tensor = ir_tensor.to(state.device)
        vis_tensor = vis_tensor.to(state.device)
        
        # Inference
        with torch.no_grad():
            outputs = state.model(ir_tensor, vis_tensor, return_features=False)
            fused = outputs['fused']
        
        # Convert to base64
        fused_b64 = tensor_to_base64(fused)
        
        # Run detection if requested
        detections = []
        if run_detection:
            det_results = state.model.get_detection_predictions(fused)
            if det_results is not None:
                # Parse YOLO results
                # (This depends on ultralytics result format)
                pass  # Placeholder - actual parsing would go here
        
        # Update metrics
        inference_time = time.time() - start_time
        state.inference_count += 1
        state.total_time += inference_time
        
        return FusionResponse(
            fused_image=fused_b64,
            detections=detections,
            inference_time_ms=inference_time * 1000
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/fuse/batch")
async def fuse_batch(
    ir_images: List[UploadFile] = File(..., description="Infrared images"),
    vis_images: List[UploadFile] = File(..., description="Visible images")
):
    """
    Batch fusion of multiple image pairs.
    
    Upload matching lists of IR and visible images.
    """
    if len(ir_images) != len(vis_images):
        raise HTTPException(
            status_code=400,
            detail="Number of IR and visible images must match"
        )
    
    results = []
    for ir, vis in zip(ir_images, vis_images):
        result = await fuse(ir, vis, run_detection=False)
        results.append(result)
    
    return {"results": results}


# ============ Main ============
if __name__ == "__main__":
    import uvicorn
    
    api_config = config.get('api', {})
    uvicorn.run(
        app,
        host=api_config.get('host', '0.0.0.0'),
        port=api_config.get('port', 8000)
    )
