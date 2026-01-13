# DCEvo: Discriminative Cross-Dimensional Evolutionary Learning for Infrared and Visible Image Fusion

Implementation of the CVPR paper on task-driven infrared and visible image fusion using evolutionary learning.

## Overview

DCEvo combines:
- **Discriminative Enhancer (DE)**: Object-background feature separation via surround modulation
- **Cross-Dimensional Embedding (CDE)**: Detection feature integration for object-aware fusion
- **Evolutionary Algorithm (EA)**: Automatic loss coefficient optimization using genetic algorithms

## Architecture

```
IR Image ──┬── Encoder ─┬── DE ──┬─────────────┐
           │            │       │             ├── CDE ── Decoder ── Fused Image
Vis Image ─┴── Encoder ─┴── DE ──┴─────────────┤
                                               │
Vis Image ─── Detection (YOLOv8s) ─── FPN ────┘
```

## Installation

```bash
# Clone repository
git clone https://github.com/yourusername/DCEvo.git
cd DCEvo

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Training

```bash
# Train with default config
python train.py --config configs/config.yaml

# Train with custom settings
python train.py --config configs/config.yaml --epochs 100 --batch_size 8 --data_root ./data/M3FD
```

### Inference

```bash
# Fuse single image pair
python inference.py --ir path/to/ir.png --vis path/to/vis.png --output fused.png

# Run API server
python -m api.main
# API available at http://localhost:8000
```

### API Usage

```python
import requests

# Fuse images via API
files = {
    'ir': open('infrared.png', 'rb'),
    'vis': open('visible.png', 'rb')
}
response = requests.post('http://localhost:8000/fuse', files=files)
result = response.json()
# result['fused_image'] contains base64 encoded PNG
```

## Project Structure

```
DCEvo/
├── configs/           # Configuration files
├── models/            # Model architectures
│   ├── dcevo.py       # Main DCEvo model
│   ├── discriminative_enhancer.py  # DE module
│   ├── cross_dimensional_embedding.py  # CDE module
│   └── detection_network.py  # YOLOv8 wrapper
├── evolutionary/      # Genetic algorithm
│   ├── genetic_algorithm.py  # Main GA
│   ├── selection.py   # Roulette wheel selection
│   ├── crossover.py   # Crossover operators
│   └── mutation.py    # Gaussian mutation
├── losses/            # Loss functions
├── data/              # Dataset loaders
├── utils/             # Utilities
├── api/               # FastAPI service
├── train.py           # Training script
└── inference.py       # Inference script
```

## Supported Datasets

- **M3FD**: Multi-modal Feature Fusion Dataset (detection)
- **RoadScene**: Driving scene fusion
- **TNO**: TNO Image Fusion Dataset
- **FMB**: Full-time Multi-modality Benchmark (segmentation)

## Loss Functions

**Fusion Loss**: `L_Fu = α₁·L_SSIM + α₂·L_deco + α₃·L_grad + α₄·L_int`

**Detection Loss**: `L_Det = β₁·L_cls + β₂·L_box + β₃·L_dfl`

Coefficients (α, β) are automatically optimized by the evolutionary algorithm!

## Evaluation Metrics

- **Fusion**: MI, SSIM, VIF, Qabf, EN, SF, AG
- **Detection**: mAP50, mAP50-95, Precision, Recall
- **Segmentation**: mIoU, mAcc

## Configuration

Edit `configs/config.yaml` to customize:
- Model architecture parameters
- Training hyperparameters
- EA settings (population size, mutation rate)
- Dataset paths

## Citation

```bibtex
@inproceedings{dcevo2024,
  title={DCEvo: Discriminative Cross-Dimensional Evolutionary Learning for Infrared and Visible Image Fusion},
  author={...},
  booktitle={CVPR},
  year={2024}
}
```

## License

MIT License
