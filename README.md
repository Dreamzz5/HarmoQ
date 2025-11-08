# HarmoQ: Harmonized Post-Training Quantization for High-Fidelity Image Super-Resolution


## Overview
HarmoQ presents a novel post-training quantization (PTQ) framework specifically designed for high-fidelity image super-resolution. Unlike conventional approaches that treat weight and activation quantization as independent processes, HarmoQ addresses their inherent coupling through coordinated optimization of quantization components, effectively reducing compound quantization errors and significantly enhancing the performance of low-bit quantized super-resolution models.

<p align="center">
<img src=fig/image.png />
</p>

## Key Features
- **Spectrum-Aware Quantization**: Optimizes for the asymmetric impact of weight and activation quantization on different frequency information.
- **Harmonized Quantization Framework**: Integrates spectral calibration, scale harmonization, and boundary refinement into a unified pipeline.
- **High Performance at Low Bit-width**: Maintains exceptional super-resolution quality even at 2-bit quantization.
- **Texture Preservation**: Demonstrates superior performance on texture-rich imagery.


## Experimental Results
In standard super-resolution benchmark evaluations, HarmoQ consistently outperforms existing PTQ methods:
- Achieves up to 0.46 dB PSNR improvement on Set5 dataset.
- Delivers 0.56 dB PSNR enhancement on Urban100 dataset.
- Excels in preserving fine-grained details and structural coherence.


## Project Structure
The repository is organized according to the following hierarchical structure:

```
.
├── README.md                 # Project documentation
├── fig                       # Visualization resources
│   └── image.png             # Framework illustration
├── options                   # Configuration files
│   ├── test                  # Testing configurations
│   └── train                 # Training configurations
└── basicsr                   # Core implementation
    ├── utils                 # Utility functions
    ├── metrics               # Evaluation metrics
    ├── losses                # Loss function implementations
    ├── models                # Model definitions
    ├── archs                 # Network architectures
    ├── data                  # Data processing modules
    ├── __init__.py           # Package initialization
    ├── getcalidata.py        # Calibration data acquisition
    ├── train.py              # Training procedure
    └── test.py               # Evaluation protocol
```

This structure follows conventional deep learning project organization principles, with modular components for reproducibility and extensibility. The `basicsr` directory contains the primary implementation components, while the `options` directory houses configuration files for various experimental settings.


## Installation and Usage

### Requirements
To be updated. (e.g., Python version, PyTorch version, dependent libraries, etc.)

### Installation
To be updated. (e.g., `pip install -r requirements.txt` or other installation steps)

### Quick Start
To be updated. (Basic commands for running the framework)

