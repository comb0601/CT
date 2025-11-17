<div align="center">

# X-ray Imaging Suite

### A Comprehensive Suite of Tools for X-ray/CT Imaging, Reconstruction, and Geometric Calibration

---

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyQt](https://img.shields.io/badge/PyQt-6-green.svg)](https://www.riverbankcomputing.com/software/pyqt/)
[![ASTRA](https://img.shields.io/badge/ASTRA-Toolbox-orange.svg)](https://www.astra-toolbox.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## Overview

This suite provides three powerful tools for advanced X-ray and CT imaging workflows, from data acquisition and geometric calibration to 3D reconstruction and visualization. Built with Python and optimized for performance using GPU acceleration.

---

## Tools

<table>
<tr>
<td width="33%" align="center">

### VX3D
**3D Visualization**

<img src="images/VX3D.png" alt="VX3D Interface" width="100%"/>

Volume rendering and visualization with oblique reslicing capabilities and interactive display

</td>
<td width="33%" align="center">

### VXRE
**Reconstruction Engine**

<img src="images/VXRE.png" alt="VXRE Interface" width="100%"/>

CT/X-ray reconstruction software with advanced processing and multiple filter implementations

</td>
<td width="33%" align="center">

### VXREGC
**Geometry Calibration**

<img src="images/VXREGC.png" alt="VXREGC Interface" width="100%"/>

Geometric calibration tools with automated bead detection and parameter optimization

</td>
</tr>
</table>

---

## Key Features

<table>
<tr>
<td width="50%">

### Reconstruction Engine (VXRE)
- **Advanced Filtering**
  - Ram-Lak
  - Shepp-Logan
  - Cosine
  - Hann
- **GPU Acceleration** via ASTRA toolbox
- **Beam Hardening Correction**
- **Streaming Reconstruction** for large datasets
- **Flexible Geometry** configurations
- **Multiple Format Support** (Raw, MHD, NPZ)

</td>
<td width="50%">

### Geometry Calibration (VXREGC)
- **Automated Marker Detection**
- **9-Parameter Calibration**
  - Source-Object Distance (SOD)
  - Source-Detector Distance (SDD)
  - Detector rotation angles
  - Offset parameters
- **Real-time Visualization**
- **Export Capabilities** (CSV, JSON, INI)
- **Raw File Handling** with various formats

</td>
</tr>
<tr>
<td width="50%">

### 3D Visualization (VX3D)
- **Volume Rendering**
- **Oblique Reslicing**
- **Interactive Display** using PyQt5 and vispy
- **Window/Level Adjustment**
- **Multiple View Modes**
- **Real-time Performance**

</td>
<td width="50%">

### Data Processing
- **Raw Binary File Support**
- **Configurable Endianness** and data types
- **Border Cropping** and preprocessing
- **MetaImage Format** (.mhd/.mha)
- **NumPy Arrays** (.npz)
- **Calibration Files** (JSON, CSV, TSV)

</td>
</tr>
</table>

---

## Technology Stack

<div align="center">

| Component | Technology |
|-----------|-----------|
| **GUI Framework** | PyQt6/PyQt5 |
| **Numerical Computing** | NumPy, SciPy |
| **Reconstruction** | ASTRA Toolbox (GPU-accelerated) |
| **3D Visualization** | vispy, OpenGL |
| **Image Processing** | scikit-image |
| **Data Formats** | Raw, MetaImage, HDF5 |

</div>

---

## Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (recommended for reconstruction)
- Conda package manager

### Setup Environment

```bash
# Clone the repository
git clone <repository-url>
cd CT

# Create conda environment
conda env create -f requirements.yml

# Activate environment
conda activate ct-imaging
```

---

## Usage

### Launch Individual Tools

```bash
# 3D Visualization
python VX3D/main.py

# CT Reconstruction
python VXRE/main.py

# Geometry Calibration
python VXREGC/main.py
```

### Typical Workflow

```mermaid
graph LR
    A[Raw X-ray Data] --> B[VXREGC<br/>Calibration]
    B --> C[VXRE<br/>Reconstruction]
    C --> D[VX3D<br/>Visualization]
    B -.Geometry Parameters.-> C
```

1. **Calibrate Geometry** - Use VXREGC to detect calibration markers and optimize geometry parameters
2. **Reconstruct Volume** - Import calibration results into VXRE and perform reconstruction
3. **Visualize Results** - Load reconstructed volume in VX3D for 3D visualization and analysis

---

## Project Structure

```
CT/
├── VX3D/                    # 3D Visualization Tool
│   └── main.py              # Application entry point
│
├── VXRE/                    # Reconstruction Engine
│   ├── main.py              # Application entry point
│   ├── projection/          # Projection data handling
│   ├── results/             # Reconstruction outputs
│   └── utils/
│       └── astra_recon.py   # ASTRA reconstruction engine
│
├── VXREGC/                  # Geometry Calibration
│   ├── main.py              # Application entry point
│   ├── data/                # Calibration data
│   │   ├── beads_2d.csv     # 2D bead positions
│   │   ├── beads_3d.csv     # 3D bead positions
│   │   └── results.csv      # Calibration results
│   └── utils/
│       ├── cv_preprocess.py # Image preprocessing
│       ├── loss_calculator.py # Optimization functions
│       └── simulator.py     # Geometry simulation
│
├── images/                  # Interface screenshots
├── requirements.yml         # Conda environment spec
└── README.md               # This file
```

---

## Supported File Formats

### Input Formats
- **Raw Binary** - Configurable endianness and data types
- **MetaImage** - .mhd/.mha format
- **NumPy Arrays** - .npz format
- **Calibration Files** - JSON, CSV, TSV

### Output Formats
- **Reconstructed Volumes** - Raw, MHD
- **Calibration Results** - CSV
- **Geometric Parameters** - INI
- **Detection Results** - CSV

---

## Performance

- **GPU Acceleration** - Utilizes CUDA-enabled GPUs for fast reconstruction
- **Streaming Processing** - Handles large datasets that exceed available RAM
- **Optimized Algorithms** - Efficient implementation of reconstruction filters
- **Real-time Visualization** - Interactive 3D rendering with smooth performance

---

## Requirements

See `requirements.yml` for the complete list of dependencies. Key packages include:

- PyQt6/PyQt5 - GUI framework
- NumPy - Numerical computations
- ASTRA toolbox - CT reconstruction
- scipy - Image processing
- vispy - 3D visualization
- scikit-image - Feature detection

---

## License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

<div align="center">

**Built with Python and ASTRA Toolbox**

Made for advanced X-ray and CT imaging workflows

</div>
