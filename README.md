# X-ray Imaging Suite

A comprehensive suite of tools for X-ray/CT imaging, reconstruction, and geometric calibration.

## Projects

### 1. VX3D
3D visualization tool for volumetric data.

![VX3D Interface](images/VX3D.png)

- Volume rendering and visualization
- Oblique reslicing capabilities
- Interactive display using PyQt5 and vispy

### 2. VXRE (X-Ray Reconstruction Engine)
CT/X-ray reconstruction software with advanced processing capabilities.

![VXRE Interface](images/VXRE.png)

Features:
- Raw image data loading and processing
- Multiple reconstruction filter implementations:
  - Ram-Lak
  - Shepp-Logan
  - Cosine
  - Hann
- Beam hardening correction
- ASTRA toolbox integration for efficient reconstruction
- Streaming reconstruction for large datasets
- Calibration file support

### 3. VXREGC (Geometry Calibration)
Geometric calibration tools for X-ray imaging systems.

![VXREGC Interface](images/VXREGC.png)

Features:
- Automated bead detection and analysis
- Multiple geometry parameter calibration
- Raw file handling with various formats
- Export capabilities for calibration results
- Real-time visualization of detection results

## Requirements

The project uses Python with the following key dependencies:
- PyQt6/PyQt5: GUI framework
- NumPy: Numerical computations
- ASTRA toolbox: CT reconstruction
- scipy: Image processing
- vispy: 3D visualization
- scikit-image: Feature detection (optional)

 To create the required environment using conda, run:

 ```bash
 conda env create -f requirements.yml
 ```
 
See `requirements.yml` for the complete list of dependencies.

## Project Structure

```
├── VX3D/               # 3D Visualization
│   └── main.py
├── VXRE/               # Reconstruction Engine
│   ├── main.py
│   ├── projection/
│   ├── results/
│   └── utils/
│       └── astra_recon.py
└── VXREGC/            # Geometry Calibration
    ├── main.py
    ├── data/
    │   ├── beads_2d.csv
    │   ├── beads_3d.csv
    │   └── results.csv
    └── utils/
        ├── cv_preprocess.py
        ├── loss_calculator.py
        └── simulator.py
```

## Features

### Raw Data Processing
- Support for various raw file formats
- Configurable endianness and data types
- Border cropping and preprocessing
- Beam hardening correction

### Reconstruction
- GPU-accelerated reconstruction via ASTRA
- Multiple filter options
- Memory-efficient streaming reconstruction
- Flexible geometry configurations

### Geometric Calibration
- Automated marker detection
- 9-parameter geometry calibration
- Export capabilities for calibration results
- Real-time visualization

### Visualization
- 3D volume rendering
- Oblique reslicing
- Interactive window/level adjustment
- Multiple view modes

## Usage

Each tool can be launched independently:

1. 3D Viewer:
```bash
python VX3D/main.py
```

2. Reconstruction:
```bash
python VXRE/main.py
```

3. Geometry Calibration:
```bash
python VXREGC/main.py
```

## Data Handling

### Supported Input Formats
- Raw binary files
- MetaImage (.mhd/.mha)
- NumPy arrays (.npz)
- Calibration files (JSON, CSV, TSV)

### Output Formats
- Reconstructed volumes (Raw, MHD)
- Calibration results (CSV)
- Geometric parameters (INI)
- Detection results (CSV)

## Contributing

When contributing to this project:
1. Follow the existing code style
2. Add appropriate documentation
3. Test thoroughly with various datasets
4. Update requirements if adding new dependencies