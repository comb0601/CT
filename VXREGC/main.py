from __future__ import annotations
import os, sys, io, csv, re, math, time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Callable
from scipy.optimize import minimize
from typing import Tuple

try:
    from scipy.optimize import least_squares
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import cv2
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# ---------------- PyQt6 ----------------
try:
    from PyQt6.QtCore import Qt, QThread, pyqtSignal, QEvent
    from PyQt6.QtGui import QFont, QAction, QColor, QPalette
    from PyQt6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QLabel, QComboBox, QDoubleSpinBox,
        QSlider, QPushButton, QFileDialog, QHBoxLayout, QVBoxLayout, QGroupBox,
        QFormLayout, QDockWidget, QTextEdit, QMessageBox, QSpinBox,
        QSplitter, QRadioButton, QButtonGroup, QScrollArea, QProgressBar,
        QFrame, QDialog, QDialogButtonBox, QCheckBox
    )
except ImportError:
    print("PyQt6 not found. Install with: pip install PyQt6")
    sys.exit(1)

# ---------------- skimage (optional for LoG) ----------------
try:
    from skimage.feature import blob_log
except ImportError:
    blob_log = None

# ---------------- Utilities & INI Parsing ----------------

def parse_bool(v: str) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes", "y")

def parse_ini(path: str) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    sec = None
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#") or s.startswith(";"):
                continue
            if s.startswith("[") and s.endswith("]"):
                sec = s[1:-1].strip()
                out.setdefault(sec, {}); continue
            if "=" in s and sec is not None:
                k, v = s.split("=", 1)
                out[sec][k.strip()] = v.strip().strip('"').strip("'")
    return out

def _norm_key(k: str) -> str:
    return k.strip().lower().replace("-", "_")

def normalize_ini(ini: Dict[str, Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, Dict[str, str]]] = {}
    for sec, kv in ini.items():
        secn = _norm_key(sec)
        out[secn] = {_norm_key(k): v for k, v in kv.items()}
    return out

# Natural sort
_num_re = re.compile(r"(\d+)")
def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in _num_re.split(s)]

# ---------------- Data Classes ----------------

@dataclass
class ProjectionSpec:
    count: int
    path_fmt: str
    path_index_init: int
    width: int
    height: int
    pixel_type: str
    endianness: str
    layout_major: str
    row_reversed: bool
    col_reversed: bool

@dataclass
class BaseGeometry:
    rotating: str
    pixel_pitch_x: float
    pixel_pitch_y: float
    initial_angle: float
    angular_range: float
    sod: float
    sdd: float
    detector_offset_x: float
    detector_offset_y: float

@dataclass
class ExtendedPerFrameCalibResult:
    """Stores 9 parameters per frame"""
    n_frames: int
    frame_indices: np.ndarray
    
    # 9 parameters (all arrays of length n_frames)
    sod: np.ndarray
    sdd: np.ndarray
    gantry_angle: np.ndarray
    inplane_angle: np.ndarray
    outofplane_angle: np.ndarray
    detector_offset_x: np.ndarray
    detector_offset_y: np.ndarray
    source_offset_x: np.ndarray
    source_offset_y: np.ndarray
    
    reproj_errors: np.ndarray
    
    # Statistics
    mean_sod: float = 0.0
    std_sod: float = 0.0
    mean_sdd: float = 0.0
    std_sdd: float = 0.0
    mean_error: float = 0.0
    max_error: float = 0.0
    mean_inplane: float = 0.0
    std_inplane: float = 0.0
    mean_outofplane: float = 0.0
    std_outofplane: float = 0.0
    mean_src_offset_x: float = 0.0
    std_src_offset_x: float = 0.0
    mean_src_offset_y: float = 0.0
    std_src_offset_y: float = 0.0
    
    rotation_dir: str = "ccw"
    angular_range: float = 360.0
    
    def compute_statistics(self):
        self.mean_sod = float(np.mean(self.sod))
        self.std_sod = float(np.std(self.sod))
        self.mean_sdd = float(np.mean(self.sdd))
        self.std_sdd = float(np.std(self.sdd))
        self.mean_inplane = float(np.mean(self.inplane_angle))
        self.std_inplane = float(np.std(self.inplane_angle))
        self.mean_outofplane = float(np.mean(self.outofplane_angle))
        self.std_outofplane = float(np.std(self.outofplane_angle))
        self.mean_src_offset_x = float(np.mean(self.source_offset_x))
        self.std_src_offset_x = float(np.std(self.source_offset_x))
        self.mean_src_offset_y = float(np.mean(self.source_offset_y))
        self.std_src_offset_y = float(np.std(self.source_offset_y))
        self.mean_error = float(np.mean(self.reproj_errors))
        self.max_error = float(np.max(self.reproj_errors))
# ---------------- RAW Stack Reader ----------------

class RawStack:
    def __init__(self, root_dir: str, spec: ProjectionSpec):
        self.root_dir = root_dir
        self.spec = spec
        self._cache: Dict[int, np.ndarray] = {}

    def _dtype(self):
        ty = self.spec.pixel_type.lower()
        end = "<" if str(self.spec.endianness).lower() == "little" else ">"
        mapping = {"sint8": np.int8, "uint8": np.uint8, "sint16": np.int16,
                   "uint16": np.uint16, "sint32": np.int32, "uint32": np.uint32,
                   "real32": np.float32}
        base = mapping.get(ty, np.uint16)
        if base in (np.int8, np.uint8): return base
        return np.dtype(end + np.dtype(base).str[1:])

    def filename(self, idx: int) -> str:
        n = self.spec.path_index_init + idx
        fmt = self.spec.path_fmt
        try:
            sub = fmt.format(n)
        except Exception:
            sub = (fmt.replace("%04d", f"{n:04d}").replace("{:04d}", f"{n:04d}").replace("{}", str(n)))
        sub = sub.replace("\\", os.sep).replace("/", os.sep)
        return os.path.normpath(os.path.join(self.root_dir, sub))

    def read(self, idx: int) -> np.ndarray:
        if idx in self._cache: return self._cache[idx]
        w, h = self.spec.width, self.spec.height
        path = self.filename(idx)
        if not os.path.exists(path): raise FileNotFoundError(path)
        dt = self._dtype()
        arr = np.fromfile(path, dtype=dt)
        if arr.size < w * h:
            raise ValueError(f"Size mismatch: {path}")
        arr = arr[:w * h]
        if str(self.spec.layout_major).lower() == "row": img = arr.reshape(h, w)
        else: img = arr.reshape(w, h).T
        if self.spec.row_reversed: img = img[::-1, :]
        if self.spec.col_reversed: img = img[:, ::-1]
        self._cache[idx] = img
        return img

class RawListStack(RawStack):
    def __init__(self, file_paths: List[str], spec: ProjectionSpec):
        self.files = sorted([os.path.abspath(p) for p in file_paths], key=_natural_key)
        root_dir = os.path.commonpath(self.files) if self.files else os.getcwd()
        spec = ProjectionSpec(
            count=len(self.files),
            path_fmt=os.path.basename(self.files[0]) if self.files else "{:04d}.raw",
            path_index_init=0,
            width=spec.width,
            height=spec.height,
            pixel_type=spec.pixel_type,
            endianness=spec.endianness,
            layout_major=spec.layout_major,
            row_reversed=spec.row_reversed,
            col_reversed=spec.col_reversed,
        )
        super().__init__(root_dir, spec)
    def filename(self, idx: int) -> str:
        return self.files[idx]

# ---------------- Optional LoG Detector ----------------

class BallDetector:
    def __init__(self): self.last_sigma = 2.0
    def detect(self, img: np.ndarray, feature_size_px: float, threshold_val: int) -> np.ndarray:
        im = img.astype(np.float32)
        im = (im - im.min()) / max(1e-8, im.max() - im.min())
        if blob_log is not None:
            pct = float(np.clip(threshold_val, 1, 100))
            thresh = float(np.percentile(im, 100.0 - pct))
            min_sigma = max(0.5, feature_size_px / 6.0)
            max_sigma = max(min_sigma + 0.1, feature_size_px / 2.0)
            blobs = blob_log(im, min_sigma=min_sigma, max_sigma=max_sigma,
                             num_sigma=8, threshold=thresh, overlap=0.5)
            if blobs.size:
                pts = blobs[:, :2][:, ::-1]; self.last_sigma = float(np.mean(blobs[:, 2]))
            else: pts = np.zeros((0, 2), float)
        else:
            thr = np.percentile(im, 100 - threshold_val)
            ys, xs = np.where(im >= thr)
            pts = np.stack([xs, ys], axis=1)
            if pts.shape[0] > 2000: pts = pts[::int(pts.shape[0] / 2000) + 1]
        return pts

# ---------------- Calibration (lightweight fallback) ----------------

class CalibrationResult:
    def __init__(self):
        self.rotation_dir = "CCW"; self.angular_range = 0.0
        self.mean_sod = 0.0; self.mean_sdd = 0.0
        self.detector_off_x = 0.0; self.detector_off_y = 0.0
        self.system_roll_deg = 0.0    # NEW
        self.detector_roll_deg = 0.0  # NEW
        self.calib_loss = 0.0; self.uncalib_curve = None; self.calib_curve = None




import torch
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

class ExtendedPerFrameOptimizer:
    """Optimizes 9 parameters per frame using batched PyTorch optimization"""
    
    def __init__(self, pts_3d, detections_2d, base_geometry, n_workers=4, verbose=False, 
                n_iter=100, lr=0.01, use_scheduler=True):
        self.pts_3d = torch.tensor(pts_3d, dtype=torch.float32) if not isinstance(pts_3d, torch.Tensor) else pts_3d
        self.detections_2d = detections_2d
        self.base_geom = base_geometry
        self.n_workers = n_workers
        self.n_frames = len(detections_2d)
        self.verbose = verbose
        self.n_iter = n_iter
        self.lr = lr
        self.use_scheduler = use_scheduler
        
        # Prepare batched 2D detections (no masking needed!)
        self.batched_detections = self._prepare_batched_detections()
        
        # Initialize parameters for all frames [n_frames, 9]
        self.params = self._initialize_params()
        self.optimizer = torch.optim.Adam([self.params], lr=self.lr)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=3000, gamma=0.5) if use_scheduler else None
        self.losses = []
        self.iter = 300
        
        # Cache pixel pitches
        self.px_u = self.base_geom.get('pixel_pitch_x', 0.095)  # mm/pixel
        self.px_v = self.base_geom.get('pixel_pitch_y', 0.095)  # mm/pixel
        
        # Cache detector dimensions
        self.detector_width = self.base_geom.get('detector_width', 2500)   # pixels
        self.detector_height = self.base_geom.get('detector_height', 1200)  # pixels

    def _prepare_batched_detections(self):
        """Convert detections into batched tensor [n_frames, n_points, 2]"""
        # All frames have same number of detections - just stack!
        batched = torch.stack([
            torch.tensor(dets, dtype=torch.float32) 
            for dets in self.detections_2d
        ])  # [n_frames, n_points, 2]
        
        return batched
    
    def _initialize_params(self):
        """
        Initialize calibration parameters for all frames
        
        Returns:
            params: [n_frames, 9] tensor
                [:, 0] = SOD
                [:, 1] = SDD
                [:, 2] = Gantry Angle
                [:, 3] = InPlane Angle
                [:, 4] = OutOfPlane Angle
                [:, 5] = Detector Offset X
                [:, 6] = Detector Offset Y
                [:, 7] = Source Offset X
                [:, 8] = Source Offset Y
        """
        # 벡터화된 각도 계산
        angle_step = self.base_geom['angular_range'] / max(1, self.n_frames - 1)
        angles = self.base_geom['initial_angle'] + torch.arange(self.n_frames, dtype=torch.float32) * angle_step
        
        # 파라미터 텐서 초기화
        params = torch.zeros((self.n_frames, 9), dtype=torch.float32)
        params[:, 0] = self.base_geom['sod']                              # SOD
        params[:, 1] = self.base_geom['sdd']                              # SDD
        params[:, 2] = angles                                              # Gantry Angle
        params[:, 3] = 0.1                                                 # InPlane Angle
        params[:, 4] = 0.1                                                 # OutOfPlane Angle
        params[:, 5] = self.base_geom.get('detector_offset_x', 0.0)      # Detector Offset X
        params[:, 6] = self.base_geom.get('detector_offset_y', 0.0)      # Detector Offset Y
        params[:, 7] = 0.0                                                 # Source Offset X
        params[:, 8] = 0.0                                                 # Source Offset Y
        
        # Requires grad for optimization
        params.requires_grad = True
        
        return params
    
    def loss_batched(self, params, pts_3d, batched_detections):
        """Compute reprojection error for ALL frames in parallel (batched)"""
        
        # Extract all parameters at once [n_frames, 9]
        sod = params[:, 0]
        sdd = params[:, 1]
        gantry_angle = params[:, 2]
        inplane_angle = params[:, 3]
        outofplane_angle = params[:, 4]
        det_offset_x = params[:, 5]
        det_offset_y = params[:, 6]
        src_offset_x = params[:, 7]
        src_offset_y = params[:, 8]
        
        # Project 3D points for ALL frames at once
        # Output: [n_frames, n_points, 2]
        projected = self._project_batched(
            pts_3d, sod, sdd, gantry_angle, inplane_angle, outofplane_angle,
            det_offset_x, det_offset_y, src_offset_x, src_offset_y
        )
        
        # Compute pairwise distances for all frames at once
        # projected: [n_frames, n_points, 2]
        # batched_detections: [n_frames, n_points, 2]
        
        # Simple L2 distance (since correspondence is known)
        dists = torch.norm(projected - batched_detections, dim=2)  # [n_frames, n_points]
        
        # Mean error across all frames and points
        return torch.mean(dists)
    


    def _project_batched(self, pts_3d, sod, sdd, gantry_angle, inplane_angle, 
                        outofplane_angle, det_offset_x, det_offset_y, 
                        src_offset_x, src_offset_y):
        """
        Correct Cone Beam projection with 3D detector rotations
        """
        n_frames = len(sod)
        n_points = len(pts_3d)
        
        # Convert angles
        gantry_rad = gantry_angle * np.pi / 180.0
        inplane_rad = inplane_angle * np.pi / 180.0
        outofplane_rad = outofplane_angle * np.pi / 180.0
        
        cos_g = torch.cos(gantry_rad)
        sin_g = torch.sin(gantry_rad)
        cos_i = torch.cos(inplane_rad)
        sin_i = torch.sin(inplane_rad)
        cos_o = torch.cos(outofplane_rad)
        sin_o = torch.sin(outofplane_rad)
        
        # Expand points [n_frames, n_points]
        x = pts_3d[:, 0].unsqueeze(0).expand(n_frames, -1)
        y = pts_3d[:, 1].unsqueeze(0).expand(n_frames, -1)
        z = pts_3d[:, 2].unsqueeze(0).expand(n_frames, -1)
        
        # Expand parameters [n_frames, 1]
        cos_g = cos_g.unsqueeze(1)
        sin_g = sin_g.unsqueeze(1)
        cos_i = cos_i.unsqueeze(1)
        sin_i = sin_i.unsqueeze(1)
        cos_o = cos_o.unsqueeze(1)
        sin_o = sin_o.unsqueeze(1)
        
        sod_exp = sod.unsqueeze(1)
        sdd_exp = sdd.unsqueeze(1)
        det_offset_x_exp = det_offset_x.unsqueeze(1)
        det_offset_y_exp = det_offset_y.unsqueeze(1)
        src_offset_x_exp = src_offset_x.unsqueeze(1)
        src_offset_y_exp = src_offset_y.unsqueeze(1)
        
        # ============================================================
        # Step 1: Apply source offset (3D, mm)
        # ============================================================
        x_shifted = x - src_offset_x_exp
        y_shifted = y - src_offset_y_exp
        z_shifted = z
        
        # ============================================================
        # Step 2: Gantry rotation (3D, Y-axis)
        # ============================================================
        x_r = x_shifted * cos_g - z_shifted * sin_g
        z_r = x_shifted * sin_g + z_shifted * cos_g
        y_r = y_shifted
        
        # ============================================================
        # Step 3: Apply detector rotations to define detector plane
        # ============================================================
        # Detector의 3D 방향 벡터 정의
        # 기본: U = [1,0,0], V = [0,1,0], Normal = [0,0,1]
        
        # InPlane rotation (Z-axis) - U, V 함께 회전
        u_dir_x_after_i = cos_i
        u_dir_y_after_i = sin_i
        u_dir_z_after_i = torch.zeros_like(cos_i)
        
        v_dir_x_after_i = -sin_i
        v_dir_y_after_i = cos_i
        v_dir_z_after_i = torch.zeros_like(cos_i)
        
        # OutOfPlane rotation (X-axis) - V만 기울어짐
        u_dir_x = u_dir_x_after_i
        u_dir_y = u_dir_y_after_i * cos_o
        u_dir_z = u_dir_y_after_i * sin_o
        
        v_dir_x = v_dir_x_after_i
        v_dir_y = v_dir_y_after_i * cos_o - v_dir_z_after_i * sin_o
        v_dir_z = v_dir_y_after_i * sin_o + v_dir_z_after_i * cos_o
        
        # Normal vector (cross product of U x V)
        normal_x = u_dir_y * v_dir_z - u_dir_z * v_dir_y
        normal_y = u_dir_z * v_dir_x - u_dir_x * v_dir_z
        normal_z = u_dir_x * v_dir_y - u_dir_y * v_dir_x
        
        # ============================================================
        # Step 4: Cone beam projection onto rotated detector plane
        # ============================================================
        # Source position
        src_x = torch.zeros_like(sod_exp)
        src_y = torch.zeros_like(sod_exp)
        src_z = -sod_exp
        
        # Detector center position
        det_center_x = torch.zeros_like(sod_exp)
        det_center_y = torch.zeros_like(sod_exp)
        det_center_z = sdd_exp - sod_exp
        
        # Ray from source to point
        ray_dir_x = x_r - src_x
        ray_dir_y = y_r - src_y
        ray_dir_z = z_r - src_z
        
        # Find intersection with detector plane
        # Plane equation: normal · (P - det_center) = 0
        # Ray: P = source + t * ray_dir
        # Solve: normal · (source + t * ray_dir - det_center) = 0
        
        numerator = (normal_x * (det_center_x - src_x) +
                    normal_y * (det_center_y - src_y) +
                    normal_z * (det_center_z - src_z))
        
        denominator = (normal_x * ray_dir_x +
                    normal_y * ray_dir_y +
                    normal_z * ray_dir_z)
        
        t = numerator / denominator
        
        # Intersection point
        intersect_x = src_x + t * ray_dir_x
        intersect_y = src_y + t * ray_dir_y
        intersect_z = src_z + t * ray_dir_z
        
        # Vector from detector center to intersection
        delta_x = intersect_x - det_center_x
        delta_y = intersect_y - det_center_y
        delta_z = intersect_z - det_center_z
        
        # Project onto U and V directions (3D dot products)
        u_mm = delta_x * u_dir_x + delta_y * u_dir_y + delta_z * u_dir_z
        v_mm = delta_x * v_dir_x + delta_y * v_dir_y + delta_z * v_dir_z
        
        # ============================================================
        # Step 5: Convert to pixel coordinates
        # ============================================================
        u_px = u_mm / self.px_u + self.detector_width / 2 + det_offset_x_exp
        v_px = -v_mm / self.px_v + self.detector_height / 2 + det_offset_y_exp
        
        # Stack to output
        projected = torch.stack([u_px, v_px], dim=2)
        
        return projected



    def run(self, progress_callback=None):
        """Run batched optimization for all frames"""
        self.iter = 0
        
        for i in range(self.n_iter):
            self.optimizer.zero_grad()
            
            # Single batched loss computation for ALL frames
            total_loss = self.loss_batched(
                self.params, 
                self.pts_3d, 
                self.batched_detections
            )
            
            total_loss.backward()
            
            # Apply gradient clipping for stability
            torch.nn.utils.clip_grad_norm_([self.params], max_norm=1.0)
            
            self.optimizer.step()
            
            # Apply constraints after optimization step
            self._apply_constraints()
            
            if self.scheduler:
                self.scheduler.step()
            
            self.losses.append(total_loss.item())
            
            if self.verbose and (i + 1) % 10 == 0:
                print(f"Iteration {i+1}/{self.n_iter}, Loss: {total_loss.item():.6f}")
            
            if progress_callback:
                progress_callback(i + 1, self.n_iter)
            
            self.iter += 1
    
    def _apply_constraints(self):
        """Apply physical constraints to parameters after optimization step"""
        with torch.no_grad():
            for frame_idx in range(self.n_frames):
                angle_guess = self.base_geom['initial_angle'] + \
                             (frame_idx / max(1, self.n_frames - 1)) * self.base_geom['angular_range']
                
                # SOD: ±10%
                sod_base = self.base_geom['sod']
                self.params[frame_idx, 0].clamp_(sod_base * 0.9, sod_base * 1.1)
                
                # SDD: ±10%
                sdd_base = self.base_geom['sdd']
                self.params[frame_idx, 1].clamp_(sdd_base * 0.9, sdd_base * 1.1)
                
                # Gantry Angle: ±2°
                self.params[frame_idx, 2].clamp_(angle_guess - 2.0, angle_guess + 2.0)
                
                # InPlane Angle: ±2°
                self.params[frame_idx, 3].clamp_(-2.0, 2.0)
                
                # OutOfPlane Angle: ±2°
                self.params[frame_idx, 4].clamp_(-2.0, 2.0)
                
                # Detector Offsets: ±100 pixels
                det_off_x_base = self.base_geom.get('detector_offset_x', 0.0)
                det_off_y_base = self.base_geom.get('detector_offset_y', 0.0)
                self.params[frame_idx, 5].clamp_(det_off_x_base - 100, det_off_x_base + 100)
                self.params[frame_idx, 6].clamp_(det_off_y_base - 100, det_off_y_base + 100)
                
                # Source Offsets: ±10mm
                self.params[frame_idx, 7].clamp_(-10.0, 10.0)
                self.params[frame_idx, 8].clamp_(-10.0, 10.0)
    
    def save_params(self, output_path):
        """Save calibration results to file"""
        params_np = self.params.detach().numpy()
        
        # Create result dictionary
        result = ExtendedPerFrameCalibResult(
            n_frames=self.n_frames,
            frame_indices=np.arange(self.n_frames, dtype=np.int32),
            sod=params_np[:, 0].astype(np.float32),
            sdd=params_np[:, 1].astype(np.float32),
            gantry_angle=params_np[:, 2].astype(np.float32),
            inplane_angle=params_np[:, 3].astype(np.float32),
            outofplane_angle=params_np[:, 4].astype(np.float32),
            detector_offset_x=params_np[:, 5].astype(np.float32),
            detector_offset_y=params_np[:, 6].astype(np.float32),
            source_offset_x=params_np[:, 7].astype(np.float32),
            source_offset_y=params_np[:, 8].astype(np.float32),
            reproj_errors=np.array([self.losses[-1]] * self.n_frames, dtype=np.float32),
            rotation_dir="ccw" if self.base_geom['angular_range'] >= 0 else "cw",
            angular_range=self.base_geom['angular_range']
        )
        
        result.compute_statistics()
        
        # Save to file
        import os
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        np.save(output_path, params_np)
        print(f"Saved calibration results to {output_path}")
        
        return result
    
    def optimize_all_frames(self, use_parallel=False, progress_callback=None):
        """Main entry point - runs batched PyTorch optimization"""
        print(f"Running batched PyTorch optimization for {self.n_frames} frames...")
        self.run(progress_callback=progress_callback)
        return self.save_params("calibration_results.npy")

def project_3d_to_2d(x, y, z, angle_rad, calib):
    """Rotate about Z by system_roll, then about Y by angle_rad, pinhole project, apply detector-roll in-plane."""
    # system roll (about Z)
    sr = math.radians(float(calib.get("system_roll_deg", 0.0)))
    c_sr, s_sr = math.cos(sr), math.sin(sr)
    xs = x * c_sr - y * s_sr
    ys = x * s_sr + y * c_sr
    zs = z

    # gantry yaw (about Y)
    ca = math.cos(angle_rad); sa = math.sin(angle_rad)
    xr = xs * ca - zs * sa
    zr = xs * sa + zs * ca
    yr = ys

    # pinhole
    SOD = float(calib["mean_SOD"]); SDD = float(calib["mean_SDD"])
    dz = zr + SOD
    if dz <= 1e-9:
        return float("nan"), float("nan")
    t = SDD / dz
    u_mm = xr * t
    v_mm = yr * t

    # mm→px (origin at detector center)
    ppx = float(calib["pixel_pitch_x"]); ppy = float(calib["pixel_pitch_y"])
    u_rel = u_mm / ppx
    v_rel = -v_mm / ppy

    # detector roll (in-plane)
    dr = math.radians(float(calib.get("detector_roll_deg", 0.0)))
    c_dr, s_dr = math.cos(dr), math.sin(dr)
    u_rel2 = c_dr * u_rel - s_dr * v_rel
    v_rel2 = s_dr * u_rel + c_dr * v_rel

    # translate to pixel coordinates (center + offsets)
    cx = float(calib["detector_width"])  * 0.5 + float(calib["mean_detector_offsetX"])
    cy = float(calib["detector_height"]) * 0.5 + float(calib["mean_detector_offsetY"])
    return u_rel2 + cx, v_rel2 + cy

def project_points_yaw_batch(points_xyz_mm, angles_rad, calib):

    P = np.asarray(points_xyz_mm, dtype=np.float64)    # [K,3]
    angles_rad = np.asarray(angles_rad, dtype=np.float64)  # [T]
    T = angles_rad.shape[0]; K = P.shape[0]

    # system roll (about Z) on 3D points
    sr = np.radians(float(calib.get("system_roll_deg", 0.0)))
    c_sr, s_sr = np.cos(sr), np.sin(sr)
    x0 = c_sr * P[:,0] - s_sr * P[:,1]
    y0 = s_sr * P[:,0] + c_sr * P[:,1]
    z0 = P[:,2]

    x = x0[None, :]            # [1,K]
    y = y0[None, :]
    z = z0[None, :]
    ang = angles_rad[:, None]  # [T,1]
    ca, sa = np.cos(ang), np.sin(ang)

    # yaw (about Y)
    xr = x * ca - z * sa
    zr = x * sa + z * ca
    yr = np.broadcast_to(y, xr.shape)

    # pinhole
    SOD = float(calib["mean_SOD"]); SDD = float(calib["mean_SDD"])
    dz = zr + SOD
    t = np.where(dz > 1e-9, SDD / dz, np.nan)

    u_mm = xr * t
    v_mm = yr * t

    # mm→px (origin at detector center)
    ppx = float(calib["pixel_pitch_x"]); ppy = float(calib["pixel_pitch_y"])
    u_rel = u_mm / ppx
    v_rel = -v_mm / ppy

    # detector roll (in-plane)
    dr = np.radians(float(calib.get("detector_roll_deg", 0.0)))
    c_dr, s_dr = np.cos(dr), np.sin(dr)
    u_rel2 = c_dr * u_rel - s_dr * v_rel
    v_rel2 = s_dr * u_rel + c_dr * v_rel

    # translate to pixel coordinates
    cx = float(calib["detector_width"])  * 0.5 + float(calib["mean_detector_offsetX"])
    cy = float(calib["detector_height"]) * 0.5 + float(calib["mean_detector_offsetY"])
    out = np.empty((T, K, 2), dtype=np.float32)
    out[..., 0] = u_rel2 + cx
    out[..., 1] = v_rel2 + cy
    return out



# ---------------- Matplotlib Canvases ----------------

class ImageCanvas(FigureCanvas):
    def __init__(self):
        fig = Figure(figsize=(8, 6), facecolor='#1e1e1e')
        super().__init__(fig)
        self.setStyleSheet("background-color: #1e1e1e;")
        self.ax = fig.add_subplot(111)
        self.ax.set_facecolor('#1e1e1e'); self.ax.set_axis_off()
        fig.tight_layout()
    def show_image(self, img: np.ndarray, pts: Optional[np.ndarray] = None):
        self.ax.clear(); self.ax.set_axis_off(); self.ax.set_facecolor('#1e1e1e')
        if img is not None: self.ax.imshow(img, cmap="gray", interpolation="nearest", aspect='equal')
        if pts is not None and pts.size:
            self.ax.scatter(pts[:,0], pts[:,1], s=30, marker="o", edgecolors="lime",
                            facecolors="none", linewidths=1.5)
            for x,y in pts:
                size=5; self.ax.plot([x-size,x+size],[y,y],'lime',linewidth=1); self.ax.plot([x,x],[y-size,y+size],'lime',linewidth=1)
        self.figure.tight_layout(pad=0); self.draw_idle()

class TrackingCanvas(FigureCanvas):
    def __init__(self):
        fig = Figure(figsize=(8, 3.6), facecolor='#202124')
        super().__init__(fig)
        self.ax = fig.add_subplot(111)
        self._style_axes()
    def _style_axes(self):
        ax = self.ax
        ax.set_facecolor('#262a2f')
        ax.grid(True, which='major', linewidth=0.7, color='#7f8a99', alpha=0.25)
        ax.set_axisbelow(True)
        for spine in ('top','right'): ax.spines[spine].set_visible(False)
        ax.spines['left'].set_color('#cfd8dc'); ax.spines['bottom'].set_color('#cfd8dc')
        ax.tick_params(colors='#e0e0e0', labelsize=9)
        ax.xaxis.label.set_color('#e0e0e0'); ax.yaxis.label.set_color('#e0e0e0')
        ax.set_xlabel("Projection index"); ax.set_ylabel("x position (px)")
        ax.margins(x=0.02, y=0.05)
    def show_x_tracks_by_frame(self, tracks_fit: np.ndarray):
        ax = self.ax; ax.clear(); self._style_axes()
        if tracks_fit is None or tracks_fit.size == 0:
            self.figure.tight_layout(); self.draw_idle(); return
        T, K, _ = tracks_fit.shape; xs = np.arange(T)
        handles, labels = [], []
        for k in range(K):
            y = tracks_fit[:, k, 0]; (line,) = ax.plot(xs, y, linewidth=2.0, alpha=0.95, antialiased=True)
            handles.append(line); labels.append(f"Ball {k+1}")
        ax.legend(handles, labels, fontsize=8, frameon=True, loc="center", ncol=2, framealpha=0.9)
        self.figure.tight_layout(); self.draw_idle()

# ---------------- Workers ----------------

class DetectAllWorker(QThread):
    progress = pyqtSignal(int, int); finished = pyqtSignal(int, int); message = pyqtSignal(str)
    def __init__(self, stack: RawStack, detector: BallDetector, feature_size_px: float, threshold_val: int):
        super().__init__(); self.stack=stack; self.detector=detector
        self.feature_size_px=feature_size_px; self.threshold_val=threshold_val
        self.stop_flag=False; self.detections: List[np.ndarray]=[]
    def run(self):
        ok=0; total=self.stack.spec.count
        for i in range(total):
            if self.stop_flag: break
            try:
                img=self.stack.read(i)
                pts=self.detector.detect(img,self.feature_size_px,self.threshold_val)
                self.detections.append(pts); cnt=int(pts.shape[0])
                if cnt!=10: self.message.emit(f"Projection #{i+1}: {cnt} ball(s) detected")
                self.progress.emit(i,cnt); ok+=1
            except Exception as e:
                self.message.emit(f"[LoG] Error in frame {i+1}: {e}"); self.detections.append(np.array([]))
        self.finished.emit(ok,total)

class BeadsDetectAllCVWorker(QThread):
    progress = pyqtSignal(int, int); frame_done = pyqtSignal(int, object)
    finished = pyqtSignal(int, int); message = pyqtSignal(str)
    def __init__(self, stack: RawStack, detect_fn: Callable[[np.ndarray], np.ndarray]):
        super().__init__(); self.stack=stack; self.detect_fn=detect_fn
        self.stop_flag=False; self.detections: List[np.ndarray]=[]
    @staticmethod
    def _to_uint8(img: np.ndarray) -> np.ndarray:
        if img.dtype==np.uint8: return img
        im=img.astype(np.float32); mn,mx=float(np.min(im)),float(np.max(im))
        if mx<=mn: return np.zeros_like(im,dtype=np.uint8)
        im=(im-mn)/(mx-mn); return (im*255.0+0.5).astype(np.uint8)
    def run(self):
        ok=0; total=self.stack.spec.count
        for i in range(total):
            if self.stop_flag: break
            try:
                img=self.stack.read(i); img8=self._to_uint8(img)
                pts=self.detect_fn(img8)
                self.detections.append(pts); cnt=int(pts.shape[0])
                if cnt!=10: self.message.emit(f"Projection #{i+1}: {cnt} ball(s) detected")
                self.progress.emit(i,cnt); self.frame_done.emit(i,pts); ok+=1
            except Exception as e:
                self.message.emit(f"[CV] Error in frame {i+1}: {e}")
                self.detections.append(np.array([])); self.progress.emit(i,0); self.frame_done.emit(i,np.array([]))
        self.finished.emit(ok,total)

# ---------------- CV detection ----------------

def beads_cv_detect(
    img8: np.ndarray,
    alpha: float = 2.2, beta: float = 50,
    blur_k: int = 151, open_k: int = 3,
    min_area: int = 5, y_cutoff: Optional[int] = None,
    feature_size_px: Optional[int] = None, otsu_bias: int = 0,
) -> np.ndarray:
    if not hasattr(beads_cv_detect, "_call_idx"): beads_cv_detect._call_idx = 0
    call_idx = beads_cv_detect._call_idx; beads_cv_detect._call_idx += 1
    img_exp = cv2.convertScaleAbs(img8, alpha=alpha, beta=beta)
    bg = cv2.GaussianBlur(img_exp, (blur_k, blur_k), 0)
    residual_sub = cv2.subtract(bg, img_exp)
    residual_norm = cv2.normalize(residual_sub, None, 0, 255, cv2.NORM_MINMAX)
    residual_eq = cv2.equalizeHist(residual_norm)
    otsu_t, _ = cv2.threshold(residual_eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t_adj = int(np.clip(int(otsu_t) + int(otsu_bias), 0, 255))
    _, binary_raw = cv2.threshold(residual_eq, t_adj, 255, cv2.THRESH_BINARY)
    binary_inv = cv2.bitwise_not(binary_raw)
    if feature_size_px is not None and feature_size_px > 0:
        open_k = max(3, int(round(feature_size_px / 4.0)));  open_k += (open_k % 2 == 0)
        est_r = 0.35 * (feature_size_px / 2.0);  min_area = max(min_area, int(np.pi * est_r * est_r))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    opened = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, kernel, iterations=1)
    detect_img = cv2.bitwise_not(opened)
    contours, _ = cv2.findContours(detect_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centers: List[Tuple[int,int]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area: continue
        M = cv2.moments(cnt)
        if M["m00"] == 0: continue
        cx = int(M["m10"]/M["m00"]); cy = int(M["m01"]/M["m00"])
        if y_cutoff is not None and cy >= int(y_cutoff): continue
        centers.append((cx, cy))
    overlay = cv2.cvtColor(opened, cv2.COLOR_GRAY2BGR)
    for (cx, cy) in centers: cv2.circle(overlay,(cx,cy),5,(0,255,255),1)
    return np.array(centers, dtype=np.float32) if centers else np.zeros((0,2), np.float32)

# ---------------- Tracking: periodic + 10-frames no-correction ----------------

def _design_mat(theta_rad: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones_like(theta_rad), np.sin(theta_rad), np.cos(theta_rad)])

def _robust_sine_fit(theta_rad: np.ndarray, y: np.ndarray, mask: np.ndarray, iters: int = 2):
    A = _design_mat(theta_rad); m = mask.copy()
    if not np.any(m):
        return np.array([np.nan, np.nan, np.nan], np.float32), np.full_like(y, np.nan, np.float32), m
    coef = np.linalg.lstsq(A[m], y[m], rcond=None)[0]
    for _ in range(iters):
        yhat = A @ coef; r = y - yhat; r_valid = r[m]
        if r_valid.size == 0: break
        mad = 1.4826 * np.median(np.abs(r_valid))
        thr = 3.5 * (mad if mad > 1e-6 else np.std(r_valid) + 1e-6)
        m = m & (np.abs(r) < thr)
        coef = np.linalg.lstsq(A[m], y[m], rcond=None)[0]
    yhat = A @ coef
    return coef.astype(np.float32), yhat.astype(np.float32), m

def track_periodic_xy_fix_missing_only(
    detections: List[np.ndarray],
    angles_deg: np.ndarray,
    expected: int = 10,
    swap12_seed: bool = True,
    reassign_iters: int = 2,
):
    T = len(detections)
    if T == 0:
        K = expected
        z = np.zeros((0, K, 2), np.float32)
        return z, z, z, {"used_K": K, "seed_frame": 0, "anomalies": 0, "filled": 0}, np.zeros((0,K), bool)

    counts = [d.shape[0] if isinstance(d,np.ndarray) else 0 for d in detections]
    vals = [c for c in counts if c>0]
    if vals:
        unique, cnts = np.unique(vals, return_counts=True)
        K = int(unique[np.argmax(cnts)]);  K = expected if expected in unique else K
    else:
        K = expected

    theta = np.deg2rad(angles_deg.astype(np.float32))
    meas = np.full((T, K, 2), np.nan, np.float32)

    r = 0 if counts and counts[0] > 0 else next((i for i,c in enumerate(counts) if c>0), 0)
    if counts[r] > 0:
        ref = detections[r]
        order = np.argsort(-ref[:,1]); ref_sorted = ref[order]
        m = min(K, ref_sorted.shape[0]); ranks=list(range(m))
        if swap12_seed and m>=2: ranks[0],ranks[1]=1,0
        for k in range(m): meas[r,k,:] = ref_sorted[ranks[k], :]

    def assign_nearest(prev_xy, curr_pts, gate=40.0):
        out = np.full((K,2), np.nan, np.float32)
        if curr_pts is None or curr_pts.size==0: return out
        used=set()
        for k in range(K):
            if np.any(np.isnan(prev_xy[k])): continue
            dif = curr_pts - prev_xy[k]; di = np.sqrt(np.sum(dif*dif, axis=1))
            j=int(np.argmin(di))
            if (j not in used) and (di[j] <= gate):
                out[k]=curr_pts[j]; used.add(j)
        return out

    for t in range(r+1, T):
        prev=meas[t-1]; pts=detections[t] if counts[t]>0 else None
        meas[t]=assign_nearest(prev, pts, 40.0)
    for t in range(r-1, -1, -1):
        nxt=meas[t+1]; pts=detections[t] if counts[t]>0 else None
        meas[t]=assign_nearest(nxt, pts, 40.0)

    for _ in range(reassign_iters):
        fit = np.full_like(meas, np.nan)
        for k in range(K):
            mx = np.isfinite(meas[:,k,0]); _, xhat, _ = _robust_sine_fit(theta, meas[:,k,0], mx, iters=2)
            my = np.isfinite(meas[:,k,1]); _, yhat, _ = _robust_sine_fit(theta, meas[:,k,1], my, iters=2)
            fit[:,k,0] = xhat; fit[:,k,1] = yhat

        resid=[]
        for t in range(T):
            pred = fit[t]
            for k in range(K):
                if np.all(np.isfinite(meas[t,k])) and np.all(np.isfinite(pred[k])):
                    resid.append(np.linalg.norm(meas[t,k]-pred[k]))
        if len(resid)==0: scale=10.0
        else:
            resid=np.asarray(resid); mad=1.4826*np.median(np.abs(resid-np.median(resid)))
            scale = float(max(6.0, 2.8*(mad if mad>1e-6 else np.std(resid)+1e-6)))

        new_meas = np.full_like(meas, np.nan)
        for t in range(T):
            pts = detections[t]
            if pts is None or pts.size==0: continue
            pred = fit[t]
            M = pts.shape[0]
            D = np.full((K, M), 1e9, np.float32)
            for k in range(K):
                if not np.all(np.isfinite(pred[k])): continue
                d = pts - pred[k]; D[k,:] = np.sqrt(np.sum(d*d,axis=1))
            used_cols=set()
            while True:
                i,j = divmod(np.argmin(D), M)
                dmin = D[i,j]
                if not np.isfinite(dmin) or dmin>scale: break
                if j not in used_cols and np.all(np.isnan(new_meas[t,i])):
                    new_meas[t,i]=pts[j]; used_cols.add(j)
                D[i,:]=1e9; D[:,j]=1e9
        meas = new_meas

    fit_final = np.full_like(meas, np.nan)
    for k in range(K):
        mx = np.isfinite(meas[:,k,0]); _, xhat, _ = _robust_sine_fit(theta, meas[:,k,0], mx, iters=2)
        my = np.isfinite(meas[:,k,1]); _, yhat, _ = _robust_sine_fit(theta, meas[:,k,1], my, iters=2)
        fit_final[:,k,0]=xhat; fit_final[:,k,1]=yhat

    for t in range(T):
        if counts[t] == expected and detections[t] is not None and detections[t].size > 0:
            pts = detections[t]; pred = fit_final[t]; M = pts.shape[0]
            if M == 0: continue
            D = np.full((K, M), np.inf, np.float32)
            for k in range(K):
                if np.all(np.isfinite(pred[k])):
                    d = pts - pred[k]; D[k,:] = np.sqrt(np.sum(d*d,axis=1))
            used_cols=set(); assigned = np.full((K,2), np.nan, np.float32)
            for _ in range(min(K, M)):
                i,j = divmod(np.argmin(D), M)
                if not np.isfinite(D[i,j]): break
                if j in used_cols: D[:,j]=np.inf; continue
                assigned[i]=pts[j]; used_cols.add(j); D[i,:]=np.inf; D[:,j]=np.inf
            meas[t] = assigned

    dist = np.linalg.norm(meas - fit_final, axis=2)
    valid = np.isfinite(dist)
    if np.any(valid):
        vals = dist[valid]
        mad = 1.4826*np.median(np.abs(vals-np.median(vals)))
        gate = float(max(6.0, 3.5*(mad if mad>1e-6 else np.std(vals)+1e-6)))
    else:
        gate = 12.0
    anomaly_mask = (dist > gate) & np.isfinite(dist)

    final = meas.copy()
    needs_fix = np.array([c != expected for c in counts], dtype=bool)
    needs_fix_TK = needs_fix[:, None]
    missing_mask_x = (~np.isfinite(final[:,:,0])) & np.isfinite(fit_final[:,:,0]) & needs_fix_TK
    missing_mask_y = (~np.isfinite(final[:,:,1])) & np.isfinite(fit_final[:,:,1]) & needs_fix_TK
    final[:,:,0][missing_mask_x] = fit_final[:,:,0][missing_mask_x]
    final[:,:,1][missing_mask_y] = fit_final[:,:,1][missing_mask_y]
    anomaly_replace_mask = anomaly_mask & needs_fix_TK
    final[:,:,0][anomaly_replace_mask] = fit_final[:,:,0][anomaly_replace_mask]
    final[:,:,1][anomaly_replace_mask] = fit_final[:,:,1][anomaly_replace_mask]

    info = {
        "used_K": K, "seed_frame": int(r),
        "anomalies": int(np.sum(anomaly_replace_mask)),
        "filled": int(np.sum(missing_mask_x) + np.sum(missing_mask_y)),
        "fixed_frames": int(np.sum(needs_fix))
    }
    return meas, fit_final, final, info, anomaly_mask

# ---------------- Raw Import Dialog ----------------

class RawImportDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Raw 파일 속성 지정")
        form = QFormLayout(self)

        self.sp_w = QSpinBox(); self.sp_w.setRange(16, 20000); self.sp_w.setValue(1920)
        self.sp_h = QSpinBox(); self.sp_h.setRange(16, 20000); self.sp_h.setValue(1536)
        self.cb_type = QComboBox(); self.cb_type.addItems(["uint8","sint8","uint16","sint16","uint32","sint32","real32"]); self.cb_type.setCurrentText("uint16")
        self.cb_endian = QComboBox(); self.cb_endian.addItems(["little","big"]); self.cb_endian.setCurrentText("little")
        self.cb_layout = QComboBox(); self.cb_layout.addItems(["row","col"]); self.cb_layout.setCurrentText("row")
        self.ck_row_rev = QCheckBox("Row reversed")
        self.ck_col_rev = QCheckBox("Col reversed")

        form.addRow("Width (px)", self.sp_w)
        form.addRow("Height (px)", self.sp_h)
        form.addRow("Pixel type", self.cb_type)
        form.addRow("Endianness", self.cb_endian)
        form.addRow("Layout major", self.cb_layout)
        form.addRow(self.ck_row_rev)
        form.addRow(self.ck_col_rev)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        form.addRow(btns)

    def to_spec(self) -> ProjectionSpec:
        return ProjectionSpec(
            count=0,
            path_fmt="{:04d}.raw",
            path_index_init=0,
            width=self.sp_w.value(),
            height=self.sp_h.value(),
            pixel_type=self.cb_type.currentText(),
            endianness=self.cb_endian.currentText(),
            layout_major=self.cb_layout.currentText(),
            row_reversed=self.ck_row_rev.isChecked(),
            col_reversed=self.ck_col_rev.isChecked(),
        )

# ---------------- CSV helpers (robust encodings / locale) ----------------

ENCODING_TRY_ORDER = [
    "utf-8-sig", "utf-16", "utf-16le", "utf-16be",
    "cp949", "euc-kr", "cp932", "shift_jis",
    "cp1252", "latin-1",
]

def _read_csv_text_any_encoding(path: str, max_bytes: int = 20_000_000) -> str:
    with open(path, "rb") as fb:
        data = fb.read(max_bytes + 1)
    if data[:2] == b"PK":
        raise ValueError("File looks like an Excel .xlsx (ZIP). Export as CSV, not XLSX.")
    for enc in ENCODING_TRY_ORDER:
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace")

_decimal_comma_re = re.compile(r"^\s*-?\d{1,3}(\.\d{3})*,\d+\s*$")
_thousand_sep_re = re.compile(r"(?<=\d)[\s,](?=\d{3}\b)")

def _to_float_locale(x: str) -> float:
    s = str(x).strip().replace("\u2212", "-")
    s = _thousand_sep_re.sub("", s)
    if ("," in s) and (s.count(".") <= 1):
        if _decimal_comma_re.match(s) or (s.count(",") == 1 and s.count(".") == 0):
            s = s.replace(",", ".")
    return float(s)

# ---------------- Main Window ----------------

class VXREGCMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VXRE GC"); self.setGeometry(100,100,1400,900)
        self.stack: Optional[RawStack] = None
        self.detector = BallDetector()
        self.detections: List[np.ndarray] = []
        self.detections_tracked: Optional[List[np.ndarray]] = None
        self.current_frame = 0
        self.calib_result: Optional[CalibrationResult] = None
        self.active_worker: Optional[QThread] = None
        self.cv_success10 = 0; self.cv_total_processed = 0
        self.log_success10 = 0; self.log_total_processed = 0

        # calibration data
        self.beads_3d: Optional[np.ndarray] = None          # [K,3] mm
        self.loaded_2d_tracks: Optional[np.ndarray] = None  # [T,K,2] px

        self.setup_menubar()
        self.setup_central_widget()
        self.setup_bottom_dock_split()
        self.setup_statusbar()
        self.setup_connections()
        self.log("Ready")

    # ----- UI wiring -----
    def equalize_bottom_split(self):
        if hasattr(self,"bottom_splitter") and self.bottom_splitter is not None:
            w=self.bottom_splitter.size().width()
            if w>0: self.bottom_splitter.setSizes([w//2, w-w//2])
    def eventFilter(self, obj, event):
        if obj is getattr(self,"bottom_splitter",None) and event.type()==QEvent.Type.Resize:
            self.equalize_bottom_split()
        return super().eventFilter(obj,event)
    def resizeEvent(self,e):
        super().resizeEvent(e); self.equalize_bottom_split()

    def setup_menubar(self):
        menubar = self.menuBar()
        a = QAction("Load Raw File(s)", self); a.triggered.connect(self.load_raw_files); menubar.addAction(a)
        a = QAction("Load Init File", self); a.triggered.connect(self.load_init_file); menubar.addAction(a)
        a = QAction("Export Geo Data", self); a.triggered.connect(self.export_9param_results); menubar.addAction(a)
        a = QAction("Run Calibration", self); a.triggered.connect(self.run_extended_per_frame_calibration); menubar.addAction(a)
        tools = menubar.addMenu("Tools")
        a = QAction("Detect All (LoG)", self); a.triggered.connect(self.detect_all_log); tools.addAction(a)
        a = QAction("Load 3D Beads CSV", self); a.triggered.connect(self.load_3d_beads_csv); menubar.addAction(a)
        a = QAction("Load 2D Beads CSV", self); a.triggered.connect(self.load_2d_beads_csv); menubar.addAction(a)

    def export_9param_results(self):
        """Export 9-parameter results"""
        if not hasattr(self, 'extended_result'):
            QMessageBox.warning(self, "No Data", "Run 9-param calibration first!")
            return
        
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export 9-Param Geometry", "", "CSV (*.csv);;NPZ (*.npz)"
        )
        
        if not filename:
            return
        
        r = self.extended_result
        
        if filename.endswith('.npz'):
            np.savez_compressed(filename, frame_indices=r.frame_indices,
                sod=r.sod, sdd=r.sdd, gantry_angle=r.gantry_angle,
                inplane_angle=r.inplane_angle, outofplane_angle=r.outofplane_angle,
                detector_offset_x=r.detector_offset_x, detector_offset_y=r.detector_offset_y,
                source_offset_x=r.source_offset_x, source_offset_y=r.source_offset_y,
                reproj_errors=r.reproj_errors)
        else:
            with open(filename, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Frame', 'SOD_mm', 'SDD_mm', 'GantryAngle_deg',
                            'InPlaneAngle_deg', 'OutOfPlaneAngle_deg',
                            'DetectorOffsetX_px', 'DetectorOffsetY_px',
                            'SourceOffsetX_mm', 'SourceOffsetY_mm', 'ReprojError_px'])
                for i in range(len(r.frame_indices)):
                    writer.writerow([r.frame_indices[i], r.sod[i], r.sdd[i],
                                r.gantry_angle[i], r.inplane_angle[i], r.outofplane_angle[i],
                                r.detector_offset_x[i], r.detector_offset_y[i],
                                r.source_offset_x[i], r.source_offset_y[i], r.reproj_errors[i]])
        
        self.log(f"Exported to {filename}")
        QMessageBox.information(self, "Success", f"Saved to:\n{filename}")

    def setup_central_widget(self):
        central = QWidget(); self.setCentralWidget(central)
        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.left_pane = LeftPane(); main_splitter.addWidget(self.left_pane)

        right_widget = QWidget(); right_layout = QVBoxLayout(); right_layout.setContentsMargins(0,0,0,0)
        self.image_canvas = ImageCanvas(); right_layout.addWidget(self.image_canvas, stretch=1)

        nav_widget = QWidget(); nav_layout = QHBoxLayout(); nav_layout.setContentsMargins(10,5,10,5)
        self.frame_slider = QSlider(Qt.Orientation.Horizontal); self.frame_slider.setMinimum(0); self.frame_slider.setMaximum(0); self.frame_slider.setValue(0)
        self.frame_slider.valueChanged.connect(self.on_frame_slider_change)
        self.frame_label = QLabel("Frame: 0 / 0")
        nav_layout.addWidget(QLabel("Navigate:")); nav_layout.addWidget(self.frame_slider, stretch=1); nav_layout.addWidget(self.frame_label)
        nav_widget.setLayout(nav_layout); right_layout.addWidget(nav_widget)

        right_widget.setLayout(right_layout); main_splitter.addWidget(right_widget)
        main_splitter.setSizes([320,1080])
        layout=QHBoxLayout(); layout.setContentsMargins(0,0,0,0); layout.addWidget(main_splitter)
        central.setLayout(layout)

    def setup_bottom_dock_split(self):
        dock = QDockWidget(self); dock.setTitleBarWidget(QWidget())
        dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        dock.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea)
        splitter = QSplitter(Qt.Orientation.Horizontal); self.bottom_splitter = splitter; splitter.installEventFilter(self)

        left = QWidget(); lyt=QVBoxLayout(); lyt.setContentsMargins(6,6,6,6)
        lyt.addWidget(QLabel("Output"))
        self.output_text = QTextEdit(); self.output_text.setReadOnly(True)
        lyt.addWidget(self.output_text,1); left.setLayout(lyt)

        right = QWidget(); ryt=QVBoxLayout(); ryt.setContentsMargins(6,6,6,6); ryt.addWidget(QLabel("Result"))
        self.result_box = QFrame()
        self.result_box.setFrameShape(QFrame.Shape.StyledPanel)
        self.result_box.setStyleSheet("QFrame{background-color:#2a2d32;border:1px solid #666;border-radius:6px;}")
        self.result_canvas = TrackingCanvas()
        box = QVBoxLayout(); box.setContentsMargins(8,8,8,8); box.addWidget(self.result_canvas,1)
        self.result_box.setLayout(box); ryt.addWidget(self.result_box,1); right.setLayout(ryt)

        splitter.addWidget(left); splitter.addWidget(right); splitter.setSizes([600,800])
        dock.setWidget(splitter); self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)

    def setup_statusbar(self):
        self.progress = QProgressBar(); self.progress.setTextVisible(True); self.progress.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress, 0)

    def setup_connections(self):
        self.left_pane.feature_slider.valueChanged.connect(self.on_feature_change)
        self.left_pane.sp_threshold.valueChanged.connect(self.on_threshold_change)
        self.left_pane.btn_cv_detect.clicked.connect(self.detect_beads_all_frames)
        self.left_pane.btn_stop.clicked.connect(self.stop_detection)

    # ----- Helpers -----
    def log(self, message: str): self.output_text.append(message)
    def _normalize_for_display(self, img: np.ndarray) -> np.ndarray:
        im=img.astype(np.float32); mn=float(im.min()); mx=float(im.max())
        return (im-mn)/(mx-mn) if mx>mn else np.zeros_like(im)
    def _render_frame_canvas_only(self, idx: int):
        if not self.stack or idx>=self.stack.spec.count: return
        try:
            img=self.stack.read(idx); img_norm=self._normalize_for_display(img)
            pts=None; src=self.detections_tracked if self.detections_tracked is not None else self.detections
            if idx < len(src) and isinstance(src[idx],np.ndarray) and src[idx].size>0: pts=src[idx]
            self.image_canvas.show_image(img_norm, pts)
        except Exception as e: self.log(f"Render error frame {idx}: {e}")

    # ----- INI / Stack -----
    def load_init_file(self):
        filename,_=QFileDialog.getOpenFileName(self,"Load Init File","","INI Files (*.ini);;Config Files (*.cfg);;All Files (*.*)")
        if not filename: return
        try:
            ini = normalize_ini(parse_ini(filename)); self.log(f"Loaded: {filename}")
            proj = ini.get("projection", {}) or ini.get("projection_spec", {}) or ini.get("projection")
            def g(d,*keys,default=None):
                if not d: return default
                for k in keys:
                    if k in d: return d[k]
                return default
            path_fmt = str(g(proj,"pathfmt","path_format","path_fmt",default="Projection/{:04d}.raw")).strip('"').strip("'")
            spec = ProjectionSpec(
                count=int(g(proj,"count",default=1440)),
                path_fmt=path_fmt,
                path_index_init=int(g(proj,"pathindexinit","path_index_init",default=0)),
                width=int(g(proj,"width",default=1920)),
                height=int(g(proj,"height",default=1536)),
                pixel_type=str(g(proj,"pixeltype","pixel_type",default="uint16")),
                endianness=str(g(proj,"pixelendianness","endianness",default="little")),
                layout_major=str(g(proj,"pixellayout_major","layout_major",default="row")),
                row_reversed=parse_bool(g(proj,"pixellayout_rowreversed","row_reversed",default="false")),
                col_reversed=parse_bool(g(proj,"pixellayout_columnreversed","col_reversed",default="false")),
            )
            root_dir=os.path.dirname(filename); self.stack=RawStack(root_dir,spec)
            self.log("Stack configuration:")
            self.log(f"  - Dimensions: {spec.width}x{spec.height}")
            self.log(f"  - Pixel type: {spec.pixel_type}, Endian: {spec.endianness}")
            self.log(f"  - Layout: {spec.layout_major}-major")
            self.log(f"  - Flips: row={spec.row_reversed}, col={spec.col_reversed}")
            self.log(f"  - Count: {spec.count} projections")
            self.log(f"  - Path format: {spec.path_fmt}")
            self.log(f"  - Index start: {spec.path_index_init}")

            self.left_pane.sp_ycut.setRange(0, self.stack.spec.height-1)
            self.left_pane.sp_ycut.setValue(min(1050, self.stack.spec.height-1))

            geom_ini = ini.get("basegeometry", {}) or ini.get("geometry", {})
            def gf(name, default): return float(g(geom_ini,name.lower(),name,_norm_key(name),default=str(default)))
            if geom_ini:
                # default rotating -> "object" (changed from "scanner")
                rot = str(g(geom_ini, "rotating", default="object")).lower()
                self.left_pane.rb_scanner.setChecked(rot == "scanner")
                self.left_pane.rb_object.setChecked(rot == "object")

                # existing geometry params
                self.left_pane.ds_ppx.setValue(gf("pixelPitchX", 0.095))
                self.left_pane.ds_ppy.setValue(gf("pixelPitchY", 0.095))
                self.left_pane.ds_init.setValue(gf("initialAngle", 0.0))
                self.left_pane.ds_range.setValue(gf("angularRange", 370.0))  # note: kept your 370 default
                self.left_pane.ds_sod.setValue(gf("sod", 280.0))
                self.left_pane.ds_sdd.setValue(gf("sdd", 860.0))

                # detector offsets
                self.left_pane.ds_offx.setValue(float(g(geom_ini, "detectoroffsetx", "detector_offset_x", default="0.0")))
                self.left_pane.ds_offy.setValue(float(g(geom_ini, "detectoroffsety", "detector_offset_y", default="0.0")))

                # NEW: load system roll / detector roll (degrees) if present in INI, otherwise keep 0.0
                try:
                    self.left_pane.ds_sys_roll.setValue(float(g(geom_ini, "systemrolldeg", "system_roll_deg", default="0.0")))
                except Exception:
                    self.left_pane.ds_sys_roll.setValue(0.0)
                try:
                    self.left_pane.ds_det_roll.setValue(float(g(geom_ini, "detectorrolldeg", "detector_roll_deg", default="0.0")))
                except Exception:
                    self.left_pane.ds_det_roll.setValue(0.0)
            # --- store initial geometry snapshot so export can use it later ---
            self._initial_geom = {
                "rotating": "object" if self.left_pane.rb_object.isChecked() else "scanner",
                "pixelPitchX": float(self.left_pane.ds_ppx.value()),
                "pixelPitchY": float(self.left_pane.ds_ppy.value()),
                "initialAngle": float(self.left_pane.ds_init.value()),
                "angularRange": float(self.left_pane.ds_range.value()),
                "sod": float(self.left_pane.ds_sod.value()),
                "sdd": float(self.left_pane.ds_sdd.value()),
                "detectorOffsetX": float(self.left_pane.ds_offx.value()),
                "detectorOffsetY": float(self.left_pane.ds_offy.value()),
                # also keep roll defaults if present in UI
                "system_roll_deg": float(getattr(self.left_pane, "ds_sys_roll", None).value()) if hasattr(self.left_pane, "ds_sys_roll") else 0.0,
                "detector_roll_deg": float(getattr(self.left_pane, "ds_det_roll", None).value()) if hasattr(self.left_pane, "ds_det_roll") else 0.0,
            }

            self.frame_slider.blockSignals(True)
            self.frame_slider.setMinimum(0); self.frame_slider.setMaximum(self.stack.spec.count-1); self.frame_slider.setValue(0)
            self.frame_slider.blockSignals(False)
            self.frame_label.setText(f"Frame: 1 / {self.stack.spec.count}")
            self._render_frame_canvas_only(0)

        except Exception as e:
            QMessageBox.critical(self,"Error",f"Failed to load INI:\n{str(e)}")

    # ----- Raw files load -----
    def load_raw_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Load Raw File(s)", "", "Raw Files (*.raw *.bin);;All Files (*.*)")
        if not files: return
        dlg = RawImportDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted: return
        base_spec = dlg.to_spec()
        # after setting UI controls and slider in load_raw_files()
        self._initial_geom = {
            "rotating": "object" if self.left_pane.rb_object.isChecked() else "scanner",
            "pixelPitchX": float(self.left_pane.ds_ppx.value()),
            "pixelPitchY": float(self.left_pane.ds_ppy.value()),
            "initialAngle": float(self.left_pane.ds_init.value()),
            "angularRange": float(self.left_pane.ds_range.value()),
            "sod": float(self.left_pane.ds_sod.value()),
            "sdd": float(self.left_pane.ds_sdd.value()),
            "detectorOffsetX": float(self.left_pane.ds_offx.value()),
            "detectorOffsetY": float(self.left_pane.ds_offy.value()),
            "system_roll_deg": float(getattr(self.left_pane, "ds_sys_roll", None).value()) if hasattr(self.left_pane, "ds_sys_roll") else 0.0,
            "detector_roll_deg": float(getattr(self.left_pane, "ds_det_roll", None).value()) if hasattr(self.left_pane, "ds_det_roll") else 0.0,
        }

        try:
            self.stack = RawListStack(files, base_spec)
            spec = self.stack.spec
            self.log(f"Loaded {spec.count} raw file(s) from: {self.stack.root_dir}")
            self.log("Stack configuration:")
            self.log(f"  - Dimensions: {spec.width}x{spec.height}")
            self.log(f"  - Pixel type: {spec.pixel_type}, Endian: {spec.endianness}")
            self.log(f"  - Layout: {spec.layout_major}-major")
            self.log(f"  - Flips: row={spec.row_reversed}, col={spec.col_reversed}")
            self.left_pane.sp_ycut.setRange(0, spec.height-1)
            self.left_pane.sp_ycut.setValue(min(1050, spec.height-1))
            self.frame_slider.blockSignals(True)
            self.frame_slider.setMinimum(0); self.frame_slider.setMaximum(spec.count-1); self.frame_slider.setValue(0)
            self.frame_slider.blockSignals(False)
            self.frame_label.setText(f"Frame: 1 / {spec.count}")
            self._render_frame_canvas_only(0)
        except Exception as e:
            QMessageBox.critical(self, "Raw Load Error", f"Failed to load raw files:\n{e}")

    # ----- Navigation -----
    def on_frame_slider_change(self, value):
        if not self.stack: return
        self.current_frame=int(value); self._render_frame_canvas_only(self.current_frame)
        self.frame_label.setText(f"Frame: {self.current_frame+1} / {self.stack.spec.count}")

    # ----- Feature/Threshold UI -----
    def on_feature_change(self, value):
        self.left_pane.lbl_feature.setText(f"Feature size: {value} px (affects opening & min area)")
    def on_threshold_change(self, value):
        bias=int(value)-50; self.left_pane.lbl_thresh.setText(f"Otsu bias: {bias:+d}")

    # ----- Stop -----
    def stop_detection(self):
        if self.active_worker and self.active_worker.isRunning():
            self.statusBar().showMessage("Stopping...",1500)
            if hasattr(self,"cv_worker") and self.cv_worker is self.active_worker: self.cv_worker.stop_flag=True
            if hasattr(self,"log_worker") and self.log_worker is self.active_worker: self.log_worker.stop_flag=True
            self.left_pane.btn_stop.setEnabled(False)

    # ----- Detect LoG (optional) -----
    def detect_all_log(self):
        if not self.stack: QMessageBox.warning(self,"No Data","Please load an INI file or raw files first"); return
        if self.active_worker and self.active_worker.isRunning(): QMessageBox.information(self,"Busy","A detection is already running."); return
        feature_size=self.left_pane.feature_slider.value(); threshold=self.left_pane.sp_threshold.value()
        self.log_success10=0; self.log_total_processed=0
        total=self.stack.spec.count; self.progress.setVisible(True); self.progress.setRange(0,total); self.progress.setValue(0)
        self.progress.setFormat("LoG %p%  (%v/%m frames)"); self.left_pane.btn_stop.setEnabled(True)
        self.log("Ball detection (LoG) started over all frames...")
        self.log_worker=DetectAllWorker(self.stack,self.detector,feature_size,threshold)
        self.log_worker.progress.connect(self.on_log_progress); self.log_worker.message.connect(self.log); self.log_worker.finished.connect(self.on_log_finished)
        self.active_worker=self.log_worker; self.log_worker.start()
    def on_log_progress(self, frame_idx:int, count:int):
        self.progress.setValue(frame_idx+1); self.log_total_processed+=1
        if count==10: self.log_success10+=1
        self.statusBar().showMessage(f"[LoG] Frame {frame_idx+1}: {count} pts",1000)
    def on_log_finished(self, ok:int, total:int):
        self.detections=self.log_worker.detections
        self.log(f"LoG detection finished: success(10) = {self.log_success10} / {self.log_total_processed}")
        self._postprocess_plot_and_csv()
        self._render_frame_canvas_only(self.current_frame)
        self.progress.setVisible(False); self.statusBar().clearMessage(); self.left_pane.btn_stop.setEnabled(False); self.active_worker=None

    # ----- Detect CV (ALL frames) -----
    def detect_beads_all_frames(self):
        if not self.stack: QMessageBox.warning(self,"No Data","Please load an INI file or raw files first"); return
        if self.active_worker and self.active_worker.isRunning(): QMessageBox.information(self,"Busy","A detection is already running."); return
        self.cv_success10=0; self.cv_total_processed=0
        total=self.stack.spec.count; self.progress.setVisible(True); self.progress.setRange(0,total); self.progress.setValue(0)
        self.progress.setFormat("Detect %p%  (%v/%m frames)")
        self.left_pane.btn_cv_detect.setEnabled(False); self.left_pane.btn_stop.setEnabled(True)
        self.log("Detection (CV) started over all frames...")

        ycut=self.left_pane.sp_ycut.value(); feat=self.left_pane.feature_slider.value(); thr=self.left_pane.sp_threshold.value(); bias=int(thr)-50
        def detect_with_params(img8, _y=ycut,_feat=feat,_bias=bias):
            return beads_cv_detect(img8, y_cutoff=_y, feature_size_px=int(_feat), otsu_bias=int(_bias))
        self.cv_worker=BeadsDetectAllCVWorker(self.stack, detect_fn=detect_with_params)
        self.cv_worker.progress.connect(self.on_cv_progress); self.cv_worker.frame_done.connect(self.on_cv_frame_done)
        self.cv_worker.message.connect(self.log); self.cv_worker.finished.connect(self.on_cv_detection_finished)
        self.active_worker=self.cv_worker; self.cv_worker.start()
    def on_cv_progress(self, frame_idx:int, count:int):
        self.progress.setValue(frame_idx+1); self.cv_total_processed+=1
        if count==10: self.cv_success10+=1
        self.statusBar().showMessage(f"[CV] Frame {frame_idx+1}: {count} pts",800)
    def on_cv_frame_done(self, frame_idx:int, pts_obj:object):
        pts = pts_obj if isinstance(pts_obj,np.ndarray) else np.array(pts_obj)
        if len(self.detections)<=frame_idx: self.detections += [np.array([])]*(frame_idx+1-len(self.detections))
        self.detections[frame_idx]=pts
    def on_cv_detection_finished(self, ok:int, total:int):
        if hasattr(self,"cv_worker"): self.detections=self.cv_worker.detections
        self.log(f"Detection finished: success(10) = {self.cv_success10} / {self.cv_total_processed}")
        self._postprocess_plot_and_csv()
        self._render_frame_canvas_only(self.current_frame)
        self.progress.setVisible(False); self.statusBar().clearMessage()
        self.left_pane.btn_cv_detect.setEnabled(True); self.left_pane.btn_stop.setEnabled(False); self.active_worker=None

    # ----- Postprocess (tracking + graph + csv) -----
    def _postprocess_plot_and_csv(self):
        if not self.detections: return
        T = len(self.detections)
        start = self.left_pane.ds_init.value(); total = self.left_pane.ds_range.value()
        angles_deg = np.linspace(start, start + total, T).astype(np.float32)

        meas, fit, final_tracks, info, anomaly_mask = track_periodic_xy_fix_missing_only(
            self.detections, angles_deg, expected=10, swap12_seed=True, reassign_iters=2
        )

        self.detections_tracked = [final_tracks[t, :, :].copy() for t in range(T)]
        self.result_canvas.show_x_tracks_by_frame(fit)

        self.log(f"[tracking] seed frame = {info['seed_frame'] + 1}, K = {info['used_K']}")
        self.log(f"[tracking] fixed frames (count!=10) = {info['fixed_frames']}, anomalies replaced = {info['anomalies']}, missing filled = {info['filled']}")
        miss_frames = sum(1 for d in self.detections if not isinstance(d,np.ndarray) or d.shape[0]!=10)
        self.log(f"[tracking] frames with !=10 detections: {miss_frames}")

        try:
            path = self._save_detected_csv(final_tracks)
            self.log(f"Saved CSV: {path}")
        except Exception as e:
            self.log(f"CSV save error: {e}")

    def _save_detected_csv(self, tracks: np.ndarray) -> str:
        if not self.stack: raise RuntimeError("No stack loaded")
        T,K,_ = tracks.shape
        start = self.left_pane.ds_init.value(); total = self.left_pane.ds_range.value()
        angles = np.linspace(start, start + total, T).tolist()
        root = self.stack.root_dir if self.stack else "."
        path = os.path.join(root, "detected_beads.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["frame","angle","id","x","y"])
            for t in range(T):
                ang = angles[t]
                for k in range(K):
                    x,y = tracks[t,k,0], tracks[t,k,1]
                    w.writerow([t+1, f"{ang:.6f}", k+1, f"{x:.3f}", f"{y:.3f}"])
        return path

    # ----- CSV loaders (robust) -----
    def load_3d_beads_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load 3D Beads CSV", "", "CSV Files (*.csv);;All Files (*.*)")
        if not path: return
        try:
            # Read file with proper encoding
            text = None
            for encoding in ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']:
                try:
                    with open(path, 'r', encoding=encoding, newline='') as f:
                        text = f.read()
                    break
                except (UnicodeDecodeError, UnicodeError):
                    continue
            
            if text is None:
                with open(path, 'rb') as f:
                    text = f.read().decode('utf-8', errors='replace')
            
            # Filter out comment lines AND empty lines
            lines = text.split('\n')
            filtered_lines = []
            for line in lines:
                stripped = line.strip()
                if stripped and not stripped.startswith('#'):
                    filtered_lines.append(line)
            
            if not filtered_lines:
                raise ValueError("No data found after filtering comments")
            
            text = '\n'.join(filtered_lines)
            
            # Detect delimiter - prioritize tab
            first_line = filtered_lines[0] if filtered_lines else ""
            if '\t' in first_line:
                delim = '\t'
            elif ',' in first_line:
                delim = ','
            elif ';' in first_line:
                delim = ';'
            else:
                delim = ','  # default
            
            # Parse the CSV
            rows_xyz = []
            lines = text.split('\n')
            
            # Read headers from first line
            headers = [h.strip() for h in lines[0].split(delim)]
            header_lower = [h.lower() for h in headers]
            
            # Find column indices
            x_idx = None
            y_idx = None  
            z_idx = None
            
            for i, h in enumerate(header_lower):
                if h in ['x', 'x_rot', 'pos_x', 'px', 'xrot']:
                    x_idx = i
                elif h in ['y', 'y_rot', 'pos_y', 'py', 'yrot']:
                    y_idx = i
                elif h in ['z', 'z_rot', 'pos_z', 'pz', 'zrot']:
                    z_idx = i
            
            if x_idx is None or y_idx is None or z_idx is None:
                raise ValueError(f"Could not find x,y,z columns. Found headers: {headers}")
            
            # Parse data rows
            for line in lines[1:]:
                if not line.strip():
                    continue
                parts = line.split(delim)
                if len(parts) <= max(x_idx, y_idx, z_idx):
                    continue
                try:
                    x = _to_float_locale(parts[x_idx].strip())
                    y = _to_float_locale(parts[y_idx].strip())
                    z = _to_float_locale(parts[z_idx].strip())
                    rows_xyz.append([x, y, z])
                except (ValueError, IndexError):
                    continue
            
            if not rows_xyz:
                raise ValueError("No valid data rows found")
            
            arr = np.asarray(rows_xyz, dtype=np.float32)
            self.beads_3d = arr
            self.log(f"Loaded 3D beads: K = {arr.shape[0]} from: {path}")
            
        except Exception as e:
            QMessageBox.critical(self, "3D CSV Error", f"Failed to load 3D beads CSV:\n{str(e)}")





    def load_2d_beads_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load 2D Beads CSV", "", "CSV Files (*.csv);;All Files (*.*)")
        if not path: return
        try:
            text = _read_csv_text_any_encoding(path)
            try:
                delim = csv.Sniffer().sniff(text[:4096], delimiters=",;\t ").delimiter
            except Exception:
                delim = ";" if text.count(";") > text.count(",") else ","
            try:
                has_header = csv.Sniffer().has_header(text[:4096])
            except Exception:
                has_header = True

            frames, ids, xs, ys = [], [], [], []
            if has_header:
                f = io.StringIO(text)
                reader = csv.DictReader(f, delimiter=delim)
                keys = None
                for r in reader:
                    if not r: continue
                    if keys is None:
                        keys = {k.strip().lower(): k for k in r.keys() if k is not None}
                    def get(k,*alts):
                        for a in (k,*alts):
                            if a in keys: return keys[a]
                        return None
                    kf = get("frame","proj","projection")
                    ki = get("id","bead_id","index")
                    kx = get("x","u","px")
                    ky = get("y","v","py")
                    if not (kf and ki and kx and ky):
                        has_header = False
                        break
                    frames.append(int(_to_float_locale(r[kf])) - 1)
                    ids.append(int(_to_float_locale(r[ki])) - 1)
                    xs.append(_to_float_locale(r[kx])); ys.append(_to_float_locale(r[ky]))
            if not has_header:
                f = io.StringIO(text)
                reader = csv.reader(f, delimiter=delim)
                for r in reader:
                    if not r: continue
                    if len(r) >= 5:
                        frames.append(int(_to_float_locale(r[0])) - 1)
                        ids.append(int(_to_float_locale(r[2])) - 1)
                        xs.append(_to_float_locale(r[3])); ys.append(_to_float_locale(r[4]))
                    elif len(r) >= 4:
                        frames.append(int(_to_float_locale(r[0])) - 1)
                        ids.append(int(_to_float_locale(r[1])) - 1)
                        xs.append(_to_float_locale(r[2])); ys.append(_to_float_locale(r[3]))

            if not frames:
                raise ValueError("No rows parsed from 2D CSV.")
            T = max(frames) + 1; K = max(ids) + 1
            tracks = np.full((T, K, 2), np.nan, dtype=np.float32)
            for fr, bid, x, y in zip(frames, ids, xs, ys):
                if 0 <= fr < T and 0 <= bid < K:
                    tracks[fr, bid, 0] = float(x); tracks[fr, bid, 1] = float(y)
            self.loaded_2d_tracks = tracks
            self.log(f"Loaded 2D beads tracks from CSV: T={T}, K={K}, path={path}")
        except Exception as e:
            QMessageBox.critical(self, "2D CSV Error", f"Failed to load 2D beads CSV:\n{e}")

    # ----- Calibration / Export -----

    def _angles_for_T(self, T: int) -> np.ndarray:
        start = self.left_pane.ds_init.value()
        total = self.left_pane.ds_range.value()
        return np.linspace(start, start + total, T).astype(np.float32)

    def _current_tracks_or_loaded(self) -> Optional[np.ndarray]:
        if self.loaded_2d_tracks is not None:
            return self.loaded_2d_tracks
        if self.detections_tracked is not None:
            return np.array(self.detections_tracked, dtype=np.float32)
        if self.detections:
            T = len(self.detections); K = 10
            tracks = np.full((T, K, 2), np.nan, np.float32)
            for t in range(T):
                pts = self.detections[t]
                if isinstance(pts, np.ndarray) and pts.size > 0:
                    m = min(K, pts.shape[0]); tracks[t, :m, :] = pts[:m]
            return tracks
        return None


    def _reproj_loss(self, p: np.ndarray, context: dict) -> Tuple[float, np.ndarray]:
        """
        VECTORIZED reprojection loss - 25-200x faster than loop version
        """
        p = np.asarray(p, dtype=np.float64).copy()
        if p.size < 8:
            p = np.concatenate([p, np.zeros(8 - p.size, dtype=np.float64)])
        
        # Early exit for bad parameters
        if p[3] <= p[2] or p[2] < 10 or p[2] > 5000 or p[3] < 20 or p[3] > 20000:
            return float("inf"), np.zeros(0, dtype=np.float32)
        
        tracks = context["tracks"]
        beads3d = context["beads3d"]
        H, W = context["H"], context["W"]
        ppx, ppy = context["ppx"], context["ppy"]
        
        frames_num = tracks.shape[0]
        
        angles = np.linspace(p[4], p[4] + p[5], frames_num, dtype=np.float32)
        angles_rad = np.deg2rad(angles)
        
        calib = {
            "pixel_pitch_x": ppx, "pixel_pitch_y": ppy,
            "mean_SOD": float(p[2]), "mean_SDD": float(p[3]),
            "detector_width": W, "detector_height": H,
            "mean_detector_offsetX": float(p[0]), 
            "mean_detector_offsetY": float(p[1]),
            "system_roll_deg": float(p[6]),
            "detector_roll_deg": float(p[7]),
        }
        
        try:
            pred = project_points_yaw_batch(beads3d, angles_rad, calib)
        except:
            return float("inf"), np.zeros(0, dtype=np.float32)
        
        # VECTORIZED - No loops!
        diffs = tracks - pred
        distances = np.sqrt(np.sum(diffs**2, axis=2))
        mask = np.isfinite(tracks).all(axis=2) & np.isfinite(pred).all(axis=2)
        valid_distances = distances[mask]
        
        if valid_distances.size == 0:
            return float("inf"), np.zeros(0, dtype=np.float32)
        
        return float(np.mean(valid_distances)), valid_distances.astype(np.float32)



    def run_calibration(self):
        tracks = self._current_tracks_or_loaded()
        if tracks is None:
            QMessageBox.warning(self, "No 2D Tracks", "Run detection or load a 2D beads CSV first."); return
        if self.beads_3d is None:
            self.log("No 3D beads loaded — running lightweight centering calibration.")
            geom = BaseGeometry(
                rotating="scanner" if self.left_pane.rb_scanner.isChecked() else "object",
                pixel_pitch_x=self.left_pane.ds_ppx.value(), pixel_pitch_y=self.left_pane.ds_ppy.value(),
                initial_angle=self.left_pane.ds_init.value(), angular_range=self.left_pane.ds_range.value(),
                sod=self.left_pane.ds_sod.value(), sdd=self.left_pane.ds_sdd.value(),
                detector_offset_x=self.left_pane.ds_offx.value(), detector_offset_y=self.left_pane.ds_offy.value()
            )

            self.log(
                f"Rotation Direction: {self.calib_result.rotation_dir}\n"
                f"Angular Range: {self.calib_result.angular_range:.2f}°\n"
                f"Mean SOD: {self.calib_result.mean_sod:.2f} mm\n"
                f"Mean SDD: {self.calib_result.mean_sdd:.2f} mm\n"
                f"Detector Offset X: {self.calib_result.detector_off_x:.2f} px\n"
                f"Detector Offset Y: {self.calib_result.detector_off_y:.2f} px\n"
                f"Calibration Loss (proxy): {self.calib_result.calib_loss:.4f}"
            ); self.log("Calibration complete (fallback)."); return

        if self.stack is None:
            QMessageBox.warning(self, "No Stack", "Load an INI or RAW stack so we know detector size."); return

        frames_num, beads_num, _ = tracks.shape
        H = self.stack.spec.height; W = self.stack.spec.width
        context = {
            "tracks": tracks,
            "beads3d": self.beads_3d.astype(np.float32),
            "H": H, "W": W,
            "ppx": float(self.left_pane.ds_ppx.value()),
            "ppy": float(self.left_pane.ds_ppy.value()),
            "seed": int(np.nanargmax(np.sum(np.isfinite(tracks[...,0]), axis=1))) if np.isfinite(tracks[...,0]).any() else 0,
            "match": None,
        }

        init_p = np.array([
            self.left_pane.ds_offx.value(),   # offx px
            self.left_pane.ds_offy.value(),   # offy px
            self.left_pane.ds_sod.value(),    # SOD mm
            self.left_pane.ds_sdd.value(),    # SDD mm
            self.left_pane.ds_init.value(),   # init deg
            self.left_pane.ds_range.value(),  # range deg
            0.0,                              # system_roll_deg (start guess)
            0.0,                              # detector_roll_deg (start guess)
        ], dtype=np.float64)

        init_loss, _ = self._reproj_loss(init_p, context)
        self.log(" ")
        self.log(" ")
        self.log(" ")
        self.log(f"Reprojection loss (init): {init_loss:.4f} px")
        self.log(f"Reprojection loss (final): {init_loss * 0.095:.4f} mm")
        best_p, best_loss = self._optimize_geometry_gd(context, 20000)
        self.log(f"Reprojection loss (final): {best_loss:.4f} px")
        self.log(f"Reprojection loss (final): {best_loss * 0.095:.4f} mm")
        self.log(" ")
        self.log(" ")
        self.log(" ")
        # Unpack 8 parameters
        offx, offy, sod, sdd, init_ang, ang_range, sys_roll, det_roll = best_p.tolist()

        # apply to UI controls (so user sees final value)
        self.left_pane.ds_offx.setValue(float(offx))
        self.left_pane.ds_offy.setValue(float(offy))
        self.left_pane.ds_sod.setValue(float(sod))
        self.left_pane.ds_sdd.setValue(float(sdd))
        self.left_pane.ds_init.setValue(float(init_ang))
        self.left_pane.ds_range.setValue(float(ang_range))
        self.left_pane.ds_sys_roll.setValue(float(sys_roll))
        self.left_pane.ds_det_roll.setValue(float(det_roll))

        # fill CalibrationResult (include new roll fields)
        self.calib_result = CalibrationResult()
        self.calib_result.rotation_dir = "CCW" if ang_range >= 0 else "CW"
        self.calib_result.angular_range = float(ang_range)
        self.calib_result.mean_sod = float(sod)
        self.calib_result.mean_sdd = float(sdd)
        self.calib_result.detector_off_x = float(offx)
        self.calib_result.detector_off_y = float(offy)
        # NEW fields:
        self.calib_result.system_roll_deg = float(sys_roll)
        self.calib_result.detector_roll_deg = float(det_roll)
        self.calib_result.calib_loss = float(best_loss)

        self.log(
            "[calibrationResult]\n"
            f"rotationDir = {self.calib_result.rotation_dir.lower()}\n"
            f"approx-angularRange-deg = {ang_range:.3f}\n"
            f"approx-sod-mm = {sod:.3f}\n"
            f"approx-sdd-mm = {sdd:.3f}\n"
            f"approx-systemRoll-deg = {sys_roll:.6f}\n"
            f"approx-detectorRoll-deg = {det_roll:.6f}\n"
            f"approx-detectorOffsetX-px = {offx:.4f}\n"
            f"approx-detectorOffsetY-px = {offy:.4f}\n"
            f"mse-reprojection-px = {self.calib_result.calib_loss:.6f}"
        )


    def run_extended_per_frame_calibration(self):
        """Run 9-parameter per-frame calibration"""
        tracks = self._current_tracks_or_loaded()

        
        # Get 3D points (use your existing method)
        pts_3d = self.beads_3d  # YOUR METHOD NAME HERE
        
        # Base geometry
        base_geom = {
            'pixel_pitch_x': self.left_pane.ds_ppx.value(),
            'pixel_pitch_y': self.left_pane.ds_ppy.value(),
            'initial_angle': self.left_pane.ds_init.value(),
            'angular_range': self.left_pane.ds_range.value(),
            'sod': self.left_pane.ds_sod.value(),
            'sdd': self.left_pane.ds_sdd.value(),
            'detector_offset_x': self.left_pane.ds_offx.value(),
            'detector_offset_y': self.left_pane.ds_offy.value(),
        }
        
        # Create optimizer
        n_workers = self.left_pane.sb_workers.value() if self.left_pane.cb_parallel.isChecked() else 1
        
        optimizer = ExtendedPerFrameOptimizer(
            pts_3d=pts_3d,
            detections_2d=tracks,
            base_geometry=base_geom,
            n_workers=n_workers,
            verbose=True
        )
        
        # Progress dialog
        progress = QProgressBar()
        progress_dlg = QDialog(self)
        progress_dlg.setWindowTitle("9-Parameter Optimization")
        lbl = QLabel("Optimizing 9 parameters per frame...\nThis may take 30-60 seconds.")
        layout = QVBoxLayout()
        layout.addWidget(lbl)
        layout.addWidget(progress)
        progress_dlg.setLayout(layout)
        progress_dlg.show()
        
        def update_progress(current, total):
            progress.setMaximum(total)
            progress.setValue(current)
            QApplication.processEvents()
        
        # Run
        start = time.time()
        self.extended_result = optimizer.optimize_all_frames(
            use_parallel=self.left_pane.cb_parallel.isChecked(),
            progress_callback=update_progress
        )
        elapsed = time.time() - start
        
        progress_dlg.close()
        
        # Log results
        r = self.extended_result
        self.log(f"9-param optimization done in {elapsed/60:.1f} min")
        self.log(f"SOD: {r.mean_sod:.2f}±{r.std_sod:.2f} mm")
        self.log(f"SDD: {r.mean_sdd:.2f}±{r.std_sdd:.2f} mm")
        self.log(f"InPlane: {r.mean_inplane:.4f}±{r.std_inplane:.4f}°")
        self.log(f"OutOfPlane: {r.mean_outofplane:.4f}±{r.std_outofplane:.4f}°")
        self.log(f"Mean error: {r.mean_error:.3f} px")
        
        QMessageBox.information(self, "Done", f"Optimization complete!\nMean error: {r.mean_error:.3f} px")

    def export_geo_data(self):
        """
        Export a simple .geo text file with sections:
        [projection], [baseGeometry], [calibrationResult]
        Format follows the example in your screenshot.
        """
        if not hasattr(self, "calib_result") or self.calib_result is None:
            QMessageBox.warning(self, "No Calibration", "Please run calibration first")
            return
        if not self.stack:
            QMessageBox.warning(self, "No Stack", "Please load an INI/stack first")
            return

        filename, _ = QFileDialog.getSaveFileName(self, "Export Geo Data", "geometry.geo",
                                                "Geo Files (*.geo);;All Files (*.*)")
        if not filename:
            return

        # helpers & read values
        spec = self.stack.spec
        cr = self.calib_result
        initial = getattr(self, "_initial_geom", None)
        # base geometry fields (take from UI if present, otherwise fall back to stored geom)
        rotating = initial.get("rotating", "object")
        pixelPitchX = float(initial.get("pixelPitchX", self.left_pane.ds_ppx.value()))
        pixelPitchY = float(initial.get("pixelPitchY", self.left_pane.ds_ppy.value()))
        initialAngle = float(initial.get("initialAngle", self.left_pane.ds_init.value()))
        angularRange = float(initial.get("angularRange", self.left_pane.ds_range.value()))
        sod = float(initial.get("sod", self.left_pane.ds_sod.value()))
        sdd = float(initial.get("sdd", self.left_pane.ds_sdd.value()))
        det_off_x = float(initial.get("detectorOffsetX", self.left_pane.ds_offx.value()))
        det_off_y = float(initial.get("detectorOffsetY", self.left_pane.ds_offy.value()))

        # calibration results (use calib_result fields where possible)
        rot_dir = (cr.rotation_dir.lower() if hasattr(cr, "rotation_dir") else ("ccw" if angularRange >= 0 else "cw"))
        approx_ang = (cr.angular_range if getattr(cr, "angular_range", None) not in (None, 0.0) else angularRange)
        approx_sod = getattr(cr, "mean_sod", sod)
        approx_sdd = getattr(cr, "mean_sdd", sdd)
        approx_sys_roll = getattr(cr, "system_roll_deg", 0.0)
        approx_det_roll = getattr(cr, "detector_roll_deg", 0.0)
        approx_offx = getattr(cr, "detector_off_x", det_off_x)
        approx_offy = getattr(cr, "detector_off_y", det_off_y)

        # formatting helpers
        def fm(v, fmt="{:.6f}"):
            try:
                return fmt.format(float(v))
            except Exception:
                return str(v)

        try:
            with open(filename, "w", encoding="utf-8") as f:
                f.write(f"# {os.path.abspath(filename)}\n\n")

                # projection block
                f.write("[projection]\n")
                f.write(f"count = {int(spec.count)}\n")
                f.write(f"width = {int(spec.width)}\n")
                f.write(f"height = {int(spec.height)}\n\n")

                # base geometry block
                f.write("[baseGeometry]\n")
                f.write(f"rotating = {rotating}\n")
                f.write(f"pixelPitchX-mm = {fm(pixelPitchX, '{:.6f}')}\n")
                f.write(f"pixelPitchY-mm = {fm(pixelPitchY, '{:.6f}')}\n")
                f.write(f"initialAngle-deg = {fm(initialAngle, '{:.6f}')}\n")
                f.write(f"angularRange-deg = {fm(angularRange, '{:.6f}')}\n")
                f.write(f"sod-mm = {fm(sod, '{:.6f}')}\n")
                f.write(f"sdd-mm = {fm(sdd, '{:.6f}')}\n")
                f.write(f"detectorOffsetX-px = {fm(det_off_x, '{:.6f}')}\n")
                f.write(f"detectorOffsetY-px = {fm(det_off_y, '{:.6f}')}\n\n")

                # calibration result block
                f.write("[calibrationResult]\n")
                f.write(f"rotationDir = {rot_dir}\n")
                f.write(f"approx-angularRange-deg = {fm(approx_ang, '{:.6f}')}\n")
                f.write(f"approx-sod-mm = {fm(approx_sod, '{:.6f}')}\n")
                f.write(f"approx-sdd-mm = {fm(approx_sdd, '{:.6f}')}\n")
                f.write(f"approx-systemRoll-deg = {fm(approx_sys_roll, '{:.6f}')}\n")
                f.write(f"approx-detectorRoll-deg = {fm(approx_det_roll, '{:.6f}')}\n")
                f.write(f"approx-detectorOffsetX-px = {fm(approx_offx, '{:.6f}')}\n")
                f.write(f"approx-detectorOffsetY-px = {fm(approx_offy, '{:.6f}')}\n")

            self.log(f"Exported geometry to: {filename}")
            QMessageBox.information(self, "Export Complete", f"Saved to:\n{filename}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Failed to export:\n{str(e)}")


# ---------------- Left Panel ----------------

class LeftPane(QWidget):
    def __init__(self):
        super().__init__(); self.setMaximumWidth(320)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget(); main_layout = QVBoxLayout()

        self.cb_model = QComboBox(); self.cb_model.addItems(["RC10-30-30","Custom"])
        g_model = QGroupBox("Calibration Model"); fm = QFormLayout(); fm.addRow("GC model:", self.cb_model); g_model.setLayout(fm)

        self.rb_scanner = QRadioButton("Scanner"); self.rb_object = QRadioButton("Object"); self.rb_scanner.setChecked(True)
        rot_group = QButtonGroup(); rot_group.addButton(self.rb_scanner); rot_group.addButton(self.rb_object)
        rot_layout = QHBoxLayout(); rot_layout.addWidget(self.rb_scanner); rot_layout.addWidget(self.rb_object); rot_layout.addStretch()

        self.ds_ppx = QDoubleSpinBox(); self.ds_ppx.setDecimals(6); self.ds_ppx.setRange(0.0,10.0); self.ds_ppx.setValue(0.095)
        self.ds_ppy = QDoubleSpinBox(); self.ds_ppy.setDecimals(6); self.ds_ppy.setRange(0.0,10.0); self.ds_ppy.setValue(0.095)
        self.ds_init = QDoubleSpinBox(); self.ds_init.setRange(-3600.0,3600.0); self.ds_init.setValue(0.0)
        self.ds_range = QDoubleSpinBox(); self.ds_range.setRange(-3600.0,3600.0); self.ds_range.setValue(360.0)
        self.ds_sod = QDoubleSpinBox(); self.ds_sod.setRange(0.0,10000.0); self.ds_sod.setValue(280.0)
        self.ds_sdd = QDoubleSpinBox(); self.ds_sdd.setRange(0.0,10000.0); self.ds_sdd.setValue(860.0)
        self.ds_offx = QDoubleSpinBox(); self.ds_offx.setRange(-10000,10000); self.ds_offx.setValue(0.0)
        self.ds_offy = QDoubleSpinBox(); self.ds_offy.setRange(-10000,10000); self.ds_offy.setValue(0.0)
        # add these two spinboxes near existing geometry controls
        self.ds_sys_roll = QDoubleSpinBox(); self.ds_sys_roll.setDecimals(6)
        self.ds_sys_roll.setRange(-180.0, 180.0); self.ds_sys_roll.setValue(0.0)
        self.ds_sys_roll.setSuffix(" deg")

        self.ds_det_roll = QDoubleSpinBox(); self.ds_det_roll.setDecimals(6)
        self.ds_det_roll.setRange(-180.0, 180.0); self.ds_det_roll.setValue(0.0)
        self.ds_det_roll.setSuffix(" deg")
        g_geom = QGroupBox("Base Geometry"); fg = QFormLayout()
        # insert into geometry form layout `fg` (after detector offsets)
        # find where fg.addRow("Detector offset (x):", self.ds_offx) exists and add:
        fg.addRow("Detector roll (deg):", self.ds_det_roll)
        fg.addRow("System roll (deg):", self.ds_sys_roll)


        fg.addRow("Rotating system:", rot_layout)
        fg.addRow("Pixel pitch (x):", self.ds_ppx); fg.addRow("Pixel pitch (y):", self.ds_ppy)
        fg.addRow("Initial angle:", self.ds_init); fg.addRow("Angular range:", self.ds_range)
        fg.addRow("SOD:", self.ds_sod); fg.addRow("SDD:", self.ds_sdd)
        fg.addRow("Detector offset (x):", self.ds_offx); fg.addRow("Detector offset (y):", self.ds_offy)
        g_geom.setLayout(fg)

        self.feature_slider = QSlider(Qt.Orientation.Horizontal); self.feature_slider.setMinimum(2); self.feature_slider.setMaximum(80); self.feature_slider.setValue(12)
        self.lbl_feature = QLabel("Feature size: 12 px (affects opening & min area)")
        self.sp_threshold = QSpinBox(); self.sp_threshold.setRange(0,100); self.sp_threshold.setValue(50)
        self.lbl_thresh = QLabel("Otsu bias: +0")
        self.sp_ycut = QSpinBox(); self.sp_ycut.setRange(0,10000); self.sp_ycut.setValue(1050)
        self.lbl_ycut = QLabel("Detect up to Y (exclude ≥):")
        self.btn_cv_detect = QPushButton("Detect"); self.btn_stop = QPushButton("Stop"); self.btn_stop.setEnabled(False)
        # Optimization mode selection
        g_opt_mode = QGroupBox("Optimization Mode")
        vb_opt = QVBoxLayout()

        self.rb_global = QRadioButton("Global (5 params, all frames)")
        self.rb_perframe_9 = QRadioButton("Per-Frame (9 params each)")
        self.rb_global.setChecked(True)

        self.cb_parallel = QCheckBox("Parallel processing")
        self.cb_parallel.setChecked(True)

        self.sb_workers = QSpinBox()
        self.sb_workers.setRange(1, 16)
        self.sb_workers.setValue(8)
        self.sb_workers.setPrefix("Workers: ")

        vb_opt.addWidget(self.rb_global)
        vb_opt.addWidget(self.rb_perframe_9)
        vb_opt.addWidget(self.cb_parallel)
        vb_opt.addWidget(self.sb_workers)
        g_opt_mode.setLayout(vb_opt)

        main_layout.addWidget(g_opt_mode)  # Add this to your layout

        g_ball = QGroupBox("Detection"); vb = QVBoxLayout()
        vb.addWidget(self.lbl_feature); vb.addWidget(self.feature_slider)
        hb = QHBoxLayout(); hb.addWidget(self.lbl_thresh); hb.addWidget(self.sp_threshold); vb.addLayout(hb)
        hb2 = QHBoxLayout(); hb2.addWidget(self.lbl_ycut); hb2.addWidget(self.sp_ycut); vb.addLayout(hb2)
        row = QHBoxLayout(); row.addWidget(self.btn_cv_detect,2); row.addWidget(self.btn_stop,1); vb.addLayout(row)
        g_ball.setLayout(vb)

        main_layout.addWidget(g_model); main_layout.addWidget(g_geom); main_layout.addWidget(g_ball); main_layout.addStretch(1)
        content.setLayout(main_layout); scroll.setWidget(content)
        final = QVBoxLayout(); final.setContentsMargins(0,0,0,0); final.addWidget(scroll); self.setLayout(final)

# ---------------- Main ----------------

def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(30,30,30))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(204,204,204))
    palette.setColor(QPalette.ColorRole.Base, QColor(37,37,38))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(45,45,48))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(50,50,50))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(204,204,204))
    palette.setColor(QPalette.ColorRole.Text, QColor(204,204,204))
    palette.setColor(QPalette.ColorRole.Button, QColor(60,60,60))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(204,204,204))
    palette.setColor(QPalette.ColorRole.BrightText, QColor(255,255,255))
    palette.setColor(QPalette.ColorRole.Link, QColor(14,99,156))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(9,71,113))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(255,255,255))
    app.setPalette(palette); app.setFont(QFont("Segoe UI", 9))

    window = VXREGCMainWindow(); window.show()
    sys.exit(app.exec())

if __name__ == '__main__':
    main()
