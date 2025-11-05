import os, sys, json, math
import numpy as np


try:
    from scipy.ndimage import map_coordinates
except Exception as e:
    raise RuntimeError("pip install scipy") from e

from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
from vispy.color import Colormap
from vispy import app as vispy_app
vispy_app.use_app('pyqt5')
from vispy import scene


FALLBACK_MAX_RAM_GB = 3.0


def wl_to_levels(window, level):
    lo = float(level - window / 2.0)
    hi = float(level + window / 2.0)
    if hi <= lo: hi = lo + 1.0
    return lo, hi

def u16_to_u8(vol_u16, lo, hi):
    v = vol_u16.astype(np.float32, copy=False)
    v = (v - lo) * (255.0 / max(hi - lo, 1e-6))
    return np.clip(v, 0, 255).astype(np.uint8)

def pick_file_dialog():
    path, _ = QtWidgets.QFileDialog.getOpenFileName(
        None, "Open volume/projections (.npz/.mhd/.raw)",
        "",
        "All Supported (*.npz *.mhd *.raw *.mha);;NumPy Zip (*.npz);;MetaImage (*.mhd *.mha);;Raw (*.raw);;All Files (*)"
    )
    return path or None

def rotation_matrix(yaw_deg, pitch_deg, roll_deg):
    y = np.deg2rad(yaw_deg); p = np.deg2rad(pitch_deg); r = np.deg2rad(roll_deg)
    cy, sy = np.cos(y), np.sin(y)
    cp, sp = np.cos(p), np.sin(p)
    cr, sr = np.cos(r), np.sin(r)
    Rz = np.array([[ cy,-sy,0],[ sy,cy,0],[0,0,1]], dtype=np.float32)
    Ry = np.array([[ cp,0,sp],[0,1,0],[-sp,0,cp]], dtype=np.float32)
    Rx = np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)

def reslice_oblique(vol_u16, center_xyz, yaw=0.0, pitch=0.0, roll=0.0,
                    out_w=512, out_h=512, px_u=1.0, px_v=1.0,
                    thickness=0.0, mode="mean"):
    """Oblique slice through volume (Z,Y,X). center_xyz = (X,Y,Z) in vox."""
    Z, Y, X = vol_u16.shape
    cx, cy, cz = center_xyz
    R = rotation_matrix(yaw, pitch, roll)
    U = R[:,0]; V = R[:,1]; N = R[:,2]

    uu = (np.arange(out_w, dtype=np.float32) - (out_w-1)/2.0) * px_u
    vv = (np.arange(out_h, dtype=np.float32) - (out_h-1)/2.0) * px_v
    UU, VV = np.meshgrid(uu, vv)

    Xs = cx + U[0]*UU + V[0]*VV
    Ys = cy + U[1]*UU + V[1]*VV
    Zs = cz + U[2]*UU + V[2]*VV

    if thickness > 0.5:
        n = max(1, int(round(thickness)))
        ts = np.linspace(-0.5*thickness, 0.5*thickness, n, dtype=np.float32)
    else:
        n = 1; ts = np.array([0.0], dtype=np.float32)

    acc = None
    for t in ts:
        Xi = Xs + N[0]*t; Yi = Ys + N[1]*t; Zi = Zs + N[2]*t
        coords = np.vstack([Zi.ravel(), Yi.ravel(), Xi.ravel()])
        sl = map_coordinates(vol_u16, coords, order=1, mode='constant', cval=0.0)
        sl = sl.reshape(out_h, out_w).astype(np.float32)
        if acc is None: acc = sl
        else:
            acc = np.maximum(acc, sl) if mode=="mip" else acc + sl
    if mode!="mip" and n>1: acc /= float(n)
    return acc.astype(np.uint16)

def robust_wl_from_volume(vol, ignore_zeros=True):
    """Return (window, level) from robust percentiles on a strided sample."""
    Z,Y,X = vol.shape
    sz = max(1, Z//256); sy = max(1, Y//256); sx = max(1, X//256)
    sample = vol[::sz, ::sy, ::sx].astype(np.float32, copy=False).ravel()
    if ignore_zeros:
        sample = sample[sample > 0]
    if sample.size < 512:
        sample = vol.astype(np.float32, copy=False).ravel()
        if ignore_zeros:
            sample = sample[sample > 0]
        if sample.size == 0:
            sample = vol.astype(np.float32, copy=False).ravel()
    q01, q50, q99 = np.quantile(sample, [0.01, 0.50, 0.99])
    lo, hi = float(q01), float(q99)
    if hi <= lo:
        lo, hi = float(np.min(sample)), float(np.max(sample))
        if hi <= lo: hi = lo + 1.0
    window = max(64.0, hi - lo)
    level  = (hi + lo) * 0.5
    return window, level

# ---------- meta/pack helpers ----------
def _json_load_any(x):
    """Return dict from np scalar/bytes/str/dict safely."""
    if isinstance(x, np.ndarray):
        try:
            x = x.item()
        except Exception:
            pass
    if isinstance(x, bytes):
        x = x.decode('utf-8', errors='ignore')
    if isinstance(x, str):
        try:
            return json.loads(x)
        except Exception:
            return {}
    return x if isinstance(x, dict) else {}

# ---- MetaImage (.mhd/.raw) loader with FAST PATH (memmap) + LOD ----
_MET_TO_NP = {
    "MET_UCHAR":  np.uint8,
    "MET_CHAR":   np.int8,
    "MET_USHORT": np.uint16,
    "MET_SHORT":  np.int16,
    "MET_UINT":   np.uint32,
    "MET_INT":    np.int32,
    "MET_FLOAT":  np.float32,
    "MET_DOUBLE": np.float64,
}


_NP_TO_MET = {v: k for k, v in _MET_TO_NP.items()} # MHD 저장을 위한 역방향 딕셔너리

def _parse_mhd(path_mhd):
    """Parse .mhd header and automatically correct ElementDataFile if needed."""
    
    # MHD 파일 읽기
    with open(path_mhd, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    kv = {}
    for ln in lines:
        ln = ln.strip()
        if not ln or ln.startswith('#'): continue
        if '=' in ln:
            k, v = ln.split('=', 1)
            kv[k.strip()] = v.strip()

    if "DimSize" not in kv or "ElementType" not in kv or "ElementDataFile" not in kv:
        raise ValueError("Invalid MHD: missing DimSize / ElementType / ElementDataFile")

    # (생략된 기존 DimSize, ElementSpacing, ElementType 처리 로직은 그대로 유지)
    # --- (중요: 이 부분은 원본 코드에서 그대로 가져옵니다) ---
    xs = [int(s) for s in kv["DimSize"].replace(',', ' ').split()]
    if len(xs) < 3:
        raise ValueError("Invalid DimSize")
    dim_x, dim_y, dim_z = xs[0], xs[1], xs[2]

    if "ElementSpacing" in kv:
        sp = [float(s) for s in kv["ElementSpacing"].replace(',', ' ').split()]
        if len(sp) >= 3:
            spa_x, spa_y, spa_z = sp[0], sp[1], sp[2]
        else:
            spa_x = spa_y = spa_z = 1.0
    else:
        spa_x = spa_y = spa_z = 1.0

    et = kv["ElementType"].strip().upper()
    if et not in _MET_TO_NP:
        raise ValueError(f"Unsupported ElementType: {et}")
    dtype = _MET_TO_NP[et]
    # --- (중요: 여기까지 원본 코드 그대로 유지) ---

    endian_msb = str(kv.get("BinaryDataByteOrderMSB", "False")).strip().lower() in ("true","1","yes")
    compressed = str(kv.get("CompressedData", "False")).strip().lower() in ("true","1","yes")
    if kv["ElementDataFile"] == "LOCAL":
        raise ValueError("Inline MHA (LOCAL) not supported. Use .mhd + .raw.")

    # ----------------------------------------------------
    # ⭐ 핵심 수정: RAW 파일 경로 불일치 문제 해결 및 자동 수정
    # ----------------------------------------------------
    mhd_dir = os.path.dirname(path_mhd)
    mhd_base_name, _ = os.path.splitext(os.path.basename(path_mhd))
    
    # 1. MHD 파일에 기록된 경로를 사용합니다.
    raw_filename_in_mhd = kv["ElementDataFile"]
    data_path = os.path.join(mhd_dir, raw_filename_in_mhd)
    
    # 2. RAW 파일 존재 여부 확인
    raw_file_found = os.path.exists(data_path)
    
    # 3. 파일이 존재하지 않으면, Fallback 경로를 시도합니다.
    should_update_mhd = False
    if not raw_file_found:
        # Fallback 경로: MHD 파일과 이름이 동일한 .raw 파일을 찾습니다.
        new_raw_filename = mhd_base_name + ".raw"
        data_path_fallback = os.path.join(mhd_dir, new_raw_filename)

        if os.path.exists(data_path_fallback):
            data_path = data_path_fallback
            should_update_mhd = True
            print(f"INFO: RAW file not found by MHD record ('{raw_filename_in_mhd}').")
            print(f"INFO: Using fallback file: '{new_raw_filename}' and updating MHD.")
        else:
            # Fallback도 실패: 로더가 실패하도록 원래 경로를 유지합니다.
            pass

    # 4. Fallback으로 로드에 성공했고, MHD 파일의 기록을 업데이트해야 하는 경우
    if should_update_mhd:
        # MHD 파일을 다시 저장할 헤더를 준비합니다.
        new_raw_filename = os.path.basename(data_path)
        new_header_lines = []
        
        # ElementDataFile 항목을 찾아서 새 이름으로 대체합니다.
        # 다른 모든 헤더 항목은 그대로 유지합니다.
        for ln in lines:
            line = ln.strip()
            if line.startswith("ElementDataFile"):
                new_header_lines.append(f"ElementDataFile = {new_raw_filename}")
            else:
                new_header_lines.append(ln.rstrip())
        
        # 파일 시스템에 저장
        try:
            with open(path_mhd, "w", encoding="utf-8") as f: 
                f.write("\n".join(new_header_lines) + "\n")
            print(f"INFO: Successfully updated ElementDataFile in {os.path.basename(path_mhd)}")
        except Exception as e:
            print(f"WARNING: Could not update MHD file: {e}")

    # ----------------------------------------------------
    # 최종 결과 반환
    # ----------------------------------------------------
    return {
        "dim_x": dim_x, "dim_y": dim_y, "dim_z": dim_z,
        "spa_x": float(spa_x), "spa_y": float(spa_y), "spa_z": float(spa_z),
        "dtype": dtype, "msb": bool(endian_msb),
        "data_path": data_path,
        "element_type": et,
        "compressed": bool(compressed),
    }


def _endianness_matches(msb_flag: bool) -> bool:
    """Return True if file byte order == host byte order."""
    host_le = np.little_endian
    file_le = (not msb_flag)
    return (host_le and file_le) or ((not host_le) and (not file_le))

def _compute_decimate_factor(z, y, x, max_ram_gb, bytes_per_voxel=2):
    import math
    max_bytes = float(max_ram_gb) * (1024**3)
    full_bytes = float(z) * float(y) * float(x) * bytes_per_voxel
    if full_bytes <= max_bytes:
        return 1
    r = full_bytes / max_bytes
    ds = int(math.ceil(r ** (1.0/3.0)))
    return max(2, min(ds, 16))

def _decimate_nn_from_file(path, dtype, msb, dim_x, dim_y, dim_z, ds=2, use_memmap=True):
    """디스크에서 작은 창만 매핑해 최근접 다운샘플(메모리 소모 극소화). 반환 float32 LOD."""
    dt = np.dtype(dtype).newbyteorder('>' if msb else '<')
    Zout = (dim_z + ds - 1) // ds
    Yout = (dim_y + ds - 1) // ds
    Xout = (dim_x + ds - 1) // ds
    out = np.zeros((Zout, Yout, Xout), dtype=np.float32)

    item = dt.itemsize
    step_z = max(ds, min(dim_z, ds * 64))
    for z0 in range(0, dim_z, step_z):
        k = min(step_z, dim_z - z0)
        off = (z0 * dim_y * dim_x) * item
        mm = np.memmap(path, dtype=dt, mode='r', offset=off, shape=(k, dim_y, dim_x), order='C')
        sub = mm[::ds, ::ds, ::ds].astype(np.float32, copy=False)
        oz0 = z0 // ds
        out[oz0:oz0+sub.shape[0], :sub.shape[1], :sub.shape[2]] = sub
        del mm
    return out

def _load_mhd_volume(path_mhd, prefer_memmap=True):
    """MHD+RAW 로더: zero-copy → 스케일 → (실패 시) 디스크 LOD 다운샘플."""
    info = _parse_mhd(path_mhd)
    if info["compressed"]:
        raise ValueError("CompressedData=True is not supported by this loader.")

    x, y, z = info["dim_x"], info["dim_y"], info["dim_z"]
    shape = (z, y, x)
    io_mode = "fromfile_scaled"

    try:
        if prefer_memmap and info["element_type"] == "MET_USHORT" and _endianness_matches(info["msb"]):
            vol_u16 = np.memmap(info["data_path"], dtype=np.uint16, mode='r', shape=shape, order='C')
            io_mode = "memmap_zero_copy"
        else:
            dt = np.dtype(info["dtype"]).newbyteorder('>' if info["msb"] else '<')
            mm = np.memmap(info["data_path"], dtype=dt, mode='r', shape=shape, order='C')
            if mm.dtype == np.uint16 and _endianness_matches(info["msb"]):
                vol_u16 = mm
                io_mode = "memmap_zero_copy"
            else:
                sample = mm[::max(1, z//256), ::max(1, y//256), ::max(1, x//256)].astype(np.float32, copy=False).ravel()
                vmax = float(np.percentile(sample, 99.9)) if sample.size>0 else float(np.max(mm.astype(np.float32)))
                if vmax <= 0: vmax = 1.0
                vol_u16 = np.clip((mm.astype(np.float32) / vmax) * 65535.0, 0, 65535).astype(np.uint16)
                io_mode = "memmap_scaled"
    except OSError:
        ds = _compute_decimate_factor(z, y, x, FALLBACK_MAX_RAM_GB, bytes_per_voxel=2)
        dec = _decimate_nn_from_file(info["data_path"], info["dtype"], info["msb"], x, y, z, ds=ds, use_memmap=True)
        if info["element_type"] == "MET_USHORT" and _endianness_matches(info["msb"]):
            vol_u16 = dec.astype(np.uint16, copy=False)
        else:
            vmax = float(np.percentile(dec, 99.9)) if dec.size>0 else float(np.max(dec))
            if vmax <= 0: vmax = 1.0
            vol_u16 = np.clip((dec / vmax) * 65535.0, 0, 65535).astype(np.uint16)
        io_mode = f"memmap_decimated_nn(ds={ds})"

    meta = {
        "vol_dim_z_y_x": [int(vol_u16.shape[0]), int(vol_u16.shape[1]), int(vol_u16.shape[2])],
        "vox_mm_z_y_x":  [float(info["spa_z"]), float(info["spa_y"]), float(info["spa_x"])],
        "element_type":  info["element_type"],
        "BinaryDataByteOrderMSB": bool(info["msb"]),
        "ElementDataFile": os.path.basename(info["data_path"]),
        "mode": "volume(mhd)",
        "io": io_mode,
    }
    if "memmap_decimated_nn" in io_mode:
        ds_val = int(io_mode.split("ds=")[-1].rstrip(")"))
        meta["vox_mm_z_y_x"] = [
            float(info["spa_z"])*ds_val,
            float(info["spa_y"])*ds_val,
            float(info["spa_x"])*ds_val,
        ]
    return vol_u16, meta

def _prompt_raw_params(path_raw):
    """RAW만 있을 때 메타를 사용자에게 입력받음."""
    base = os.path.basename(path_raw)
    dims, ok = QtWidgets.QInputDialog.getText(
        None, "RAW dims", f"{base}\nEnter DimSize as 'X Y Z' (e.g., 512 512 512):", text="512 512 512"
    )
    if not ok: raise RuntimeError("User cancelled.")
    x, y, z = [int(s) for s in dims.strip().split()]

    spac, ok = QtWidgets.QInputDialog.getText(
        None, "Spacing (mm)", "Enter ElementSpacing as 'dx dy dz' (mm):", text="1.0 1.0 1.0"
    )
    if not ok: raise RuntimeError("User cancelled.")
    dx, dy, dz = [float(s) for s in spac.strip().split()]

    types = ["MET_USHORT","MET_UCHAR","MET_SHORT","MET_INT","MET_UINT","MET_FLOAT","MET_DOUBLE"]
    et, ok = QtWidgets.QInputDialog.getItem(None, "ElementType", "Choose RAW element type:", types, 0, False)
    if not ok: raise RuntimeError("User cancelled.")

    endian, ok = QtWidgets.QInputDialog.getItem(None, "Endianness", "BinaryDataByteOrderMSB:", ["False","True"], 0, False)
    if not ok: raise RuntimeError("User cancelled.")
    return {"dim_x":x,"dim_y":y,"dim_z":z,"spa_x":dx,"spa_y":dy,"spa_z":dz,
            "dtype": _MET_TO_NP[et], "msb": (endian=="True"), "element_type": et}

def _load_raw_with_params(path_raw, info, prefer_memmap=True):
    """RAW 단독 로더: 제로카피/스케일 → memmap 실패 시 LOD 폴백."""
    x, y, z = info["dim_x"], info["dim_y"], info["dim_z"]
    shape = (z, y, x)
    io_mode = "fromfile_scaled"

    try:
        if prefer_memmap and info.get("element_type","") == "MET_USHORT" and _endianness_matches(info["msb"]):
            vol_u16 = np.memmap(path_raw, dtype=np.uint16, mode='r', shape=shape, order='C')
            io_mode = "memmap_zero_copy"
        else:
            dt = np.dtype(info["dtype"]).newbyteorder('>' if info["msb"] else '<')
            mm = np.memmap(path_raw, dtype=dt, mode='r', shape=shape, order='C')
            if mm.dtype == np.uint16 and _endianness_matches(info["msb"]):
                vol_u16 = mm; io_mode = "memmap_zero_copy"
            else:
                sample = mm[::max(1, z//256), ::max(1, y//256), ::max(1, x//256)].astype(np.float32, copy=False).ravel()
                vmax = float(np.percentile(sample, 99.9)) if sample.size>0 else float(np.max(mm.astype(np.float32)))
                if vmax <= 0: vmax = 1.0
                vol_u16 = np.clip((mm.astype(np.float32) / vmax) * 65535.0, 0, 65535).astype(np.uint16)
                io_mode = "memmap_scaled"
    except OSError:
        ds = _compute_decimate_factor(z, y, x, FALLBACK_MAX_RAM_GB, bytes_per_voxel=2)
        dec = _decimate_nn_from_file(path_raw, info["dtype"], info["msb"], x, y, z, ds=ds, use_memmap=True)
        if info.get("element_type","") == "MET_USHORT" and _endianness_matches(info["msb"]):
            vol_u16 = dec.astype(np.uint16, copy=False)
        else:
            vmax = float(np.percentile(dec, 99.9)) if dec.size>0 else float(np.max(dec))
            if vmax <= 0: vmax = 1.0
            vol_u16 = np.clip((dec / vmax) * 65535.0, 0, 65535).astype(np.uint16)
        io_mode = f"memmap_decimated_nn(ds={ds})"

    meta = {
        "vol_dim_z_y_x": [int(vol_u16.shape[0]), int(vol_u16.shape[1]), int(vol_u16.shape[2])],
        "vox_mm_z_y_x":  [float(info["spa_z"]), float(info["spa_y"]), float(info["spa_x"])],
        "element_type":  info.get("element_type",""),
        "BinaryDataByteOrderMSB": bool(info["msb"]),
        "ElementDataFile": os.path.basename(path_raw),
        "mode": "volume(raw)",
        "io": io_mode,
    }
    if "memmap_decimated_nn" in io_mode:
        ds_val = int(io_mode.split("ds=")[-1].rstrip(")"))
        meta["vox_mm_z_y_x"] = [
            float(info["spa_z"])*ds_val,
            float(info["spa_y"])*ds_val,
            float(info["spa_x"])*ds_val,
        ]
    return vol_u16, meta

# ---------- 2D slice widgets ----------
class Slice2D(pg.GraphicsLayoutWidget):
    sigPick = QtCore.pyqtSignal(float, float)
    def __init__(self, title="Slice", parent=None):
        super().__init__(parent=parent)
        self.plot = self.addPlot()
        self.plot.setTitle(title)
        self.plot.invertY(True)
        self.plot.setAspectLocked(True)
        self.img = pg.ImageItem()
        self.plot.addItem(self.img)
        self._dragging = False
        self._ctrl = False
        self.plot.scene().sigMouseMoved.connect(self._on_move)
        self.plot.scene().sigMouseClicked.connect(self._on_click)

    def set_image(self, img_u16, lut):
        self.img.setImage(img_u16.T, autoLevels=False)
        self.img.setLookupTable(lut)
        self.plot.setRange(xRange=(0, img_u16.shape[1]), yRange=(0, img_u16.shape[0]))

    def set_crosshair(self, x, y):
        pass

    def _on_click(self, ev):
        if ev.button() == QtCore.Qt.LeftButton:
            self._ctrl = bool(QtWidgets.QApplication.keyboardModifiers() & QtCore.Qt.ControlModifier)
            self._dragging = self._ctrl
            ev.accept()

    def _on_move(self, pos):
        if not (self._dragging and self._ctrl): return
        p = self.plot.vb.mapSceneToView(pos)
        x = float(max(p.x(), 0.0))
        y = float(max(p.y(), 0.0))
        self.sigPick.emit(x, y)

# ---------- VisPy 3D volume ----------
class Volume3D(QtWidgets.QWidget):
    """
    VisPy volume with robust transfer function and edge fading.
    Controls:
      cutoff(0..1), opacity(0..1), gamma(0.5..4), step(0.2..2), iso(0..1), fade(px)
    """
    def __init__(self, vol_u16, vol_lod_u16=None, parent=None):
        super().__init__(parent)
        self.vol_full = vol_u16
        self.vol_lod  = vol_lod_u16 if (vol_lod_u16 is not None and getattr(vol_lod_u16, 'size', 0)>0) else None
        self.use_lod  = self.vol_lod is not None

        self.window, self.level = 2000.0, 300.0
        self.methods = ["translucent", "mip", "iso"]; self.method_idx = 0

        self.cutoff  = 0.60
        self.opacity = 0.08
        self.gamma   = 1.50
        self.step    = 0.80
        self.iso_t   = 0.65
        self.fade    = 18.0
        self._did_auto_preset = False

        self.canvas = scene.SceneCanvas(keys='interactive', bgcolor='black', size=(640,480), show=False)
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = scene.cameras.TurntableCamera(fov=45, azimuth=45, elevation=25,
                                                         distance=600, up='z')

        lay = QtWidgets.QVBoxLayout(self); lay.setContentsMargins(0,0,0,0)
        lay.addWidget(self.canvas.native, 1)

        ctrl = QtWidgets.QHBoxLayout()
        def _sd(label, lo, hi, val, step=0.01, dec=3):
            lab = QtWidgets.QLabel(label); sb = QtWidgets.QDoubleSpinBox()
            sb.setRange(lo, hi); sb.setSingleStep(step); sb.setDecimals(dec); sb.setValue(val)
            w = QtWidgets.QWidget(); hl = QtWidgets.QHBoxLayout(w); hl.setContentsMargins(0,0,0,0)
            hl.addWidget(lab); hl.addWidget(sb); return w, sb
        w1,self.sb_cutoff  = _sd("cutoff",  0.0, 0.9,  self.cutoff,  0.01)
        w2,self.sb_opacity = _sd("opacity", 0.0, 1.0,  self.opacity, 0.01)
        w3,self.sb_gamma   = _sd("gamma",   0.5, 4.0,  self.gamma,   0.05)
        w4,self.sb_step    = _sd("step",    0.2, 2.0,  self.step,    0.05)
        w5,self.sb_iso     = _sd("iso",     0.0, 1.0,  self.iso_t,   0.01)
        w6,self.sb_fade    = _sd("fade(px)",0.0, 64.0, self.fade,    1.0, dec=1)
        for w in (w1,w2,w3,w4,w5,w6): ctrl.addWidget(w)
        lay.addLayout(ctrl)
        
        plane_ctrl = QtWidgets.QHBoxLayout()
        self.btn_xy_plane = QtWidgets.QPushButton("XY (Red)")
        self.btn_xz_plane = QtWidgets.QPushButton("XZ (Green)")
        self.btn_yz_plane = QtWidgets.QPushButton("YZ (Blue)")
        self.btn_xy_plane.setCheckable(True)
        self.btn_xz_plane.setCheckable(True)
        self.btn_yz_plane.setCheckable(True)
        self.btn_xy_plane.setStyleSheet("QPushButton:checked { background-color: #cc0000; color: white; font-weight: bold; }")
        self.btn_xz_plane.setStyleSheet("QPushButton:checked { background-color: #00cc00; color: white; font-weight: bold; }")
        self.btn_yz_plane.setStyleSheet("QPushButton:checked { background-color: #0000cc; color: white; font-weight: bold; }")
        plane_ctrl.addWidget(self.btn_xy_plane)
        plane_ctrl.addWidget(self.btn_xz_plane)
        plane_ctrl.addWidget(self.btn_yz_plane)
        lay.addLayout(plane_ctrl)

        self.volume = None
        
        self.show_xy_plane = False
        self.show_xz_plane = False
        self.show_yz_plane = False
        self.xy_plane = None; self.xz_plane = None; self.yz_plane = None
        self.xy_outline = None; self.xz_outline = None; self.yz_outline = None
        self.xy_z = 0; self.xz_y = 0; self.yz_x = 0
        
        self._build_volume()

        for sb in (self.sb_cutoff, self.sb_opacity, self.sb_gamma, self.sb_step, self.sb_iso):
            sb.valueChanged.connect(self._update_tf_from_ui)
        self.sb_fade.valueChanged.connect(self._reupload)
        
        self.btn_xy_plane.toggled.connect(self.toggle_xy_plane)
        self.btn_xz_plane.toggled.connect(self.toggle_xz_plane)
        self.btn_yz_plane.toggled.connect(self.toggle_yz_plane)
        
        QtCore.QTimer.singleShot(200, self._update_planes)
    
    def showEvent(self, event):
        super().showEvent(event)
        if self.volume is not None:
            self.canvas.update()
            QtCore.QTimer.singleShot(50, self.canvas.update)
            QtCore.QTimer.singleShot(150, self.canvas.update)
        
    def set_plane_positions(self, xy_z, xz_y, yz_x):
        self.xy_z = xy_z
        self.xz_y = xz_y
        self.yz_x = yz_x
        if self.show_xy_plane or self.show_xz_plane or self.show_yz_plane:
            self._update_planes()
    
    def toggle_xy_plane(self, show):
        self.show_xy_plane = show
        self._update_planes()
    
    def toggle_xz_plane(self, show):
        self.show_xz_plane = show
        self._update_planes()
    
    def toggle_yz_plane(self, show):
        self.show_yz_plane = show
        self._update_planes()
    
    def _update_planes(self):
        Z, Y, X = self.vol_full.shape
        
        for attr in ['xy_plane', 'xy_outline', 'xz_plane', 'xz_outline', 'yz_plane', 'yz_outline']:
            obj = getattr(self, attr, None)
            if obj is not None:
                obj.parent = None
                setattr(self, attr, None)
        
        margin = 1.0
        
        if self.show_xy_plane:
            z_pos = self.xy_z - Z/2
            w, h = X/2 * margin, Y/2 * margin
            vertices = np.array([
                [-w, -h, z_pos], [ w, -h, z_pos], [ w,  h, z_pos], [-w,  h, z_pos]
            ], dtype=np.float32)
            faces = np.array([[0,1,2],[0,2,3]], dtype=np.uint32)
            
            self.xy_plane = scene.visuals.Mesh(
                vertices=vertices, faces=faces,
                color=(1.0, 0.0, 0.0, 0.3),
                parent=self.view.scene
            )
            self.xy_plane.set_gl_state('translucent', depth_test=False, cull_face=False)
            self.xy_plane.order = 1000
            
            self.xy_outline = scene.visuals.Line(
                pos=np.vstack([vertices, vertices[:1]]),
                color=(1.0, 0.0, 0.0, 0.9),
                width=3.0,
                parent=self.view.scene
            )
            self.xy_outline.order = 1001
        
        if self.show_xz_plane:
            y_pos = self.xz_y - Y/2
            w, d = X/2 * margin, Z/2 * margin
            vertices = np.array([
                [-w, y_pos, -d], [ w, y_pos, -d], [ w, y_pos,  d], [-w, y_pos,  d]
            ], dtype=np.float32)
            faces = np.array([[0,1,2],[0,2,3]], dtype=np.uint32)
            
            self.xz_plane = scene.visuals.Mesh(
                vertices=vertices, faces=faces,
                color=(0.0, 1.0, 0.0, 0.3),
                parent=self.view.scene
            )
            self.xz_plane.set_gl_state('translucent', depth_test=False, cull_face=False)
            self.xz_plane.order = 1000
            
            self.xz_outline = scene.visuals.Line(
                pos=np.vstack([vertices, vertices[:1]]),
                color=(0.0, 1.0, 0.0, 0.9),
                width=3.0,
                parent=self.view.scene
            )
            self.xz_outline.order = 1001
        
        if self.show_yz_plane:
            x_pos = self.yz_x - X/2
            h, d = Y/2 * margin, Z/2 * margin
            vertices = np.array([
                [x_pos, -h, -d], [x_pos,  h, -d], [x_pos,  h,  d], [x_pos, -h,  d]
            ], dtype=np.float32)
            faces = np.array([[0,1,2],[0,2,3]], dtype=np.uint32)
            
            self.yz_plane = scene.visuals.Mesh(
                vertices=vertices, faces=faces,
                color=(0.0, 0.0, 1.0, 0.3),
                parent=self.view.scene
            )
            self.yz_plane.set_gl_state('translucent', depth_test=False, cull_face=False)
            self.yz_plane.order = 1000
            
            self.yz_outline = scene.visuals.Line(
                pos=np.vstack([vertices, vertices[:1]]),
                color=(0.0, 0.0, 1.0, 0.9),
                width=3.0,
                parent=self.view.scene
            )
            self.yz_outline.order = 1001
        
        self.canvas.update()

    def current(self):
        return self.vol_lod if (self.use_lod and self.vol_lod is not None) else self.vol_full

    def _edge_mask(self, shape, width):
        if width <= 0: return 1.0
        Z, Y, X = shape
        w = int(min(width, X//2, Y//2, Z//2))
        if w <= 0: return 1.0
        def hann1(n, w):
            win = np.ones(n, np.float32)
            hw = np.hanning(w*2).astype(np.float32)
            win[:w]  = hw[:w]
            win[-w:] = hw[-w:]
            return win
        mz = hann1(Z, w)[:,None,None]
        my = hann1(Y, w)[None,:,None]
        mx = hann1(X, w)[None,None,:]
        m = (mz*my*mx)
        return (m / m.max()).astype(np.float32)

    def _norm_f32(self, src):
        lo = float(self.level - self.window/2.0)
        hi = float(self.level + self.window/2.0)
        v = (src.astype(np.float32) - lo) / max(hi-lo, 1e-6)
        v = np.clip(v, 0.0, 1.0)
        if self.fade > 0:
            v *= self._edge_mask(src.shape, self.fade)
        return v

    def _make_colormap(self):
        xs = np.linspace(0.0, 1.0, 256).astype(np.float32)
        a = np.clip((xs - self.cutoff) / max(1e-6, 1.0 - self.cutoff), 0, 1)
        a = (a ** self.gamma) * self.opacity
        rgb = xs[:, None].repeat(3, axis=1)
        rgba = np.c_[rgb, a]
        return Colormap(rgba)

    def _auto_preset_from_volf(self, volf):
        if self._did_auto_preset:
            return
        v = volf.ravel(); v = v[v > 0]
        if v.size < 1024:
            self._did_auto_preset = True
            return
        q70, q75 = np.quantile(v, [0.70, 0.75])
        self.cutoff = float(np.clip(q70, 0.45, 0.85))
        self.iso_t  = float(np.clip(q75, 0.10, 0.95))
        self.opacity = 0.09; self.gamma = 1.50; self.step = 0.80
        self.sb_cutoff.setValue(self.cutoff)
        self.sb_opacity.setValue(self.opacity)
        self.sb_gamma.setValue(self.gamma)
        self.sb_step.setValue(self.step)
        self.sb_iso.setValue(self.iso_t)
        self._did_auto_preset = True

    def _build_volume(self):
        if self.volume is not None:
            self.volume.parent = None
            self.volume = None
        volf = self._norm_f32(self.current())
        self._auto_preset_from_volf(volf)
        self.volume = scene.visuals.Volume(
            volf, clim=(0,1), method=self.methods[self.method_idx],
            parent=self.view.scene, interpolation='linear'
        )
        self.volume.cmap = self._make_colormap()
        try:
            self.volume.relative_step_size = float(self.step)
        except Exception:
            pass
        if self.methods[self.method_idx] == "iso":
            self.volume.threshold = int(np.clip(self.iso_t, 0, 1)*255)
        
        Z, Y, X = volf.shape
        self.volume.transform = scene.transforms.STTransform(
            translate=(-X/2, -Y/2, -Z/2)
        )
        self.view.camera.distance = max(X, Y, Z) * 1.5
        
        self._update_planes()
        
        self.canvas.update()
        self.canvas.show()
        QtCore.QTimer.singleShot(100, self.canvas.update)

    def _reupload(self, *_):
        self.fade = float(self.sb_fade.value())
        volf = self._norm_f32(self.current())
        try:
            self.volume.set_data(volf)
            self.volume.clim = (0,1)
        except Exception:
            self._build_volume()
        self._update_tf_from_ui()

    def _update_tf_from_ui(self, *_):
        self.cutoff  = float(self.sb_cutoff.value())
        self.opacity = float(self.sb_opacity.value())
        self.gamma   = float(self.sb_gamma.value())
        self.step    = float(self.sb_step.value())
        self.iso_t   = float(self.sb_iso.value())
        try:
            self.volume.relative_step_size = float(self.step)
        except Exception:
            pass
        if self.methods[self.method_idx] == "iso":
            self.volume.threshold = int(np.clip(self.iso_t, 0, 1)*255)
        try:
            self.volume.cmap = self._make_colormap()
            self.canvas.update()
        except Exception:
            self._build_volume()

    def set_wl(self, w, l):
        self.window, self.level = float(w), float(l)
        self._reupload()

    def set_mode(self, name):
        if name in self.methods:
            self.method_idx = self.methods.index(name)
            self._build_volume()

    def toggle_lod(self):
        if self.vol_lod is not None:
            self.use_lod = not self.use_lod
            self._build_volume()

# ---------- Plane gizmo ----------
def _cube_vertices_faces():
    V = np.array([
        [-1,-1,-1], [ 1,-1,-1], [ 1, 1,-1], [-1, 1,-1],
        [-1,-1, 1], [ 1,-1, 1], [ 1, 1, 1], [-1, 1, 1],
    ], dtype=np.float32)
    F = np.array([
        [0,1,2],[0,2,3],[4,5,6],[4,6,7],
        [0,1,5],[0,5,4],[1,2,6],[1,6,5],
        [2,3,7],[2,7,6],[3,0,4],[3,4,7],
    ], dtype=np.uint32)
    E = np.array([
        [0,1],[1,2],[2,3],[3,0],
        [4,5],[5,6],[6,7],[7,4],
        [0,4],[1,5],[2,6],[3,7]
    ], dtype=np.uint32)
    return V, F, E

class PlaneGizmo(QtWidgets.QWidget):
    planeChanged = QtCore.pyqtSignal(float,float,float,float,float,float,float)
    def __init__(self, parent=None):
        super().__init__(parent)
        self.yaw=self.pitch=self.roll=0.0
        self.thickness=0.0
        self.translate_x=0.0
        self.translate_y=0.0
        self.translate_z=0.0
        
        lay = QtWidgets.QVBoxLayout(self); lay.setContentsMargins(0,0,0,0)
        
        # ★ 상태 정보 라벨 추가
        self.lbl_info = QtWidgets.QLabel()
        self.lbl_info.setStyleSheet("""
            QLabel { 
                background-color: #222; 
                color: #0cf; 
                padding: 6px; 
                font-family: monospace; 
                font-size: 11px;
                border: 1px solid #444;
                border-radius: 3px;
            }
        """)
        self.lbl_info.setAlignment(QtCore.Qt.AlignLeft)
        lay.addWidget(self.lbl_info)
        
        self.canvas = scene.SceneCanvas(bgcolor="#111", size=(320,240), show=False)
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = scene.cameras.TurntableCamera(fov=30, azimuth=20, elevation=25, distance=4)
        lay.addWidget(self.canvas.native, 1)

        V,F,E = _cube_vertices_faces()
        self.cube = scene.visuals.Mesh(vertices=V, faces=F, color=(0.3,0.3,0.35,0.25), parent=self.view.scene)
        pos = np.vstack([np.vstack([V[i], V[j]]) for (i,j) in E])
        self.cube_edges = scene.visuals.Line(pos=pos, color=(0.8,0.8,0.9,0.6), connect='segments', parent=self.view.scene)

        P = np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]], dtype=np.float32) * 1.8
        self.plane = scene.visuals.Mesh(vertices=P, faces=np.array([[0,1,2],[0,2,3]], dtype=np.uint32),
                                        color=(0.2,0.6,1.0,0.45), parent=self.view.scene)
        self.outline = scene.visuals.Line(pos=np.vstack([P,P[:1]]), color=(0.5,0.8,1,1), width=2.5, parent=self.view.scene)

        self.canvas.events.mouse_press.connect(self._on_press)
        self.canvas.events.mouse_move.connect(self._on_move)
        self.canvas.events.mouse_wheel.connect(self._on_wheel)
        self.canvas.events.key_press.connect(self._on_key_press)
        self._drag=False
        self._last=None
        self._update_plane()
        self._update_info()  # ★ 초기 정보 표시

    def _update_info(self):
        """★ 상태 정보 업데이트"""
        info_text = (
            f"<b>Thickness:</b> {self.thickness:.1f} voxels<br>"
            f"<b>Rotation:</b> Y={self.yaw:.1f}° P={self.pitch:.1f}° R={self.roll:.1f}°<br>"
            f"<b>Translate:</b> X={self.translate_x:.2f} Y={self.translate_y:.2f} Z={self.translate_z:.2f}"
        )
        self.lbl_info.setText(info_text)

    def _on_press(self, ev):
        if ev.button == 1:
            self._drag=True
            self._last=ev.pos

    def _on_move(self, ev):
        if not (self._drag and self._last is not None): return
        dx = ev.pos[0]-self._last[0]; dy = ev.pos[1]-self._last[1]
        mods = QtWidgets.QApplication.keyboardModifiers()
        if mods & QtCore.Qt.ShiftModifier: self.roll += dx*0.4
        else: self.yaw += dx*0.5; self.pitch += dy*0.5
        self._last=ev.pos
        self._update_plane()
        self._update_info()  # ★
        self.planeChanged.emit(self.yaw, self.pitch, self.roll, self.thickness,
                              self.translate_x, self.translate_y, self.translate_z)
    
    def _on_key_press(self, ev):
        step = 0.1
        moved = False
        
        if ev.key == 'W' or ev.key == 'w':
            self.translate_y += step
            moved = True
        elif ev.key == 'S' or ev.key == 's':
            self.translate_y -= step
            moved = True
        elif ev.key == 'A' or ev.key == 'a':
            self.translate_x -= step
            moved = True
        elif ev.key == 'D' or ev.key == 'd':
            self.translate_x += step
            moved = True
        elif ev.key == 'Q' or ev.key == 'q':
            self.translate_z += step
            moved = True
        elif ev.key == 'E' or ev.key == 'e':
            self.translate_z -= step
            moved = True
        
        if moved:
            self._update_plane()
            self._update_info()  # ★
            self.planeChanged.emit(self.yaw, self.pitch, self.roll, self.thickness,
                                  self.translate_x, self.translate_y, self.translate_z)

    def _on_wheel(self, ev):
        self.thickness = float(np.clip(self.thickness + (1 if ev.delta[1]>0 else -1), 0.0, 20.0))
        self._update_plane()
        self._update_info()  # ★
        self.planeChanged.emit(self.yaw, self.pitch, self.roll, self.thickness,
                              self.translate_x, self.translate_y, self.translate_z)

    def _update_plane(self):
        R = rotation_matrix(self.yaw, self.pitch, self.roll)
        P = np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]], dtype=np.float32)
        P = (R @ P.T).T * 1.8
        P[:, 0] += self.translate_x
        P[:, 1] += self.translate_y
        P[:, 2] += self.translate_z
        self.plane.set_data(vertices=P, faces=np.array([[0,1,2],[0,2,3]], dtype=np.uint32))
        self.outline.set_data(pos=np.vstack([P,P[:1]]))
        self.canvas.update()

# ---------- Main window ----------
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, vol_u16, meta, vol_ds=None, ds_step=1, npz_path=""):
        super().__init__()
        self.setWindowTitle("CBCT Viewer — Independent 3D + Ortho + Oblique")
        self.resize(1600, 950)

        if isinstance(meta, (str, bytes)):
            try: self.meta = json.loads(meta)
            except Exception: self.meta = {}
        elif isinstance(meta, dict): self.meta = dict(meta)
        else: self.meta = {}

        self.vol = vol_u16
        self.vol_ds = vol_ds if (vol_ds is not None and getattr(vol_ds, 'size', 0)>0) else None
        self.ds_step = int(ds_step) if ds_step else 1
        self.Z,self.Y,self.X = self.vol.shape

        self.window = float(self.meta.get("wl_window", 2000.0))
        self.level  = float(self.meta.get("wl_level",  300.0))
        self.lut = self._make_lut(self.window,self.level)

        self.ax_z = self.Z//2;   self.ax_cx, self.ax_cy = self.X/2, self.Y/2
        self.co_y = self.Y//2;   self.co_cx, self.co_cz = self.X/2, self.Z/2
        self.sa_x = self.X//2;   self.sa_cy, self.sa_cz = self.Y/2, self.Z/2
        self.ob_cx, self.ob_cy, self.ob_cz = self.X/2, self.Y/2, self.Z/2
        self.yaw=self.pitch=self.roll=0.0
        self.thickness=0.0
        self.translate_x=self.translate_y=self.translate_z=0.0
        self.out_w=512; self.out_h=512; self.px_u=1.0; self.px_v=1.0

        central = QtWidgets.QWidget(); self.setCentralWidget(central)
        grid = QtWidgets.QGridLayout(central); grid.setContentsMargins(6,6,6,6); grid.setHorizontalSpacing(8); grid.setVerticalSpacing(6)

        self.w3d = Volume3D(self.vol, vol_lod_u16=self.vol_ds)
        grid.addWidget(self.w3d, 0, 0)
        
        self.obq = Slice2D("Oblique Slice")
        grid.addWidget(self.obq, 0, 1)

        giz_lay = QtWidgets.QVBoxLayout()
        self.gizmo = PlaneGizmo(); giz_lay.addWidget(self.gizmo, 1)
        
        hb = QtWidgets.QHBoxLayout()
        self.btn_reset_plane = QtWidgets.QPushButton("Reset Plane")
        self.btn_mode = QtWidgets.QPushButton("Mode: translucent")
        self.btn_lod  = QtWidgets.QPushButton("Use LOD")
        hb.addWidget(self.btn_reset_plane); hb.addWidget(self.btn_mode); hb.addWidget(self.btn_lod)
        wtmp = QtWidgets.QWidget(); wtmp.setLayout(hb); giz_lay.addWidget(wtmp, 0)
        
        wright = QtWidgets.QWidget(); wright.setLayout(giz_lay); grid.addWidget(wright, 0, 2)

        self.ax = Slice2D("XY plane");   grid.addWidget(self.ax, 1, 0)
        self.co = Slice2D("XZ plane");   grid.addWidget(self.co, 1, 1)
        self.sa = Slice2D("YZ plane");   grid.addWidget(self.sa, 1, 2)

        self.sld_ax = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.sld_ax.setRange(0, self.Z-1); self.sld_ax.setValue(self.ax_z)
        self.sld_co = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.sld_co.setRange(0, self.Y-1); self.sld_co.setValue(self.co_y)
        self.sld_sa = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.sld_sa.setRange(0, self.X-1); self.sld_sa.setValue(self.sa_x)
        self.sld_ax.setToolTip("Axial: Z index"); self.sld_co.setToolTip("Coronal: Y index"); self.sld_sa.setToolTip("Sagittal: X index")
        grid.addWidget(self.sld_ax, 2, 0)
        grid.addWidget(self.sld_co, 2, 1)
        grid.addWidget(self.sld_sa, 2, 2)

        tb = QtWidgets.QToolBar("WL"); self.addToolBar(QtCore.Qt.TopToolBarArea, tb)
        self.spinW = QtWidgets.QDoubleSpinBox(); self.spinW.setPrefix("W: "); self.spinW.setRange(1,1e9); self.spinW.setValue(self.window)
        self.spinL = QtWidgets.QDoubleSpinBox(); self.spinL.setPrefix("L: "); self.spinL.setRange(-1e9,1e9); self.spinL.setValue(self.level)
        tb.addWidget(self.spinW); tb.addWidget(self.spinL)
        
        tb.addSeparator()
        tb.addWidget(QtWidgets.QLabel(" Presets: "))
        self.preset_toolbar = tb

        parts=[]
        if npz_path: parts.append(os.path.basename(npz_path))
        for k in ("mode","io","num_projections","vol_dim_z_y_x","vox_mm_z_y_x","sod_mm","sdd_mm","px_u_mm","px_v_mm"):
            if k in self.meta: parts.append(f"{k}={self.meta[k]}")
        self.statusBar().showMessage(" | ".join(parts))

        self.spinW.valueChanged.connect(self._on_wl)
        self.spinL.valueChanged.connect(self._on_wl)
        self.btn_lod.clicked.connect(self._toggle_lod)
        self.btn_reset_plane.clicked.connect(self._reset_plane)
        self.btn_mode.clicked.connect(self._toggle_mode)
        self.gizmo.planeChanged.connect(self._on_plane_changed)

        self.ax.sigPick.connect(self._pick_ax)
        self.co.sigPick.connect(self._pick_co)
        self.sa.sigPick.connect(self._pick_sa)

        self.sld_ax.valueChanged.connect(self._on_ax_slider)
        self.sld_co.valueChanged.connect(self._on_co_slider)
        self.sld_sa.valueChanged.connect(self._on_sa_slider)

        w_auto, l_auto = robust_wl_from_volume(self.vol, ignore_zeros=True)
        self.spinW.setValue(w_auto)
        self.spinL.setValue(l_auto)
        
        self._update_presets_relative(w_auto, l_auto)

        self._refresh_all()
        
        self.w3d.set_plane_positions(self.ax_z, self.co_y, self.sa_x)

    def _make_lut(self, window, level):
        lo,hi = wl_to_levels(window, level)
        rng = np.linspace(0, 65535, 256, dtype=np.float32)
        lut = np.clip((rng - lo) * (255.0 / max(hi - lo, 1e-6)), 0, 255).astype(np.uint8)
        return np.stack([lut,lut,lut], axis=1)

    def _on_wl(self, _=None):
        self.window=self.spinW.value(); self.level=self.spinL.value()
        self.lut=self._make_lut(self.window,self.level)
        self.w3d.set_wl(self.window,self.level)
        self._refresh_slices(); self._refresh_oblique()
    
    def _apply_preset(self, window, level):
        self.spinW.setValue(window)
        self.spinL.setValue(level)
    
    def _update_presets_relative(self, base_w, base_l):
        v = self.vol.astype(np.float32).ravel()
        v = v[v > 0]
        if v.size == 0:
            return
        
        vmin, vmax = float(np.min(v)), float(np.max(v))
        vrange = vmax - vmin
        
        self.wl_presets = {
            "Full Range": (vrange * 1.2, (vmax + vmin) / 2),
            "High Density": (base_w * 2.0, base_l * 1.5),
            "Medium": (base_w, base_l),
            "Low Density": (base_w * 0.6, base_l * 0.5),
            "Very Low": (base_w * 0.5, base_l * 0.2),
            "Defect": (base_w * 0.7, vmin + vrange * 0.3),
            "Sharp": (base_w * 0.5, base_l),
            "Smooth": (base_w * 1.5, base_l),
        }
        
        for name, (w, l) in self.wl_presets.items():
            btn = QtWidgets.QPushButton(name)
            btn.setToolTip(f"W={w:.0f}, L={l:.0f}")
            btn.clicked.connect(lambda checked, w=w, l=l: self._apply_preset(w, l))
            self.preset_toolbar.addWidget(btn)
        
        print(f"[Info] Data range: {vmin:.1f} ~ {vmax:.1f}")
        print(f"[Info] Auto W/L: W={base_w:.1f}, L={base_l:.1f}")
        print(f"[Info] Presets created based on data range")

    def _toggle_mode(self):
        cur = self.btn_mode.text().split(":")[-1].strip()
        nxt = {"translucent":"mip", "mip":"iso", "iso":"translucent"}[cur]
        self.btn_mode.setText(f"Mode: {nxt}"); self.w3d.set_mode(nxt)

    def _toggle_lod(self): self.w3d.toggle_lod()

    def _reset_plane(self):
        self.yaw=self.pitch=self.roll=self.thickness=0.0
        self.translate_x=self.translate_y=self.translate_z=0.0
        self.gizmo.yaw=self.gizmo.pitch=self.gizmo.roll=self.gizmo.thickness=0.0
        self.gizmo.translate_x=self.gizmo.translate_y=self.gizmo.translate_z=0.0
        self.gizmo._update_plane()
        self.gizmo._update_info()  # ★
        self._refresh_oblique()

    def _on_plane_changed(self, yaw, pitch, roll, thickness, tx, ty, tz):
        self.yaw=float(yaw)
        self.pitch=float(pitch)
        self.roll=float(roll)
        self.thickness=float(thickness)
        self.translate_x=float(tx)
        self.translate_y=float(ty)
        self.translate_z=float(tz)
        self._refresh_oblique()

    def _pick_ax(self, x,y):
        self.ax_cx = float(np.clip(x, 0, self.X-1))
        self.ax_cy = float(np.clip(y, 0, self.Y-1))
        self._refresh_ax()

    def _pick_co(self, x,z):
        self.co_cx = float(np.clip(x, 0, self.X-1))
        self.co_cz = float(np.clip(z, 0, self.Z-1))
        self._refresh_co()

    def _pick_sa(self, y,z):
        self.sa_cy = float(np.clip(y, 0, self.Y-1))
        self.sa_cz = float(np.clip(z, 0, self.Z-1))
        self._refresh_sa()

    def _on_ax_slider(self, v):
        self.ax_z = int(v)
        self._refresh_ax()
        self.w3d.set_plane_positions(self.ax_z, self.co_y, self.sa_x)
    
    def _on_co_slider(self, v):
        self.co_y = int(v)
        self._refresh_co()
        self.w3d.set_plane_positions(self.ax_z, self.co_y, self.sa_x)
    
    def _on_sa_slider(self, v):
        self.sa_x = int(v)
        self._refresh_sa()
        self.w3d.set_plane_positions(self.ax_z, self.co_y, self.sa_x)

    def _refresh_ax(self):
        img = self.vol[int(np.clip(self.ax_z,0,self.Z-1)), :, :]
        self.ax.set_image(img, self.lut); self.ax.set_crosshair(self.ax_cx, self.ax_cy)

    def _refresh_co(self):
        img = self.vol[:, int(np.clip(self.co_y,0,self.Y-1)), :]
        self.co.set_image(img, self.lut); self.co.set_crosshair(self.co_cx, self.co_cz)

    def _refresh_sa(self):
        img = self.vol[:, :, int(np.clip(self.sa_x,0,self.X-1))]
        self.sa.set_image(img, self.lut); self.sa.set_crosshair(self.sa_cy, self.sa_cz)

    def _refresh_slices(self):
        self._refresh_ax(); self._refresh_co(); self._refresh_sa()

    def _refresh_oblique(self):
        scale_x = self.X / 2.0
        scale_y = self.Y / 2.0
        scale_z = self.Z / 2.0
        
        center_x = self.ob_cx + self.translate_x * scale_x
        center_y = self.ob_cy + self.translate_y * scale_y
        center_z = self.ob_cz + self.translate_z * scale_z
        
        img = reslice_oblique(self.vol, (center_x, center_y, center_z),
                              yaw=self.yaw, pitch=self.pitch, roll=self.roll,
                              out_w=self.out_w, out_h=self.out_h,
                              px_u=self.px_u, px_v=self.px_v,
                              thickness=self.thickness, mode="mean")
        self.obq.set_image(img, self.lut)

    def _refresh_all(self):
        self._refresh_slices(); self._refresh_oblique()

# ---------- entry ----------
def main():
    pg.setConfigOptions(imageAxisOrder="row-major")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)

    path = sys.argv[1] if (len(sys.argv)>1 and os.path.isfile(sys.argv[1])) else pick_file_dialog()
    if not path:
        print("No file chosen."); return

    ext = os.path.splitext(path)[1].lower()
    vol = None; meta = {}; vol_ds=None; ds_step=1

    if ext == ".mhd":
        vol, meta_mhd = _load_mhd_volume(path, prefer_memmap=True)
        meta.update(meta_mhd)

    elif ext == ".raw":
        stem = os.path.splitext(path)[0]
        mhd_guess = stem + ".mhd"
        if os.path.isfile(mhd_guess):
            vol, meta_mhd = _load_mhd_volume(mhd_guess, prefer_memmap=True)
            meta.update(meta_mhd)
        else:
            info = _prompt_raw_params(path)
            vol, meta_raw = _load_raw_with_params(path, info, prefer_memmap=True)

            meta.update(meta_raw)

    elif ext == ".mha":
        QtWidgets.QMessageBox.critical(None, "Unsupported", ".mha (inline data) is not supported in this viewer.\nUse .mhd + .raw.")
        return
    else:
        QtWidgets.QMessageBox.critical(None, "Unsupported", f"Unsupported file type: {ext}")
        return

    win = MainWindow(vol, meta, vol_ds=vol_ds, ds_step=ds_step, npz_path=path)
    win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()