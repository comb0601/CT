import os, sys, json, gc, math
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "8")

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt

# --------------------------- Utilities ---------------------------

DT_MAP = {
    "u1": np.uint8, "uint8": np.uint8, "i1": np.int8, "int8": np.int8,
    "u2": np.uint16, "u16": np.uint16, "uint16": np.uint16, "ushort": np.uint16,
    "i2": np.int16, "int16": np.int16, "short": np.int16,
    "u4": np.uint32, "int32": np.int32, "i4": np.int32, "uint32": np.uint32,
    "f4": np.float32, "float32": np.float32, "f8": np.float64, "float64": np.float64,
}

def discover_numeric_files(folder):
    files = [f for f in os.listdir(folder) if os.path.splitext(f)[0].isdigit()]
    files.sort(key=lambda x: int(os.path.splitext(x)[0]))
    return files

def load_raw_image(path, width, height, dtype_str="uint16", little_endian=True, header_skip=0):
    if dtype_str not in DT_MAP: raise ValueError(f"Unsupported dtype '{dtype_str}'")
    dt = np.dtype(DT_MAP[dtype_str]).newbyteorder("<" if little_endian else ">")
    with open(path, 'rb') as f:
        if header_skip: f.seek(int(header_skip), os.SEEK_SET)
        arr = np.fromfile(f, dtype=dt, count=width*height)
    if arr.size != width*height:
        raise ValueError(f"{os.path.basename(path)} expected {width*height}, got {arr.size}")
    return arr.reshape(height, width)

def apply_border_crop(img, crop):
    t,r,b,l = crop; h,w = img.shape
    y0,y1 = int(max(0,t)), int(max(0,h-b)); x0,x1 = int(max(0,l)), int(max(0,w-r))
    if y0>=y1 or x0>=x1: return img
    return img[y0:y1, x0:x1]

def estimate_I0_per_proj(img, band=24, q=99.5):
    h,w = img.shape
    band = int(max(1, min(band, min(h//4, w//4))))
    border = np.concatenate([img[:band,:].ravel(), img[-band:,:].ravel(), img[:,:band].ravel(), img[:,-band:].ravel()])
    return max(1.0, float(np.percentile(border, q)))

def apply_bhc(raw_u16, mode='off', gamma=1.0, poly=None):
    if mode == 'off' or raw_u16.size == 0: return raw_u16
    x = raw_u16.astype(np.float32); m = float(np.max(x)) or 1.0
    if mode == 'gamma':
        y = np.power(np.clip(x/m,0,1), float(gamma)) * m
        return y.astype(np.uint16)
    if mode == 'poly' and poly:
        y = np.zeros_like(x, dtype=np.float32); xp = np.ones_like(x, dtype=np.float32)
        for a in poly: y += float(a)*xp; xp *= x
        return np.clip(y,0,65535).astype(np.uint16)
    return raw_u16

def _ramp_filter_1d(U, du, kind='ram-lak'):
    f = np.fft.rfftfreq(U, d=du); fmax = f[-1] if len(f)>1 else 1.0
    fn = f / max(fmax,1e-12); ramp = fn.copy()
    if kind.lower() in ('ram-lak','ramlak','ramp'): win = np.ones_like(fn)
    elif kind.lower() in ('shepp-logan','shepp','sl'): win = np.sinc(fn); win[0]=1.0
    elif kind.lower() in ('cosine','cos'): win = np.cos(np.pi*fn/2.0); win[fn>1]=0
    elif kind.lower() in ('hann','hanning'): win = 0.5*(1.0+np.cos(np.pi*fn)); win[fn>1]=0
    else: raise ValueError(f"Unknown filter kind: {kind}")
    H = ramp*win; H[0]=0.0; return H.astype(np.float32)

# --------------------------- Calibration ---------------------------

def _decode_text_auto(b: bytes) -> str:
    for enc in ('utf-16','utf-16-le','utf-8-sig','utf-8'):
        try: return b.decode(enc)
        except Exception: pass
    return b.decode('latin1', errors='ignore')

def read_calibration_table_text(path: str):
    with open(path, 'rb') as f: text = _decode_text_auto(f.read())
    lines = [ln.strip() for ln in text.replace('\r\n','\n').replace('\r','\n').split('\n') if ln.strip()]
    if not lines: raise ValueError("Empty calibration file")
    delim = '\t' if '\t' in lines[0] else (',' if ',' in lines[0] else None)
    head = [h.strip().replace('\ufeff','') for h in (lines[0].split(delim) if delim else lines[0].split())]
    def norm(s): return ''.join(c for c in s.lower() if c.isalnum())
    keys = [norm(h) for h in head]; cols = {k: [] for k in keys}
    for ln in lines[1:]:
        parts = ln.split(delim) if delim else ln.split()
        parts += [''] * (len(keys)-len(parts))
        for k,val in zip(keys,parts):
            val=val.strip()
            if val=='' or val.lower()=='nan': cols[k].append(np.nan)
            else:
                try: cols[k].append(float(val))
                except Exception:
                    try: cols[k].append(float(val.replace(',','.')))
                    except Exception: cols[k].append(np.nan)
    return {k: np.asarray(v, dtype=np.float32) for k,v in cols.items()}

def _cal_pick(d, *names):
    if d is None: return None
    for tok in names:
        tok = ''.join(c for c in tok.lower() if c.isalnum())
        for k in d.keys():
            if tok in k: return d[k]
    return None

def read_calibration_any(path: str, n_expected=None):
    """Read calibration file and extract all useful parameters"""
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.txt','.tsv','.csv'): 
        return read_calibration_table_text(path)
    if ext in ('.json', '.geojson'):
        with open(path, 'rb') as f: obj = json.loads(_decode_text_auto(f.read()))
        out={}
        for k in ('angles','angle','gantry','gantryangle','theta_deg','gantryangledeg'):
            if k in obj: out['angles']=np.asarray(obj[k], dtype=np.float32); break
        for k in ('sod','sod_mm','sodmm'):
            if k in obj: out['sod']=np.asarray(obj[k], dtype=np.float32)
        for k in ('sdd','sdd_mm','sddmm'):
            if k in obj: out['sdd']=np.asarray(obj[k], dtype=np.float32)
        for k in ('inplaneangle','inplane','planeangle'):
            if k in obj: out['inplaneangle']=np.asarray(obj[k], dtype=np.float32)
        for k in ('outofplaneangle','outofplane','outplane'):
            if k in obj: out['outofplaneangle']=np.asarray(obj[k], dtype=np.float32)
        for k in ('detectoroffset_u','detectoru','detectoruoffset'):
            if k in obj: out['detector_offset_u']=np.asarray(obj[k], dtype=np.float32)
        for k in ('detectoroffset_v','detectorv','detectorvoffset'):
            if k in obj: out['detector_offset_v']=np.asarray(obj[k], dtype=np.float32)
        for k in ('sourceoffset_u','sourceu','sourceuoffset'):
            if k in obj: out['source_offset_u']=np.asarray(obj[k], dtype=np.float32)
        for k in ('sourceoffset_v','sourcev','sourcevoffset'):
            if k in obj: out['source_offset_v']=np.asarray(obj[k], dtype=np.float32)
        if not out: raise ValueError("JSON lacks calibration data")
        return out
    if ext == '.geo':
        with open(path,'rb') as f: data=f.read()
        best=None
        for dt in ('<f4','<f8','>f4','>f8'):
            try:
                a=np.frombuffer(data,dtype=dt); a=a[np.isfinite(a)]
                c=a[(a>=-1080)&(a<=1080)]
                if c.size>64:
                    score=c.size
                    if best is None or score>best[0]: best=(score,c)
            except Exception: pass
        out={}
        if best: out['angles']=best[1].astype(np.float32)
        return out if out else {'angles':np.array([],dtype=np.float32)}
    return read_calibration_table_text(path)

# --------------------------- ASTRA ---------------------------

try:
    import astra  # type: ignore
    ASTRA_OK = True
except Exception:
    ASTRA_OK = False

def make_geoms_astra(U,V,X,Y,Z,vox_mm,px_u_mm,px_v_mm,sod_mm,sdd_mm,angles_rad,
                     z_min_mm=None, z_max_mm=None):
    if z_min_mm is None or z_max_mm is None:
        z_min_mm, z_max_mm = -(Z*vox_mm)/2.0, +(Z*vox_mm)/2.0
    vol_geom = astra.create_vol_geom(
        int(X), int(Y), int(Z),
        -(X*vox_mm)/2.0, +(X*vox_mm)/2.0,
        -(Y*vox_mm)/2.0, +(Y*vox_mm)/2.0,
        float(z_min_mm), float(z_max_mm),
    )
    proj_geom = astra.create_proj_geom('cone', float(px_v_mm), float(px_u_mm), int(V), int(U),
                                       angles_rad, float(sod_mm), float(sdd_mm - sod_mm))
    return vol_geom, proj_geom

# --------------------------- File writers ---------------------------

def _mhd_element_type(arr: np.ndarray) -> str:
    dt=arr.dtype
    return ("MET_UCHAR" if dt==np.uint8 else "MET_CHAR" if dt==np.int8 else
            "MET_USHORT" if dt==np.uint16 else "MET_SHORT" if dt==np.int16 else
            "MET_UINT" if dt==np.uint32 else "MET_INT" if dt==np.int32 else
            "MET_FLOAT" if dt==np.float32 else "MET_DOUBLE" if dt==np.float64 else "MET_FLOAT")

def save_metaimage_pair(out_mhd_path: str, vol_u16: np.ndarray, spacing_xyz=(1,1,1)):
    out_mhd_path=os.path.abspath(out_mhd_path); base,ext=os.path.splitext(out_mhd_path)
    if ext.lower()!=".mhd": out_mhd_path=base+".mhd"
    raw_path=base+".raw"
    Z,Y,X = map(int, vol_u16.shape)
    arr = np.ascontiguousarray(vol_u16)
    hdr = [
        "ObjectType = Image",
        "NDims = 3",
        f"DimSize = {X} {Y} {Z}",
        f"ElementSpacing = {spacing_xyz[0]:.9g} {spacing_xyz[1]:.9g} {spacing_xyz[2]:.9g}",
        "Position = 0 0 0",
        "TransformMatrix = 1 0 0 0 1 0 0 0 1",
        "BinaryData = True",
        "BinaryDataByteOrderMSB = False",
        f"ElementType = {_mhd_element_type(arr)}",
        f"ElementDataFile = {os.path.basename(raw_path)}",
    ]
    with open(out_mhd_path,"w",encoding="utf-8") as f: f.write("\n".join(hdr)+"\n")
    with open(raw_path,"wb") as f: f.write(arr.tobytes(order="C"))
    return out_mhd_path, raw_path

# --------------------------- Sampling percentile ---------------------------

def streaming_percentile_from_memmap(mem, q=99.9, max_samples=10_000_000):
    Z,Y,X = mem.shape
    frac = max_samples / max(1, Z*Y*X)
    if frac >= 1.0:
        samp = mem[:].ravel()
        return float(np.percentile(samp, q))
    s = max(1, int(round(frac**(-1/3))))
    samp = mem[0:Z:s, 0:Y:s, 0:X:s].ravel()
    if samp.size == 0: return float(np.max(mem[:]))
    return float(np.percentile(samp, q))

# --------------------------- Qt Workers ---------------------------

class ReconWorkerStream(QtCore.QObject):
    finished = QtCore.pyqtSignal(object, object)
    progress = QtCore.pyqtSignal(int)

    def __init__(self, *, get_batches_fn, angles_deg, p, out_path):
        super().__init__()
        self.get_batches_fn = get_batches_fn
        self.angles_deg = angles_deg
        self.p = p
        self.out_path = out_path

    @QtCore.pyqtSlot()
    def run(self):
        try:
            p = self.p
            Z,Y,X = p['vol_z'], p['vol_y'], p['vol_x']
            vox = p['vox_mm']
            px_u, px_v = p['px_u_mm'], p['px_v_mm']
            sod, sdd = p['sod_mm'], p['sdd_mm']
            U = p['_U_guess']; V = p['_V_guess']

            base = os.path.splitext(self.out_path)[0]

            final_raw_path = base + ".raw"
            # .mhd 파일 이름은 base에 .mhd를 붙여서 정의합니다.
            final_mhd_path = base + ".mhd"

            tmp_path = base + ".__accum_f32.tmp"
            mem = np.memmap(tmp_path, dtype='float32', mode='w+', shape=(Z,Y,X))
            mem[:] = 0.0

            target_bytes = 1.2 * (1024**3)
            slab_z = max(8, min(Z, int(target_bytes // (Y*X*4)) or 8))

            H = _ramp_filter_1d(U, px_u, p['filter'])
            u_coords = (np.arange(U, dtype=np.float32) - (U/2.0)) * px_u
            v_coords = (np.arange(V, dtype=np.float32) - (V/2.0)) * px_v
            UU, VV = np.meshgrid(u_coords, v_coords)
            D = float(sdd)
            W = (D / np.sqrt(D*D + UU*UU + VV*VV)).astype(np.float32)

            total_angles = len(self.angles_deg)
            batches_list = list(self.get_batches_fn())

            z_min_total = -(Z*vox)/2.0
            for z0 in range(0, Z, slab_z):
                z1 = min(Z, z0 + slab_z)
                zmin = z_min_total + z0*vox
                zmax = z_min_total + z1*vox

                slab_accum = np.zeros((z1-z0, Y, X), dtype=np.float32)

                for P_u16, (a0,a1) in batches_list:
                    I0s = np.array([estimate_I0_per_proj(im) for im in P_u16], dtype=np.float32)
                    P = -np.log(np.clip(P_u16.astype(np.float32) / I0s[:,None,None], 1e-6, 1e6))
                    P *= W[None,:,:]
                    arr = P.reshape(-1, U)
                    F = np.fft.rfft(arr, axis=1); F *= H[None,:]
                    Pf = np.fft.irfft(F, n=U, axis=1).astype(np.float32).reshape(P.shape)

                    ang = self.angles_deg[a0:a1]
                    ang_rad = np.deg2rad(ang).astype(np.float32)

                    vol_geom, proj_geom = make_geoms_astra(U,V,X,Y,(z1-z0), vox, px_u, px_v, sod, sdd, ang_rad,
                                                           z_min_mm=zmin, z_max_mm=zmax)
                    try:
                        proj_id = astra.data3d.create('-proj3d', proj_geom, Pf)
                    except ValueError:
                        proj_id = astra.data3d.create('-proj3d', proj_geom, np.transpose(Pf,(1,0,2)))
                    vol_id = astra.data3d.create('-vol', vol_geom)
                    cfg = astra.astra_dict('BP3D_CUDA')
                    cfg['ProjectionDataId'] = proj_id
                    cfg['ReconstructionDataId'] = vol_id
                    alg_id = astra.algorithm.create(cfg)
                    astra.algorithm.run(alg_id)
                    vol_chunk = astra.data3d.get(vol_id).astype(np.float32)

                    astra.algorithm.delete(alg_id)
                    astra.data3d.delete(proj_id)
                    astra.data3d.delete(vol_id)

                    slab_accum += vol_chunk

                    del P, arr, F, Pf, vol_chunk
                    gc.collect()

                    done_angles = a1
                    progress = int(100 * ((z0)/Z + ((z1-z0)/Z) * (done_angles/total_angles)))
                    self.progress.emit(min(99, progress))

                dtheta = np.deg2rad(float(np.median(np.diff(self.angles_deg)))) if total_angles>1 else 1.0
                slab_accum *= dtheta

                mem[z0:z1, :, :] += slab_accum
                del slab_accum
                gc.collect()

            vmax = streaming_percentile_from_memmap(mem, q=99.9, max_samples=8_000_000)
            if vmax <= 0: vmax = float(np.max(mem[:])) or 1.0

            ext = os.path.splitext(self.out_path)[1].lower()
            vox_mm = vox

            if ext == ".mhd":
                tmp_u16_path = base + ".__u16.tmp"
                out_u16 = np.memmap(tmp_u16_path, dtype='uint16', mode='w+', shape=(Z,Y,X))
                write_slab = max(32, slab_z)
                for z0 in range(0, Z, write_slab):
                    z1 = min(Z, z0+write_slab)
                    block = np.clip((mem[z0:z1]/vmax)*65535.0, 0, 65535).astype(np.uint16)
                    out_u16[z0:z1] = block
                    del block; gc.collect()
                save_metaimage_pair(self.out_path, out_u16, spacing_xyz=(vox_mm,vox_mm,vox_mm))
                try: os.remove(tmp_u16_path)
                except Exception: pass

            elif ext == ".raw":
                raw_path = self.out_path
                with open(raw_path, "wb") as f:
                    write_slab = max(32, slab_z)
                    for z0 in range(0, Z, write_slab):
                        z1 = min(Z, z0+write_slab)
                        block = np.clip((mem[z0:z1]/vmax)*65535.0, 0, 65535).astype(np.uint16)
                        f.write(block.tobytes(order="C"))
                        del block; gc.collect()

                mhd_path = base + ".mhd"
                elem_type = _mhd_element_type(np.zeros((), dtype=np.uint16))
                hdr = [
                    "ObjectType = Image",
                    "NDims = 3",
                    f"DimSize = {X} {Y} {Z}",
                    f"ElementSpacing = {vox_mm:.9g} {vox_mm:.9g} {vox_mm:.9g}",
                    "Position = 0 0 0",
                    "TransformMatrix = 1 0 0 0 1 0 0 0 1",
                    "BinaryData = True",
                    "BinaryDataByteOrderMSB = False",
                    f"ElementType = {elem_type}",
                    f"ElementDataFile = {os.path.basename(final_raw_path)}",
                ]
                with open(mhd_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(hdr) + "\n")
            else:
                tmp_u16_path = base + ".__u16.tmp"
                out_u16 = np.memmap(tmp_u16_path, dtype='uint16', mode='w+', shape=(Z,Y,X))
                write_slab = max(32, slab_z)
                for z0 in range(0, Z, write_slab):
                    z1 = min(Z, z0+write_slab)
                    block = np.clip((mem[z0:z1]/vmax)*65535.0, 0, 65535).astype(np.uint16)
                    out_u16[z0:z1] = block
                    del block; gc.collect()
                mhd = os.path.splitext(self.out_path)[0] + ".mhd"
                save_metaimage_pair(mhd, out_u16, spacing_xyz=(vox_mm,vox_mm,vox_mm))
                try: os.remove(tmp_u16_path)
                except Exception: pass

            try: del mem; gc.collect(); os.remove(tmp_path)
            except Exception: pass

            self.progress.emit(100)
            self.finished.emit({"saved_path": self.out_path}, None)

        except Exception as e:
            self.finished.emit(None, str(e))

# --------------------------- Modern UI Components ---------------------------

class ModernButton(QtWidgets.QPushButton):
    def __init__(self, text, icon_name=None, primary=False):
        super().__init__(text)
        self.setCursor(Qt.PointingHandCursor)
        if primary:
            self.setStyleSheet("""
                QPushButton {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 #4A90E2, stop:1 #357ABD);
                    color: white;
                    border: none;
                    border-radius: 6px;
                    padding: 10px 20px;
                    font-weight: bold;
                    font-size: 13px;
                }
                QPushButton:hover {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 #5BA3F5, stop:1 #4A90E2);
                }
                QPushButton:pressed {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 #357ABD, stop:1 #2A6299);
                }
                QPushButton:disabled {
                    background: #666666;
                    color: #999999;
                }
            """)
        else:
            self.setStyleSheet("""
                QPushButton {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 #3A3A3A, stop:1 #2A2A2A);
                    color: #E0E0E0;
                    border: 1px solid #555555;
                    border-radius: 6px;
                    padding: 8px 16px;
                    font-size: 12px;
                }
                QPushButton:hover {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 #4A4A4A, stop:1 #3A3A3A);
                    border: 1px solid #4A90E2;
                }
                QPushButton:pressed {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 #2A2A2A, stop:1 #1A1A1A);
                }
            """)

class ModernGroupBox(QtWidgets.QGroupBox):
    def __init__(self, title):
        super().__init__(title)
        self.setStyleSheet("""
            QGroupBox {
                background-color: #2A2A2A;
                border: 2px solid #3A3A3A;
                border-radius: 8px;
                margin-top: 12px;
                padding-top: 12px;
                font-weight: bold;
                color: #4A90E2;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 4px 8px;
                background-color: #2A2A2A;
                border-radius: 4px;
            }
            QWidget {
                background-color: transparent;
            }
        """)

class ImageCanvas(QtWidgets.QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(400, 320)
        self._qimg = None
        self.setStyleSheet("""
            QLabel {
                background-color: #1A1A1A;
                border: 2px solid #3A3A3A;
                border-radius: 8px;
                padding: 8px;
            }
        """)
    
    def set_image(self, img_u16, vmin=None, vmax=None, invert=False):
        if img_u16 is None: 
            self._qimg=None
            self.clear()
            return
        x = img_u16.astype(np.float32)
        vmin = float(np.min(x)) if vmin is None else vmin
        vmax = float(np.max(x)) if vmax is None else vmax
        if vmax<=vmin: vmax=vmin+1.0
        x = (np.clip((x-vmin)/(vmax-vmin),0,1)*255.0).astype(np.uint8)
        if invert: x = 255-x
        h,w = x.shape
        q = QtGui.QImage(x.data,w,h,w,QtGui.QImage.Format_Grayscale8)
        self._qimg=q.copy()
        self.setPixmap(QtGui.QPixmap.fromImage(self._qimg).scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
    
    def resizeEvent(self,e):
        super().resizeEvent(e)
        if self._qimg is not None:
            self.setPixmap(QtGui.QPixmap.fromImage(self._qimg).scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

class GeometryCanvas(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(400, 350)
        self.params = None
        self.rotation_angle = 45
        self.zoom_level = 1.0
        self.mouse_pressed = False
        self.last_mouse_pos = None
        self.setStyleSheet("""
            QWidget {
                background-color: #1A1A1A;
                border: 2px solid #3A3A3A;
                border-radius: 8px;
            }
        """)
        self.setMouseTracking(True)
    
    def set_params(self, params: dict): 
        self.params = params
        self.update()
    
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.mouse_pressed = True
            self.last_mouse_pos = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
    
    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.mouse_pressed = False
            self.setCursor(Qt.OpenHandCursor)
    
    def mouseMoveEvent(self, event):
        if self.mouse_pressed and self.last_mouse_pos:
            delta = event.pos() - self.last_mouse_pos
            self.rotation_angle += delta.x() * 0.5
            self.last_mouse_pos = event.pos()
            self.update()
        elif not self.mouse_pressed:
            self.setCursor(Qt.OpenHandCursor)
    
    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta > 0:
            self.zoom_level *= 1.1
        else:
            self.zoom_level *= 0.9
        self.zoom_level = max(0.3, min(3.0, self.zoom_level))
        self.update()
    
    def enterEvent(self, event):
        self.setCursor(Qt.OpenHandCursor)
    
    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        
        gradient = QtGui.QLinearGradient(0, 0, 0, self.height())
        gradient.setColorAt(0, QtGui.QColor(26, 26, 26))
        gradient.setColorAt(0.5, QtGui.QColor(20, 40, 60))
        gradient.setColorAt(1, QtGui.QColor(15, 25, 45))
        p.fillRect(self.rect(), gradient)
        
        if not self.params: 
            p.end()
            return
        
        w, h = self.width(), self.height()
        cx, cy = w * 0.5, h * 0.5
        
        mode = self.params.get('rotation_mode', 'gantry')
        sod = self.params.get('sod_mm', 280.0)
        sdd = self.params.get('sdd_mm', 860.0)
        vol_x = self.params.get('vol_x', 512)
        vol_y = self.params.get('vol_y', 512)
        vol_z = self.params.get('vol_z', 512)
        vox_mm = self.params.get('vox_mm', 0.2)
        det_width = self.params.get('det_width', 2500)
        det_height = self.params.get('det_height', 1200)
        px_u_mm = self.params.get('px_u_mm', 0.095)
        px_v_mm = self.params.get('px_v_mm', 0.095)
        
        vol_size_x = vol_x * vox_mm
        vol_size_y = vol_y * vox_mm
        vol_size_z = vol_z * vox_mm
        
        # Detector physical size in mm
        det_size_u = det_width * px_u_mm  # X direction (horizontal)
        det_size_v = det_height * px_v_mm  # Y direction (vertical)
        
        angle_rad = math.radians(self.rotation_angle)
        # Calculate scale to fit both volume and source-detector distance
        max_extent = max(vol_size_x, vol_size_y, vol_size_z, sdd)
        scale = min(w, h) / (max_extent * 2.5) * self.zoom_level
        
        # CT coordinate system:
        # Z-axis: beam direction (source → detector)
        # X-axis: right (when looking from source toward detector)
        # Y-axis: up (vertical, V direction on detector)
        # Gantry rotates around Y-axis (vertical)
        # This uses a left-handed coordinate system for CT convention
        
        def project_3d(x, y, z):
            """Project 3D point to 2D isometric view"""
            cos_a = math.cos(angle_rad)
            sin_a = math.sin(angle_rad)
            # Rotate around Y-axis (vertical axis for gantry rotation)
            # Flip X for correct handedness
            x_rot = -x * cos_a - z * sin_a
            y_rot = y
            z_rot = x * sin_a - z * cos_a
            
            # Isometric projection (viewing from top-right-front)
            iso_x = (x_rot - z_rot) * 0.866
            iso_y = -y_rot + (x_rot + z_rot) * 0.5
            
            return cx + iso_x * scale, cy + iso_y * scale
        
        vx, vy, vz = vol_size_x / 2, vol_size_y / 2, vol_size_z / 2
        
        # Volume box vertices (centered at origin)
        vertices = [
            (-vx, -vy, -vz), (vx, -vy, -vz), (vx, vy, -vz), (-vx, vy, -vz),  # back face
            (-vx, -vy, vz), (vx, -vy, vz), (vx, vy, vz), (-vx, vy, vz)       # front face
        ]
        
        projected = [project_3d(x, y, z) for x, y, z in vertices]
        
        # Draw volume box - back edges (lighter)
        p.setPen(QtGui.QPen(QtGui.QColor(80, 160, 220, 100), 2))
        for i, j in [(0,1), (1,2), (2,3), (3,0)]:  # back face
            p.drawLine(QtCore.QPointF(*projected[i]), QtCore.QPointF(*projected[j]))
        
        # Draw volume box - connecting edges
        p.setPen(QtGui.QPen(QtGui.QColor(90, 180, 230, 150), 2))
        for i in range(4):
            p.drawLine(QtCore.QPointF(*projected[i]), QtCore.QPointF(*projected[i+4]))
        
        # Draw volume box - front edges (brighter)
        p.setPen(QtGui.QPen(QtGui.QColor(100, 200, 255, 200), 3))
        for i, j in [(4,5), (5,6), (6,7), (7,4)]:  # front face
            p.drawLine(QtCore.QPointF(*projected[i]), QtCore.QPointF(*projected[j]))
        
        # Draw grid on front face (X-Y plane at Z=+vz)
        p.setPen(QtGui.QPen(QtGui.QColor(100, 180, 240, 60), 1))
        grid_lines = 8
        for i in range(grid_lines + 1):
            t = i / grid_lines
            # Vertical lines (parallel to Y-axis)
            x_pos = -vx + 2 * vx * t
            p.drawLine(QtCore.QPointF(*project_3d(x_pos, -vy, vz)), 
                      QtCore.QPointF(*project_3d(x_pos, vy, vz)))
            # Horizontal lines (parallel to X-axis)
            y_pos = -vy + 2 * vy * t
            p.drawLine(QtCore.QPointF(*project_3d(-vx, y_pos, vz)), 
                      QtCore.QPointF(*project_3d(vx, y_pos, vz)))
        
        # Calculate source and detector positions
        # Z-axis is beam direction: source at -Z, detector at +Z
        if mode == 'gantry':
            # Gantry rotates: source and detector rotate around Y-axis
            # Initial position: source at -Z, detector at +Z
            src_x = 0
            src_y = 0
            src_z = -sod  # Source behind the volume
            
            det_x = 0
            det_y = 0
            det_z = sdd - sod  # Detector in front of the volume
        else:
            # Sample rotates: source and detector stay fixed
            src_x = 0
            src_y = 0
            src_z = -sod
            
            det_x = 0
            det_y = 0
            det_z = sdd - sod
        
        src_pos = project_3d(src_x, src_y, src_z)
        det_center = project_3d(det_x, det_y, det_z)
        
        # Detector is perpendicular to Z-axis (beam direction)
        # Detector extends in X (horizontal) and Y (vertical) directions
        du = det_size_u / 2  # Half width in X direction
        dv = det_size_v / 2  # Half height in Y direction
        
        # Detector corners in X-Y plane at Z=det_z
        det_corners_3d = [
            (det_x - du, det_y - dv, det_z),  # bottom-left
            (det_x + du, det_y - dv, det_z),  # bottom-right
            (det_x + du, det_y + dv, det_z),  # top-right
            (det_x - du, det_y + dv, det_z),  # top-left
        ]
        
        det_corners = [project_3d(x, y, z) for x, y, z in det_corners_3d]
        
        # Draw X-ray beam cone from source to detector corners
        p.setPen(QtGui.QPen(QtGui.QColor(255, 220, 100, 80), 2))
        for corner in det_corners:
            p.drawLine(QtCore.QPointF(*src_pos), QtCore.QPointF(*corner))
        
        # Draw detector panel with gradient
        det_path = QtGui.QPainterPath()
        det_path.moveTo(*det_corners[0])
        for corner in det_corners[1:]:
            det_path.lineTo(*corner)
        det_path.closeSubpath()
        
        det_gradient = QtGui.QLinearGradient(QtCore.QPointF(*det_corners[0]), 
                                             QtCore.QPointF(*det_corners[2]))
        det_gradient.setColorAt(0, QtGui.QColor(100, 180, 255, 150))
        det_gradient.setColorAt(0.5, QtGui.QColor(80, 160, 240, 180))
        det_gradient.setColorAt(1, QtGui.QColor(100, 180, 255, 150))
        p.fillPath(det_path, det_gradient)
        p.setPen(QtGui.QPen(QtGui.QColor(120, 200, 255), 3))
        p.drawPath(det_path)
        
        # Draw source with glow effect
        glow_gradient = QtGui.QRadialGradient(QtCore.QPointF(*src_pos), 20)
        glow_gradient.setColorAt(0, QtGui.QColor(255, 200, 60, 200))
        glow_gradient.setColorAt(0.4, QtGui.QColor(255, 180, 40, 150))
        glow_gradient.setColorAt(1, QtGui.QColor(255, 180, 40, 0))
        p.setBrush(glow_gradient)
        p.setPen(Qt.NoPen)
        p.drawEllipse(QtCore.QPointF(*src_pos), 20, 20)
        
        p.setBrush(QtGui.QColor(255, 200, 60))
        p.drawEllipse(QtCore.QPointF(*src_pos), 8, 8)
        
        # Draw coordinate axes
        axis_len = max(50, max_extent * 0.3)
        
        origin = project_3d(0, 0, 0)
        x_end = project_3d(-axis_len, 0, 0)  # Draw in -X direction (which is right from source view)
        y_end = project_3d(0, axis_len, 0)
        z_end = project_3d(0, 0, axis_len)
        
        # X-axis (red) - horizontal/right
        p.setPen(QtGui.QPen(QtGui.QColor(255, 80, 80), 3))
        p.drawLine(QtCore.QPointF(*origin), QtCore.QPointF(*x_end))
        
        # Y-axis (green) - vertical/up
        p.setPen(QtGui.QPen(QtGui.QColor(80, 255, 80), 3))
        p.drawLine(QtCore.QPointF(*origin), QtCore.QPointF(*y_end))
        
        # Z-axis (blue) - beam direction
        p.setPen(QtGui.QPen(QtGui.QColor(80, 120, 255), 3))
        p.drawLine(QtCore.QPointF(*origin), QtCore.QPointF(*z_end))
        
        # Draw axis labels
        p.setFont(QtGui.QFont("Segoe UI", 9, QtGui.QFont.Bold))
        p.setPen(QtGui.QColor(255, 100, 100))
        p.drawText(QtCore.QPointF(x_end[0] + 10, x_end[1]), "X (right)")
        p.setPen(QtGui.QColor(100, 255, 100))
        p.drawText(QtCore.QPointF(y_end[0] + 10, y_end[1]), "Y (up)")
        p.setPen(QtGui.QColor(100, 150, 255))
        p.drawText(QtCore.QPointF(z_end[0] + 10, z_end[1]), "Z (beam)")
        
        # Title and info
        font = QtGui.QFont("Segoe UI", 10, QtGui.QFont.Bold)
        p.setFont(font)
        p.setPen(QtGui.QColor(100, 200, 255))
        
        mode_text = "🔄 Gantry Rotation (around Y)" if mode == 'gantry' else "🔄 Sample Rotation"
        p.drawText(12, 22, mode_text)
        
        p.setFont(QtGui.QFont("Segoe UI", 9))
        p.setPen(QtGui.QColor(150, 150, 150))
        p.drawText(12, 42, "🖱️ Drag to rotate | 🔍 Wheel to zoom")
        
        p.setPen(QtGui.QColor(100, 200, 255))
        p.drawText(w - 100, 22, f"Zoom: {self.zoom_level:.1f}x")
        
        # Geometry info
        small_font = QtGui.QFont("Segoe UI", 9)
        p.setFont(small_font)
        p.setPen(QtGui.QColor(200, 200, 200))
        
        y_offset = h - 140
        p.drawText(12, y_offset, f"📏 SOD: {sod:.1f} mm")
        p.drawText(12, y_offset + 20, f"📏 SDD: {sdd:.1f} mm")
        p.drawText(12, y_offset + 40, f"📏 ODD: {sdd-sod:.1f} mm")
        
        p.setPen(QtGui.QColor(120, 220, 120))
        p.drawText(12, y_offset + 65, f"📦 Volume: {vol_x}×{vol_y}×{vol_z}")
        p.drawText(12, y_offset + 85, f"📐 Size: {vol_size_x:.1f}×{vol_size_y:.1f}×{vol_size_z:.1f} mm³")
        p.drawText(12, y_offset + 105, f"🔬 Voxel: {vox_mm:.3f} mm")
        
        p.setPen(QtGui.QColor(120, 200, 255))
        p.drawText(12, y_offset + 125, f"🎯 Detector: {det_size_u:.1f}×{det_size_v:.1f} mm²")
        
        p.end()

# --------------------------- Main Window ---------------------------

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CT Reconstruction Studio — GPU Accelerated")
        
        screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
        width = min(1400, int(screen.width() * 0.9))
        height = min(900, int(screen.height() * 0.85))
        self.resize(width, height)
        
        self._have_astra = ASTRA_OK

        self.setStyleSheet("""
            QMainWindow {
                background-color: #1E1E1E;
            }
            QLabel {
                color: #E0E0E0;
                font-size: 12px;
            }
            QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit {
                background-color: #2A2A2A;
                color: #E0E0E0;
                border: 1px solid #3A3A3A;
                border-radius: 4px;
                padding: 6px;
                font-size: 12px;
            }
            QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QLineEdit:focus {
                border: 1px solid #4A90E2;
            }
            QSlider::groove:horizontal {
                background: #2A2A2A;
                height: 6px;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #5BA3F5, stop:1 #4A90E2);
                border: 1px solid #357ABD;
                width: 16px;
                margin: -6px 0;
                border-radius: 8px;
            }
            QSlider::handle:horizontal:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #6CB4FF, stop:1 #5BA3F5);
            }
            QCheckBox {
                color: #E0E0E0;
                spacing: 8px;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border-radius: 4px;
                border: 2px solid #3A3A3A;
                background-color: #2A2A2A;
            }
            QCheckBox::indicator:checked {
                background-color: #4A90E2;
                border: 2px solid #357ABD;
            }
            QRadioButton {
                color: #E0E0E0;
                spacing: 8px;
            }
            QRadioButton::indicator {
                width: 16px;
                height: 16px;
                border-radius: 8px;
                border: 2px solid #3A3A3A;
                background-color: #2A2A2A;
            }
            QRadioButton::indicator:checked {
                background-color: #4A90E2;
                border: 2px solid #357ABD;
            }
            QPlainTextEdit {
                background-color: #1A1A1A;
                color: #B0B0B0;
                border: 1px solid #3A3A3A;
                border-radius: 6px;
                padding: 8px;
                font-family: 'Consolas', 'Courier New', monospace;
                font-size: 11px;
            }
            QStatusBar {
                background-color: #252525;
                color: #A0A0A0;
                border-top: 1px solid #3A3A3A;
            }
            QToolBar {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #2A2A2A, stop:1 #252525);
                border-bottom: 2px solid #3A3A3A;
                spacing: 8px;
                padding: 8px;
            }
            QScrollBar:vertical {
                background: #2A2A2A;
                width: 12px;
                border-radius: 6px;
            }
            QScrollBar::handle:vertical {
                background: #4A4A4A;
                border-radius: 6px;
                min-height: 20px;
            }
            QScrollBar::handle:vertical:hover {
                background: #5A5A5A;
            }
        """)

        self.folder = None
        self.files = []
        self.stack = None
        self.cal = None
        self.cal_path = None
        self.last_recon = None
        self.pending_save_path = None

        self.params = {
            'width': 2500, 'height': 1200, 'count': -1, 'dtype': 'uint16', 
            'little_endian': True, 'header_skip': 0,
            'border_crop': [0,0,0,0],
            'sod_mm': 280.0, 'sdd_mm': 860.0, 'px_u_mm': 0.095, 'px_v_mm': 0.095,
            'vol_x': 512, 'vol_y': 512, 'vol_z': 512, 'vox_mm': 0.2,
            'angle_start_deg': 0.0, 'angle_step_deg': 0.25, 'clockwise': False,
            'filter': 'ram-lak', 'angle_batch': 64, 'mode': 'stream',
            'bhc_mode': 'off', 'bhc_gamma': 1.0, 'bhc_poly': [0,1,0],
            'rotation_mode': 'gantry',
        }

        tb = QtWidgets.QToolBar()
        tb.setMovable(False)
        tb.setIconSize(QtCore.QSize(24, 24))
        self.addToolBar(tb)
        
        btn_import = ModernButton("📁 Import RAW Folder", primary=False)
        btn_cal = ModernButton("📊 Import Calibration", primary=False)
        btn_recon = ModernButton("🔄 3D Reconstruction", primary=True)

        tb.addWidget(btn_import)
        tb.addWidget(btn_cal)
        tb.addSeparator()
        tb.addWidget(btn_recon)
        tb.addSeparator()


        btn_import.clicked.connect(self.on_import)
        btn_cal.clicked.connect(self.on_import_cal)
        btn_recon.clicked.connect(self.on_recon_and_save)

        if not self._have_astra:
            btn_recon.setEnabled(False)
            self.statusBar().showMessage("⚠️ ASTRA not installed: pip install astra-toolbox")

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        H = QtWidgets.QHBoxLayout(central)
        H.setSpacing(16)
        H.setContentsMargins(16, 16, 16, 16)

        left_panel = ModernGroupBox("📷 Projection View")
        left_layout = QtWidgets.QVBoxLayout(left_panel)
        left_layout.setSpacing(12)
        
        self.imgCanvas = ImageCanvas()
        left_layout.addWidget(self.imgCanvas)
        
        controls_widget = QtWidgets.QWidget()
        controls_widget.setStyleSheet("QWidget { background: transparent; }")
        grid = QtWidgets.QGridLayout(controls_widget)
        grid.setSpacing(8)
        
        idx_label = QtWidgets.QLabel("Index")
        idx_label.setStyleSheet("font-weight: bold;")
        grid.addWidget(idx_label, 0, 0)
        
        self.sldIdx = QtWidgets.QSlider(Qt.Horizontal)
        self.sldIdx.setMinimum(0)
        self.sldIdx.setMaximum(0)
        self.sldIdx.valueChanged.connect(self.redraw_preview)
        grid.addWidget(self.sldIdx, 0, 1, 1, 3)
        
        self.chkInvert = QtWidgets.QCheckBox("Invert")
        self.chkInvert.stateChanged.connect(self.redraw_preview)
        grid.addWidget(self.chkInvert, 0, 4)
        
        grid.addWidget(QtWidgets.QLabel("Low"), 1, 0)
        self.sldLow = QtWidgets.QSlider(Qt.Horizontal)
        self.sldLow.setRange(0, 65535)
        self.sldLow.setValue(0)
        self.sldLow.valueChanged.connect(self.redraw_preview)
        grid.addWidget(self.sldLow, 1, 1, 1, 2)
        
        grid.addWidget(QtWidgets.QLabel("High"), 1, 3)
        self.sldHigh = QtWidgets.QSlider(Qt.Horizontal)
        self.sldHigh.setRange(0, 65535)
        self.sldHigh.setValue(65535)
        self.sldHigh.valueChanged.connect(self.redraw_preview)
        grid.addWidget(self.sldHigh, 1, 4)
        
        btn_auto = QtWidgets.QPushButton("Auto")
        btn_auto.setMaximumWidth(60)
        btn_auto.setStyleSheet("""
            QPushButton {
                background-color: #3A3A3A;
                color: #E0E0E0;
                border: 1px solid #4A4A4A;
                border-radius: 4px;
                padding: 4px;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #4A4A4A;
                border: 1px solid #4A90E2;
            }
        """)
        btn_auto.clicked.connect(self.auto_window_level)
        grid.addWidget(btn_auto, 1, 5)
        
        left_layout.addWidget(controls_widget)
        H.addWidget(left_panel, 4)

        mid_panel = ModernGroupBox("🔬 Scan Geometry")
        mid_layout = QtWidgets.QVBoxLayout(mid_panel)
        self.geomCanvas = GeometryCanvas()
        mid_layout.addWidget(self.geomCanvas)
        H.addWidget(mid_panel, 4)

        right_scroll = QtWidgets.QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        right_scroll.setStyleSheet("""
            QScrollArea {
                border: none;
                background-color: #1E1E1E;
            }
        """)
        
        right_panel = QtWidgets.QWidget()
        right_panel.setStyleSheet("""
            QWidget {
                background-color: #1E1E1E;
            }
        """)
        right_layout = QtWidgets.QVBoxLayout(right_panel)
        right_layout.setSpacing(16)
        
        detector_group = ModernGroupBox("🎯 Detector Settings")
        det_form = QtWidgets.QFormLayout(detector_group)
        det_form.setSpacing(10)
        det_form.setLabelAlignment(Qt.AlignRight)
        det_form.setFormAlignment(Qt.AlignLeft | Qt.AlignTop)
        det_form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        
        self.cb_dtype = QtWidgets.QComboBox()
        self.cb_dtype.addItems([k for k in ["uint16","uint8","float32","int16"] if k in DT_MAP])
        self.cb_dtype.setCurrentText("uint16")
        
        self.cb_endian = QtWidgets.QComboBox()
        self.cb_endian.addItems(["little","big"])
        
        self.sp_width = QtWidgets.QSpinBox()
        self.sp_width.setRange(1, 20000)
        self.sp_width.setValue(self.params['width'])
        
        self.sp_height = QtWidgets.QSpinBox()
        self.sp_height.setRange(1, 20000)
        self.sp_height.setValue(self.params['height'])
        
        self.sp_count = QtWidgets.QSpinBox()
        self.sp_count.setRange(-1, 100000)
        self.sp_count.setValue(-1)
        
        self.sp_hdr = QtWidgets.QSpinBox()
        self.sp_hdr.setRange(0, 10_000_000)
        self.sp_hdr.setValue(0)
        
        det_form.addRow("Data Type:", self.cb_dtype)
        det_form.addRow("Endianness:", self.cb_endian)
        det_form.addRow("Width (px):", self.sp_width)
        det_form.addRow("Height (px):", self.sp_height)
        det_form.addRow("Projections:", self.sp_count)
        det_form.addRow("Header Skip:", self.sp_hdr)
        
        geom_group = ModernGroupBox("📐 Geometry Settings")
        geom_form = QtWidgets.QFormLayout(geom_group)
        geom_form.setSpacing(10)
        geom_form.setLabelAlignment(Qt.AlignRight)
        
        self.sp_sod = QtWidgets.QDoubleSpinBox()
        self.sp_sod.setRange(1, 1e6)
        self.sp_sod.setValue(self.params['sod_mm'])
        self.sp_sod.setSuffix(" mm")
        
        self.sp_sdd = QtWidgets.QDoubleSpinBox()
        self.sp_sdd.setRange(1, 1e6)
        self.sp_sdd.setValue(self.params['sdd_mm'])
        self.sp_sdd.setSuffix(" mm")
        
        self.sp_angle0 = QtWidgets.QDoubleSpinBox()
        self.sp_angle0.setRange(-3600, 3600)
        self.sp_angle0.setValue(self.params['angle_start_deg'])
        self.sp_angle0.setSuffix(" °")
        
        self.sp_step = QtWidgets.QDoubleSpinBox()
        self.sp_step.setDecimals(4)
        self.sp_step.setRange(0.001, 90.0)
        self.sp_step.setValue(self.params['angle_step_deg'])
        self.sp_step.setSuffix(" °")
        
        self.rb_clock = QtWidgets.QRadioButton("Clockwise")
        self.rb_clock.setChecked(True)
        rb_ccw = QtWidgets.QRadioButton("Counter-CW")
        hl = QtWidgets.QHBoxLayout()
        hl.setContentsMargins(0, 0, 0, 0)
        hl.addWidget(self.rb_clock)
        hl.addWidget(rb_ccw)
        
        direction_widget = QtWidgets.QWidget()
        direction_widget.setLayout(hl)
        direction_widget.setStyleSheet("QWidget { background: transparent; }")
        
        self.cb_rotmode = QtWidgets.QComboBox()
        self.cb_rotmode.addItems(["Gantry (source+detector)", "Sample rotates"])
        
        self.sp_pu = QtWidgets.QDoubleSpinBox()
        self.sp_pu.setDecimals(6)
        self.sp_pu.setRange(1e-6, 100)
        self.sp_pu.setValue(self.params['px_u_mm'])
        self.sp_pu.setSuffix(" mm")
        
        self.sp_pv = QtWidgets.QDoubleSpinBox()
        self.sp_pv.setDecimals(6)
        self.sp_pv.setRange(1e-6, 100)
        self.sp_pv.setValue(self.params['px_v_mm'])
        self.sp_pv.setSuffix(" mm")
        
        geom_form.addRow("SOD:", self.sp_sod)
        geom_form.addRow("SDD:", self.sp_sdd)
        geom_form.addRow("Start Angle:", self.sp_angle0)
        geom_form.addRow("Angle Step:", self.sp_step)
        geom_form.addRow("Direction:", direction_widget)
        geom_form.addRow("Rotation Mode:", self.cb_rotmode)
        geom_form.addRow("Pixel U:", self.sp_pu)
        geom_form.addRow("Pixel V:", self.sp_pv)
        
        recon_group = ModernGroupBox("⚙️ Reconstruction")
        recon_form = QtWidgets.QFormLayout(recon_group)
        recon_form.setSpacing(10)
        recon_form.setLabelAlignment(Qt.AlignRight)
        
        self.cb_filter = QtWidgets.QComboBox()
        self.cb_filter.addItems(["ram-lak", "shepp-logan", "cosine", "hann"])
        
        self.sp_batch = QtWidgets.QSpinBox()
        self.sp_batch.setRange(1, 2048)
        self.sp_batch.setValue(self.params['angle_batch'])
        
        self.sp_vox = QtWidgets.QDoubleSpinBox()
        self.sp_vox.setDecimals(6)
        self.sp_vox.setRange(0.001, 10.0)
        self.sp_vox.setValue(self.params['vox_mm'])
        self.sp_vox.setSuffix(" mm")
        
        self.sp_vx = QtWidgets.QSpinBox()
        self.sp_vx.setRange(16, 4096)
        self.sp_vx.setValue(self.params['vol_x'])
        
        self.sp_vy = QtWidgets.QSpinBox()
        self.sp_vy.setRange(16, 4096)
        self.sp_vy.setValue(self.params['vol_y'])
        
        self.sp_vz = QtWidgets.QSpinBox()
        self.sp_vz.setRange(16, 4096)
        self.sp_vz.setValue(self.params['vol_z'])
        
        vol_layout = QtWidgets.QHBoxLayout()
        vol_layout.setContentsMargins(0, 0, 0, 0)
        vol_layout.addWidget(self.sp_vx)
        vol_layout.addWidget(QtWidgets.QLabel("×"))
        vol_layout.addWidget(self.sp_vy)
        vol_layout.addWidget(QtWidgets.QLabel("×"))
        vol_layout.addWidget(self.sp_vz)
        
        vol_widget = QtWidgets.QWidget()
        vol_widget.setLayout(vol_layout)
        vol_widget.setStyleSheet("QWidget { background: transparent; }")
        
        recon_form.addRow("Filter:", self.cb_filter)
        recon_form.addRow("Batch Size:", self.sp_batch)
        recon_form.addRow("Voxel Size:", self.sp_vox)
        recon_form.addRow("Volume:", vol_widget)
        
        right_layout.addWidget(detector_group)
        right_layout.addWidget(geom_group)
        right_layout.addWidget(recon_group)
        
        summary_label = QtWidgets.QLabel("📋 Configuration Summary")
        summary_label.setStyleSheet("font-weight: bold; font-size: 13px; color: #4A90E2; margin-top: 8px;")
        right_layout.addWidget(summary_label)
        
        self.txtSummary = QtWidgets.QPlainTextEdit()
        self.txtSummary.setReadOnly(True)
        self.txtSummary.setMaximumHeight(220)  # Increased from 150 to show calibration data
        right_layout.addWidget(self.txtSummary)
        
        right_layout.addStretch()
        
        right_scroll.setWidget(right_panel)
        H.addWidget(right_scroll, 3)

        t = QtCore.QTimer(self)
        t.timeout.connect(self.refresh_summary)
        t.start(500)
        self.refresh_geometry()

    def on_import(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select RAW Folder", "", QtWidgets.QFileDialog.ShowDirsOnly)
        if not folder: return
        self.folder = folder
        self.load_preview()

    def on_import_cal(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open Calibration File", "",
            "Calibration Files (*.txt *.tsv *.csv *.json *.geo);;All Files (*.*)")
        if not path: return
        try:
            n_expected = len(self.files) if self.files else None
            self.cal = read_calibration_any(path, n_expected)
            self.cal_path = path
            
            # Extract and apply SOD/SDD
            sod = _cal_pick(self.cal, 'sod')
            sdd = _cal_pick(self.cal, 'sdd')
            if sod is not None and np.isfinite(sod).any():
                self.sp_sod.setValue(float(np.nanmedian(sod)))
            if sdd is not None and np.isfinite(sdd).any():
                self.sp_sdd.setValue(float(np.nanmedian(sdd)))
            
            # Build detailed message
            ang = _cal_pick(self.cal, 'angle', 'gantry')
            msg = f"✅ Calibration loaded: {os.path.basename(path)}\n"
            
            params_found = []
            if ang is not None and ang.size:
                params_found.append(f"📊 Gantry Angles: {int(ang.size)} values")
            if sod is not None:
                params_found.append(f"📏 SOD: {float(np.nanmedian(sod)):.2f} mm")
            if sdd is not None:
                params_found.append(f"📏 SDD: {float(np.nanmedian(sdd)):.2f} mm")
            
            # Check for additional parameters
            inplane = _cal_pick(self.cal, 'inplaneangle', 'inplane')
            if inplane is not None:
                params_found.append(f"↔️ In-plane angles: {int(inplane.size)} values")
            
            outplane = _cal_pick(self.cal, 'outofplaneangle', 'outofplane', 'outplane')
            if outplane is not None:
                params_found.append(f"↕️ Out-of-plane angles: {int(outplane.size)} values")
            
            det_u = _cal_pick(self.cal, 'detectoroffset', 'detectoru')
            if det_u is not None:
                params_found.append(f"⬌ Detector U offset: {int(det_u.size)} values")
            
            det_v = _cal_pick(self.cal, 'detectorv', 'detectoroffsetv')
            if det_v is not None:
                params_found.append(f"⬍ Detector V offset: {int(det_v.size)} values")
            
            src_u = _cal_pick(self.cal, 'sourceoffu', 'sourceu')
            if src_u is not None:
                params_found.append(f"☀️ Source U offset: {int(src_u.size)} values")
            
            src_v = _cal_pick(self.cal, 'sourceoffv', 'sourcev')
            if src_v is not None:
                params_found.append(f"☀️ Source V offset: {int(src_v.size)} values")
            
            if params_found:
                msg += "\n".join(params_found)
            else:
                msg += "⚠️ No recognized parameters found"
            
            self.statusBar().showMessage(f"✅ Calibration: {os.path.basename(path)}")
            QtWidgets.QMessageBox.information(self, "Calibration Loaded", msg)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Calibration Error", f"❌ Failed: {e}")



    def on_recon_and_save(self):
        if not self._have_astra:
            QtWidgets.QMessageBox.warning(
                self, "ASTRA Missing", "⚠️ astra-toolbox not installed\nInstall: pip install astra-toolbox")
            return
        if self.files == [] and self.stack is None:
            QtWidgets.QMessageBox.information(
                self, "No Data", "Please import RAW files first.")
            return

        out_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Reconstructed Volume", "recon.raw",
            "RAW Binary (*.raw);;MetaImage RAW (*.mhd)")
        if not out_path: return
        self.pending_save_path = out_path

        p = self._collect_params()
        files_abs = [os.path.join(self.folder, f) for f in self.files] if self.files else []

        if self.cal is not None:
            gantry = _cal_pick(self.cal, 'gantry', 'angle')
            if gantry is not None and gantry.size:
                B = len(files_abs) if files_abs else (
                    self.stack.shape[0] if self.stack is not None else len(gantry))
                angles = np.asarray(gantry[:B], dtype=np.float32)
            else:
                angles = None
        else:
            angles = None
        
        if angles is None:
            B = len(files_abs) if files_abs else (
                self.stack.shape[0] if self.stack is not None else 0)
            step = float(p['angle_step_deg']) * (-1 if p['clockwise'] else 1)
            angles = float(p['angle_start_deg']) + step * np.arange(B, dtype=np.float32)
        
        if p['rotation_mode'] == 'sample':
            angles = -angles

        t, r, b, l = p['border_crop']
        p['_U_guess'] = p['width'] - (l + r)
        p['_V_guess'] = p['height'] - (t + b)

        def get_batches():
            batch = p['angle_batch']
            N = len(files_abs)
            i = 0
            while i < N:
                j = min(N, i + batch)
                B = j - i
                buf = np.zeros((B, p['_V_guess'], p['_U_guess']), dtype=np.uint16)
                for k, path in enumerate(files_abs[i:j]):
                    im = load_raw_image(path, p['width'], p['height'], 
                                       p['dtype'], p['little_endian'], p['header_skip'])
                    im = apply_border_crop(im, p['border_crop'])
                    if self.params['bhc_mode'] != 'off':
                        im = apply_bhc(im, self.params['bhc_mode'], 
                                      self.params['bhc_gamma'], self.params['bhc_poly'])
                    buf[k] = im
                yield buf, (i, j)
                i = j

        self.prog = QtWidgets.QProgressDialog(
            "🔄 Reconstruction in progress...", "Cancel", 0, 100, self)
        self.prog.setWindowModality(Qt.WindowModal)
        self.prog.setValue(0)
        self.prog.setStyleSheet("""
            QProgressDialog {
                background-color: #2A2A2A;
                color: #E0E0E0;
            }
            QProgressBar {
                border: 2px solid #3A3A3A;
                border-radius: 6px;
                text-align: center;
                background-color: #1A1A1A;
                color: #E0E0E0;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #4A90E2, stop:1 #5BA3F5);
                border-radius: 4px;
            }
        """)

        self.thread = QtCore.QThread()
        worker = ReconWorkerStream(
            get_batches_fn=get_batches, angles_deg=angles, p=p, out_path=out_path)
        self.worker = worker
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(lambda v: self.prog.setValue(int(v)))
        self.worker.finished.connect(self._on_recon_done)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.finished.connect(lambda: setattr(self, 'thread', None))
        self.thread.start()

    @QtCore.pyqtSlot(object, object)
    def _on_recon_done(self, result, err):
        try:
            if hasattr(self, 'prog') and self.prog:
                self.prog.close()
        except Exception:
            pass
        if err:
            QtWidgets.QMessageBox.critical(
                self, "Reconstruction Failed", f"❌ Error: {err}")
            self.statusBar().showMessage("❌ Reconstruction failed")
            return
        if isinstance(result, dict) and 'saved_path' in result:
            self.statusBar().showMessage(f"✅ Saved: {result['saved_path']}")
            QtWidgets.QMessageBox.information(
                self, "Success", f"✅ Volume saved:\n{result['saved_path']}")
        else:
            QtWidgets.QMessageBox.information(self, "Done", "✅ Reconstruction complete!")

    def load_preview(self):
        if not self.folder: return
        p = self._collect_params()
        files = discover_numeric_files(self.folder)
        if not files:
            QtWidgets.QMessageBox.warning(
                self, "Import Error", "❌ No numeric filenames found.")
            return
        cnt = p['count'] if p['count'] > 0 else len(files)
        files = files[:cnt]
        self.files = files
        im0 = load_raw_image(os.path.join(self.folder, files[0]), 
                             p['width'], p['height'], p['dtype'], 
                             p['little_endian'], p['header_skip'])
        im0 = apply_border_crop(im0, p['border_crop'])
        self.params['width'] = im0.shape[1]
        self.params['height'] = im0.shape[0]
        im0 = apply_bhc(im0, self.params['bhc_mode'], 
                       self.params['bhc_gamma'], self.params['bhc_poly'])
        
        vmin = int(np.percentile(im0, 1))
        vmax = int(np.percentile(im0, 99))
        self.sldLow.setValue(vmin)
        self.sldHigh.setValue(vmax)
        
        self.imgCanvas.set_image(im0, vmin, vmax)
        self.sldIdx.setMaximum(len(files) - 1)
        self.sldIdx.setValue(0)
        self.statusBar().showMessage(f"✅ Loaded {len(files)} projections from {self.folder}")

    def auto_window_level(self):
        if not self.folder or not self.files: return
        p = self._collect_params()
        idx = self.sldIdx.value()
        if 0 <= idx < len(self.files):
            path = os.path.join(self.folder, self.files[idx])
            im = load_raw_image(path, p['width'], p['height'], 
                               p['dtype'], p['little_endian'], p['header_skip'])
            im = apply_border_crop(im, p['border_crop'])
            im = apply_bhc(im, self.params['bhc_mode'], 
                          self.params['bhc_gamma'], self.params['bhc_poly'])
            
            vmin = int(np.percentile(im, 1))
            vmax = int(np.percentile(im, 99))
            self.sldLow.setValue(vmin)
            self.sldHigh.setValue(vmax)

    def redraw_preview(self):
        if not self.folder or not self.files: return
        p = self._collect_params()
        idx = self.sldIdx.value()
        if 0 <= idx < len(self.files):
            path = os.path.join(self.folder, self.files[idx])
            im = load_raw_image(path, p['width'], p['height'], 
                               p['dtype'], p['little_endian'], p['header_skip'])
            im = apply_border_crop(im, p['border_crop'])
            im = apply_bhc(im, self.params['bhc_mode'], 
                          self.params['bhc_gamma'], self.params['bhc_poly'])
            vmin = min(self.sldLow.value(), self.sldHigh.value())
            vmax = max(self.sldLow.value(), self.sldHigh.value())
            self.imgCanvas.set_image(im, vmin, vmax, invert=self.chkInvert.isChecked())

    def refresh_summary(self):
        p = self._collect_params()
        s = []
        s.append(f"📂 Source: {self.folder if self.folder else 'Not loaded'}")
        s.append(f"📐 Detector: {p['width']} × {p['height']} px")
        s.append(f"📊 Projections: {len(self.files)}")
        s.append(f"📏 SOD/SDD: {p['sod_mm']:.2f} / {p['sdd_mm']:.2f} mm")
        s.append(f"🔍 Pixel pitch: {p['px_u_mm']:.4f} / {p['px_v_mm']:.4f} mm")
        s.append(f"🔄 Rotation: {p['angle_start_deg']:.2f}° start, "
                f"{p['angle_step_deg']:.4f}° step ({'CW' if p['clockwise'] else 'CCW'})")
        s.append(f"⚙️ Mode: {p['rotation_mode']}")
        s.append(f"📦 Volume: {p['vol_x']}×{p['vol_y']}×{p['vol_z']} @ {p['vox_mm']:.4f}mm")
        s.append(f"🔧 Filter: {p['filter']} | Batch: {p['angle_batch']}")
        
        if self.cal is not None:
            s.append("─" * 40)
            s.append("📋 Calibration Data:")
            
            ang = _cal_pick(self.cal, 'gantry', 'angle')
            if ang is not None:
                s.append(f"  📊 Gantry angles: {len(ang)} values")
            
            inplane = _cal_pick(self.cal, 'inplaneangle', 'inplane')
            if inplane is not None:
                s.append(f"  ↔️ In-plane: {len(inplane)} values")
            
            outplane = _cal_pick(self.cal, 'outofplaneangle', 'outofplane')
            if outplane is not None:
                s.append(f"  ↕️ Out-of-plane: {len(outplane)} values")
            
            det_u = _cal_pick(self.cal, 'detectoroffset', 'detectoru')
            if det_u is not None:
                s.append(f"  ⬌ Detector U offset: {len(det_u)} values")
            
            det_v = _cal_pick(self.cal, 'detectorv', 'detectoroffsetv')
            if det_v is not None:
                s.append(f"  ⬍ Detector V offset: {len(det_v)} values")
            
            src_u = _cal_pick(self.cal, 'sourceoffu', 'sourceu')
            if src_u is not None:
                s.append(f"  ☀️ Source U: {len(src_u)} values")
            
            src_v = _cal_pick(self.cal, 'sourceoffv', 'sourcev')
            if src_v is not None:
                s.append(f"  ☀️ Source V: {len(src_v)} values")
        
        self.txtSummary.setPlainText("\n".join(s))
        self.refresh_geometry()

    def refresh_geometry(self):
        self.geomCanvas.set_params({
            'sod_mm': float(self.sp_sod.value()),
            'sdd_mm': float(self.sp_sdd.value()),
            'vol_x': int(self.sp_vx.value()),
            'vol_y': int(self.sp_vy.value()),
            'vol_z': int(self.sp_vz.value()),
            'vox_mm': float(self.sp_vox.value()),
            'det_width': int(self.sp_width.value()),
            'det_height': int(self.sp_height.value()),
            'px_u_mm': float(self.sp_pu.value()),
            'px_v_mm': float(self.sp_pv.value()),
            'rotation_mode': 'gantry' if self.cb_rotmode.currentIndex() == 0 else 'sample'
        })

    def _collect_params(self):
        p = {}
        p['dtype'] = self.cb_dtype.currentText()
        p['little_endian'] = (self.cb_endian.currentText() == "little")
        p['width'] = int(self.sp_width.value())
        p['height'] = int(self.sp_height.value())
        p['count'] = int(self.sp_count.value())
        p['header_skip'] = int(self.sp_hdr.value())
        p['border_crop'] = self.params.get('border_crop', [0,0,0,0])
        p['sod_mm'] = float(self.sp_sod.value())
        p['sdd_mm'] = float(self.sp_sdd.value())
        p['px_u_mm'] = float(self.sp_pu.value())
        p['px_v_mm'] = float(self.sp_pv.value())
        p['angle_start_deg'] = float(self.sp_angle0.value())
        p['angle_step_deg'] = float(self.sp_step.value())
        p['clockwise'] = bool(self.rb_clock.isChecked())
        p['filter'] = self.cb_filter.currentText()
        p['angle_batch'] = int(self.sp_batch.value())
        p['vox_mm'] = float(self.sp_vox.value())
        p['vol_x'] = int(self.sp_vx.value())
        p['vol_y'] = int(self.sp_vy.value())
        p['vol_z'] = int(self.sp_vz.value())
        p['rotation_mode'] = 'gantry' if self.cb_rotmode.currentIndex() == 0 else 'sample'
        return p

# --------------------------- 3-slice viewer ---------------------------

class SliceViewer(QtWidgets.QDialog):
    def __init__(self, vol_u16):
        super().__init__()
        self.setWindowTitle("3D Slice Viewer — Orthogonal Views")
        self.resize(1100, 700)
        self.setStyleSheet("""
            QDialog {
                background-color: #1E1E1E;
            }
        """)
        
        self.vol = vol_u16
        z, y, x = vol_u16.shape
        self.idx = [z//2, y//2, x//2]
        
        lay = QtWidgets.QGridLayout(self)
        lay.setSpacing(12)
        
        labels = ["🔵 Axial (Z)", "🟢 Coronal (Y)", "🔴 Sagittal (X)"]
        for i, label in enumerate(labels):
            lbl = QtWidgets.QLabel(label)
            lbl.setStyleSheet("font-weight: bold; font-size: 13px; color: #4A90E2;")
            lbl.setAlignment(Qt.AlignCenter)
            if i < 2:
                lay.addWidget(lbl, 0, i)
            else:
                lay.addWidget(lbl, 2, 0, 1, 2)
        
        self.canv = [ImageCanvas(), ImageCanvas(), ImageCanvas()]
        lay.addWidget(self.canv[0], 1, 0)
        lay.addWidget(self.canv[1], 1, 1)
        lay.addWidget(self.canv[2], 3, 0, 1, 2)
        
        self.sld = [QtWidgets.QSlider(Qt.Horizontal) for _ in range(3)]
        for i, s in enumerate(self.sld):
            s.setMinimum(0)
            s.setMaximum(vol_u16.shape[i] - 1)
            s.setValue(self.idx[i])
            s.valueChanged.connect(self.redraw)
            if i < 2:
                lay.addWidget(s, 4, i)
            else:
                lay.addWidget(s, 5, 0, 1, 2)
        
        self.redraw()
    
    def redraw(self):
        zc, yc, xc = (self.sld[0].value(), self.sld[1].value(), self.sld[2].value())
        self.canv[0].set_image(self.vol[zc, :, :])
        self.canv[1].set_image(self.vol[:, yc, :])
        self.canv[2].set_image(self.vol[:, :, xc])

# --------------------------- main ---------------------------

def main():
    app = QtWidgets.QApplication(sys.argv)
    
    font = QtGui.QFont("Segoe UI", 10)
    app.setFont(font)
    
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()