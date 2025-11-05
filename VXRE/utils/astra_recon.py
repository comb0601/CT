#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cbct_recon_raw_mhd_single.py — CBCT → single .raw (uint16 LE) + .mhd, full CAL via cone_vec (mm offsets)
"""

import os, sys, argparse, threading, time, io, csv, re, math, datetime
import numpy as np
from math import floor
from tqdm import tqdm

# ===== spinner =====
def _spinner(run_fn, desc="FDK_CUDA running", interval=0.1):
    stop = threading.Event()
    def worker():
        bar = tqdm(total=0, desc=desc, dynamic_ncols=True,
                   bar_format='{desc} | Elapsed: {elapsed}', leave=False)
        while not stop.is_set():
            time.sleep(interval)
        bar.close()
    t = threading.Thread(target=worker, daemon=True); t.start()
    try:
        return run_fn()
    finally:
        stop.set(); t.join()

# ===== RAW I/O =====
DT_MAP = {"u1": np.uint8, "i1": np.int8, "u2": np.uint16, "i2": np.int16,
          "u4": np.uint32, "i4": np.int32, "f4": np.float32, "f8": np.float64}

def _numeric_files(folder):
    fs=[]
    for f in os.listdir(folder):
        n,_=os.path.splitext(f)
        if n.isdigit(): fs.append(f)
    fs.sort(key=lambda x:int(os.path.splitext(x)[0])); return fs

def load_raw(path, w, h, dtype_str="u2", little_endian=True):
    base=DT_MAP[dtype_str]; dt=np.dtype(base).newbyteorder("<" if little_endian else ">")
    arr=np.fromfile(path, dtype=dt); exp=w*h
    if arr.size!=exp: raise ValueError(f"{os.path.basename(path)} expected {exp}, got {arr.size}")
    return arr.reshape(h,w)

def load_stack(folder, w, h, count=None, dtype_str="u2", little_endian=True):
    files=_numeric_files(folder)
    if not files: raise FileNotFoundError("No numeric RAW files found")
    if count is None or count<0 or count>len(files): count=len(files)
    bar=tqdm(total=count, desc="1/5 Load RAW", unit="img", dynamic_ncols=True)
    stk=np.zeros((count,h,w), dtype=np.uint16)
    for i in range(count):
        img=load_raw(os.path.join(folder, files[i]), w, h, dtype_str, little_endian)
        if img.dtype!=np.uint16:
            smin,smax=float(img.min()),float(img.max())
            img = np.zeros_like(img, dtype=np.uint16) if smax<=smin else \
                  np.clip((img-smin)*(65535.0/(smax-smin)),0,65535).astype(np.uint16)
        stk[i]=img; bar.update(1)
    bar.close(); return stk

# ===== helpers =====
def build_angles_deg(n, step=0.25, start=0.0): return start + step*np.arange(n, dtype=np.float32)
def object_iso_pitch(px_det_mm, sod_mm, sdd_mm): return float(px_det_mm)*float(sod_mm)/float(sdd_mm)
def _nice(n, base=8): return max(base, int(base*round(float(n)/base)))
def propose_grid(U,V,views,vox_mm,px_u_mm,px_v_mm,sod_mm,sdd_mm):
    iso=object_iso_pitch((px_u_mm+px_v_mm)*0.5, sod_mm, sdd_mm)
    fov_u=U*iso; fov_v=V*iso; fov_min=min(fov_u,fov_v)
    n_fov=int(floor(fov_min/vox_mm)); n_view=int(floor((2.0/np.pi)*views))
    N=max(64, min(n_fov, n_view)); return _nice(N,8), iso, fov_u, fov_v

def estimate_I0_per_proj(img, band=24, q=99.5):
    h,w=img.shape; band=int(max(1,min(band,min(h//4,w//4))))
    border=np.concatenate([img[:band,:].ravel(),img[-band:,:].ravel(),
                           img[:,:band].ravel(),img[:,-band:].ravel()])
    return max(1.0, float(np.percentile(border,q)))

# ===== CAL read =====
def _read_text_auto(path, head_only=False, max_bytes=4096):
    with open(path,"rb") as f:
        b=f.read(max_bytes if head_only else -1)
    if b.startswith(b"\xff\xfe") or b.startswith(b"\xfe\xff") or b.count(b"\x00")>0:
        return b.decode("utf-16", errors="ignore")
    return b.decode("utf-8", errors="ignore")

def _norm(s:str)->str: return re.sub(r'[^a-z0-9]', '', s.lower())
def find_calibration_file(in_folder, explicit=""):
    if explicit and os.path.isfile(explicit): return explicit
    for name in ["calibration.txt","calibration_geometry.txt","geometry.txt","cal.txt","calib.txt","calibration.csv","calibration.tsv"]:
        p=os.path.join(in_folder,name)
        if os.path.isfile(p): return p
    for f in os.listdir(in_folder):
        if f.lower().endswith(('.txt','.csv','.tsv')): return os.path.join(in_folder,f)
    return ""

def read_calibration(path):
    txt=_read_text_auto(path); lines=[ln for ln in txt.splitlines() if ln.strip()]
    if not lines or len(lines)<2: raise ValueError("cal file parse failed (no data rows)")
    first=lines[0]; delim="\t" if "\t" in first else ("," if "," in first else None)
    rows=[]
    if delim:
        rdr=csv.reader(io.StringIO("\n".join(lines)), delimiter=delim)
        for r in rdr: rows.append([c.strip() for c in r])
    else:
        for ln in lines: rows.append(re.split(r"\s+", ln.strip()))
    headers=rows[0]; data=rows[1:]
    H=[_norm(h) for h in headers]; idx={h:i for i,h in enumerate(H)}
    def col_any(names):
        for nm in names:
            k=_norm(nm)
            if k in idx:
                i=idx[k]; vals=[]
                for r in data:
                    if i>=len(r): break
                    try: vals.append(float(r[i]))
                    except: vals.append(np.nan)
                arr=np.array(vals,dtype=np.float32); arr=arr[np.isfinite(arr)]
                if arr.size: return arr
        return None
    cal = {
        "SOD": col_any(["SOD","SID","SourceObjectDistance","SrcObjDist","SourceIsocenterDistance"]),
        "SDD": col_any(["SDD","SourceDetectorDistance","SrcDetDist","SourceImageDistance"]),
        "GantryAngle": col_any(["GantryAngle","Angle","RotationAngle","Theta","ProjAngle","SourceAngle"]),
        "InPlaneAngle": col_any(["InPlaneAngle","PanelInPlane","DetectorInPlane","Roll","Psi"]),
        "OutOfPlaneAngle": col_any(["OutOfPlaneAngle","PanelOutOfPlane","DetectorOutOfPlane","Tilt","Pitch"]),
        "DetOffsetX": col_any(["DetectorOffsetX","DetOffsetX","Detector OffsetX","OffsetU","uOffset","PanelOffsetX","ShiftU"]),
        "DetOffsetY": col_any(["DetectorOffsetY","DetOffsetY","Detector OffsetY","OffsetV","vOffset","PanelOffsetY","ShiftV"]),
        "SrcOffsetX": col_any(["SourceOffsetX","SrcOffsetX","Source OffsetX"]),
        "SrcOffsetY": col_any(["SourceOffsetY","SrcOffsetY","Source OffsetY"]),
    }
    def size(a): return (0 if a is None else int(a.size))
    print("[CAL] cols: " + ", ".join([f"{k}:{size(v)}" for k,v in cal.items()]))
    return cal

def _pad_or_trim(arr, m, fill=0.0):
    if arr is None: return None
    arr=np.asarray(arr,dtype=np.float32); arr=arr[np.isfinite(arr)]
    if arr.size==0: return None
    if arr.size>=m: return arr[:m].astype(np.float32)
    out=np.full((m,), float(fill), dtype=np.float32); out[:arr.size]=arr.astype(np.float32); return out

def prepare_params(B, cal, angle_step, angle_start):
    if cal and cal.get("GantryAngle",None) is not None and cal["GantryAngle"].size>=2:
        m=min(B, int(cal["GantryAngle"].size)); angles=cal["GantryAngle"][:m].astype(np.float32)
    else:
        m=B; angles=angle_start + angle_step*np.arange(m, dtype=np.float32)
    ip=_pad_or_trim(cal.get("InPlaneAngle",None) if cal else None, m, 0.0)
    op=_pad_or_trim(cal.get("OutOfPlaneAngle",None) if cal else None, m, 0.0)
    dx=_pad_or_trim(cal.get("DetOffsetX",None) if cal else None, m, 0.0)  # mm
    dy=_pad_or_trim(cal.get("DetOffsetY",None) if cal else None, m, 0.0)  # mm
    sx=_pad_or_trim(cal.get("SrcOffsetX",None) if cal else None, m, 0.0)  # mm
    sy=_pad_or_trim(cal.get("SrcOffsetY",None) if cal else None, m, 0.0)  # mm
    sod = float(np.median(cal["SOD"])) if (cal and cal.get("SOD") is not None and cal["SOD"].size) else None
    sdd = float(np.median(cal["SDD"])) if (cal and cal.get("SDD") is not None and cal["SDD"].size) else None
    if (sod is not None and sdd is not None) and (sod<=0 or sdd<=0 or sod>=sdd):
        print(f"[CAL] SOD/SDD invalid (SOD={sod}, SDD={sdd}) → ignore."); sod,sdd=None,None
    return m, angles, ip, op, dx, dy, sx, sy, sod, sdd

# ===== cone_vec geometry =====
def _Rz(th):
    c,s=np.cos(th),np.sin(th)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]], dtype=np.float32)

def _rodrigues(v,k_unit,ang):
    k=k_unit/ (np.linalg.norm(k_unit)+1e-12)
    v=np.asarray(v,dtype=np.float32)
    return (v*np.cos(ang) + np.cross(k,v)*np.sin(ang) + k*(np.dot(k,v))*(1-np.cos(ang))).astype(np.float32)

def build_cone_vec_vectors(U,V, angles_deg, sod_mm, sdd_mm, px_u_mm, px_v_mm,
                           inplane_deg=None, outplane_deg=None,
                           det_off_u_mm=None, det_off_v_mm=None,
                           src_off_u_mm=None, src_off_v_mm=None):
    m=len(angles_deg); vec=np.zeros((m,12), dtype=np.float32)
    y=np.array([0,1,0],dtype=np.float32); x=np.array([1,0,0],dtype=np.float32); z=np.array([0,0,1],dtype=np.float32)
    base_S0 = -sod_mm * y
    base_C0 = +(sdd_mm - sod_mm) * y
    base_u0 = px_u_mm * x
    base_v0 = px_v_mm * z
    for i in range(m):
        th=np.deg2rad(angles_deg[i]); R=_Rz(th)
        S = R @ base_S0; C = R @ base_C0; u = R @ base_u0; v = R @ base_v0
        ip = 0.0 if inplane_deg is None else np.deg2rad(inplane_deg[i])
        op = 0.0 if outplane_deg is None else np.deg2rad(outplane_deg[i])
        if abs(op)>1e-12:
            u_axis=u/ (np.linalg.norm(u)+1e-12)
            v=_rodrigues(v,u_axis,op)
        if abs(ip)>1e-12:
            n=np.cross(u,v); n_unit=n/(np.linalg.norm(n)+1e-12)
            u=_rodrigues(u,n_unit,ip); v=_rodrigues(v,n_unit,ip)
        u_hat=u/(np.linalg.norm(u)+1e-12); v_hat=v/(np.linalg.norm(v)+1e-12)
        du = 0.0 if det_off_u_mm is None else float(det_off_u_mm[i])
        dv = 0.0 if det_off_v_mm is None else float(det_off_v_mm[i])
        su = 0.0 if src_off_u_mm is None else float(src_off_u_mm[i])
        sv = 0.0 if src_off_v_mm is None else float(src_off_v_mm[i])
        C = C + du*u_hat + dv*v_hat
        S = S + su*u_hat + sv*v_hat
        vec[i,:]=np.concatenate([S,C,u,v])
    return vec

# ===== single RAW + MHD writer =====
def _ascii_safe_path(preferred_path: str, suffix=".raw") -> str:
    base=os.path.basename(preferred_path) or ("recon_result"+suffix)
    base=re.sub(r'[^A-Za-z0-9_.-]+','_',base)
    if not base.lower().endswith(suffix): base+=suffix
    stamp=datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    root=os.path.join(os.path.expandvars("%TEMP%") if os.name=='nt' else "/tmp", "cbct_out", stamp)
    os.makedirs(root, exist_ok=True)
    return os.path.abspath(os.path.join(root, base))

def _open_for_write_or_retarget(raw_path: str):
    raw_dir=os.path.dirname(raw_path) or "."
    try:
        os.makedirs(raw_dir, exist_ok=True)
        f=open(raw_path,"wb",buffering=0); return f, raw_path
    except OSError as e:
        print(f"[WARN] Cannot open for write at target ({e}). Retargeting to ASCII-safe temp …")
        alt=_ascii_safe_path(raw_path, ".raw")
        f=open(alt,"wb",buffering=0)
        print(f"[WARN] Using RAW path: {alt}")
        return f, alt

def write_mhd_for_raw(raw_path: str, X:int, Y:int, Z:int, vox_mm:float):
    stem=os.path.splitext(raw_path)[0]
    mhd_path=stem + ".mhd"
    raw_basename=os.path.basename(raw_path)  # 파일명만
    txt = (
        "ObjectType = Image\n"
        "NDims = 3\n"
        f"DimSize = {X} {Y} {Z}\n"
        f"ElementSpacing = {vox_mm:.6f} {vox_mm:.6f} {vox_mm:.6f}\n"
        "Position = 0 0 0\n"
        "TransformMatrix = 1 0 0 0 1 0 0 0 1\n"
        "ElementType = MET_USHORT\n"
        "ElementNumberOfChannels = 1\n"
        "BinaryData = True\n"
        "CompressedData = False\n"
        "HeaderSize = 0\n"
        "ElementByteOrderMSB = False\n"
        "BinaryDataByteOrderMSB = False\n"
        f"ElementDataFile = {raw_basename}\n"
    )
    with open(mhd_path, "w", encoding="ascii", newline="\n") as f:
        f.write(txt)
    print(f"[OK] Saved MHD: {mhd_path}")

class SingleRawWriter:
    """항상 단일 RAW 파일 하나로만 씀 (슬랩 단위로 순차 기록)."""
    def __init__(self, out_raw_path: str, X:int, Y:int, Z:int, vox_mm:float):
        self.X, self.Y, self.Z, self.vox_mm = X, Y, Z, vox_mm
        self._f, self.path = _open_for_write_or_retarget(out_raw_path)
        self._written = 0
    def append(self, slab_u16):
        # slab_u16: (S, Y, X), uint16, C-order
        data = slab_u16.astype(np.uint16, copy=False).tobytes(order='C')
        self._f.write(data); self._written += len(data)
    def close_and_write_mhd(self):
        self._f.flush(); self._f.close()
        write_mhd_for_raw(self.path, self.X, self.Y, self.Z, self.vox_mm)
        exp = self.X*self.Y*self.Z*2
        if self._written != exp:
            print(f"[WARN] RAW size mismatch: wrote {self._written} bytes, expected {exp}")

# ===== ASTRA (cone_vec) =====
def make_proj_geom_cone_vec(astra, U,V, vectors):
    return astra.create_proj_geom('cone_vec', int(V), int(U), vectors)

def make_vol_geom(astra, X,Y,Z, vox_mm, z_min=None, z_max=None):
    half_x=(X*vox_mm)/2.0; half_y=(Y*vox_mm)/2.0; half_z=(Z*vox_mm)/2.0
    if z_min is None or z_max is None: z_min,z_max=-half_z,+half_z
    return astra.create_vol_geom(int(X),int(Y),int(Z), -half_x,+half_x, -half_y,+half_y, float(z_min), float(z_max))

def run_fdk_full_cone_vec(P_u16, vol_dim, vectors, vox_mm, filter_type='ram-lak'):
    import astra
    B,V,U=P_u16.shape
    P=P_u16.astype(np.float32)
    bar=tqdm(total=B, desc="3/5 Normalize (-log)", unit="img", dynamic_ncols=True)
    for i in range(B):
        I0=estimate_I0_per_proj(P[i]); P[i] = -np.log(np.clip(P[i]/max(I0,1.0),1e-6,1e6)); bar.update(1)
    bar.close()
    Z,Y,X=vol_dim
    vol_geom=make_vol_geom(astra, X,Y,Z, vox_mm)
    proj_geom=make_proj_geom_cone_vec(astra, U,V, vectors)
    try:   proj_id = astra.data3d.create('-proj3d', proj_geom, P)
    except ValueError: proj_id = astra.data3d.create('-proj3d', proj_geom, np.transpose(P,(1,0,2)))
    vol_id = astra.data3d.create('-vol', vol_geom)
    cfg = astra.astra_dict('FDK_CUDA')
    cfg['ProjectionDataId']=proj_id; cfg['ReconstructionDataId']=vol_id
    cfg['option']={'FilterType': filter_type}
    alg_id=astra.algorithm.create(cfg)
    _spinner(lambda: astra.algorithm.run(alg_id), "4/5 FDK_CUDA")
    vol=astra.data3d.get(vol_id).astype(np.float32)
    astra.algorithm.delete(alg_id); astra.data3d.delete(proj_id); astra.data3d.delete(vol_id)
    return vol

def run_stream_slabbed_to_single(sink: SingleRawWriter, slab_z, angles_deg, vectors_base, U,V,X,Y,Z, vox_mm,
                                 filter_type='ram-lak', angle_batch=64, show_desc="3/5 Recon (stream-slab)"):
    import astra
    B=len(angles_deg)
    u0=vectors_base[0,6:9]; v0=vectors_base[0,9:12]
    px_u=float(np.linalg.norm(u0)); px_v=float(np.linalg.norm(v0))
    s0=vectors_base[0,0:3]; d0=vectors_base[0,3:6]; D=float(np.linalg.norm(s0-d0))
    u_mm=(np.arange(U,dtype=np.float32)-(U/2.0))*px_u
    v_mm=(np.arange(V,dtype=np.float32)-(V/2.0))*px_v
    UU,VV=np.meshgrid(u_mm,v_mm)
    W=(D/np.sqrt(D*D + UU*UU + VV*VV)).astype(np.float32)
    f=np.fft.rfftfreq(U, d=px_u); fmax=f[-1] if len(f)>1 else 1.0
    fn=f/max(fmax,1e-12); ramp=fn.copy()
    if   filter_type=='ram-lak': win=np.ones_like(fn)
    elif filter_type=='shepp-logan': win=np.sinc(fn); win[0]=1.0
    elif filter_type=='cosine': win=np.cos(np.pi*fn/2.0); win[fn>1]=0
    elif filter_type=='hann': win=0.5*(1.0+np.cos(np.pi*fn)); win[fn>1]=0
    else: win=np.ones_like(fn)
    H=(ramp*win).astype(np.float32); H[0]=0.0

    total_batches=(B+angle_batch-1)//angle_batch
    half_z=(Z*vox_mm)/2.0
    outer_slab=tqdm(total=((Z+slab_z-1)//slab_z), desc=show_desc, unit="slab", dynamic_ncols=True)
    z0=0
    while z0<Z:
        z1=min(Z, z0+slab_z); S=z1-z0
        z_min=-half_z+z0*vox_mm; z_max=-half_z+z1*vox_mm
        slab_sum=np.zeros((S,Y,X),dtype=np.float32)
        outer_batch=tqdm(total=total_batches, desc=f"  slab {z0}-{z1-1}", unit="batch", leave=False, dynamic_ncols=True)
        a0=0
        while a0<B:
            a1=min(B,a0+angle_batch)
            global GLOBAL_STACK_U16
            chunk=GLOBAL_STACK_U16[a0:a1].astype(np.float32)
            for i in range(chunk.shape[0]):
                I0=estimate_I0_per_proj(chunk[i]); chunk[i] = -np.log(np.clip(chunk[i]/max(I0,1.0),1e-6,1e6))
            chunk *= W[None,:,:]
            arr=chunk.reshape(-1,U)
            F=np.fft.rfft(arr,axis=1); F*=H[None,:]
            chunk_f=np.fft.irfft(F, n=U, axis=1).astype(np.float32).reshape(chunk.shape)
            vectors=vectors_base[a0:a1,:]
            vol_geom=make_vol_geom(astra, X,Y,S, vox_mm, z_min=z_min, z_max=z_max)
            proj_geom=make_proj_geom_cone_vec(astra, U,V, vectors)
            try:   proj_id=astra.data3d.create('-proj3d', proj_geom, chunk_f)
            except ValueError: proj_id=astra.data3d.create('-proj3d', proj_geom, np.transpose(chunk_f,(1,0,2)))
            vol_id=astra.data3d.create('-vol', vol_geom)
            cfg=astra.astra_dict('BP3D_CUDA')
            cfg['ProjectionDataId']=proj_id; cfg['ReconstructionDataId']=vol_id
            t0=time.time(); alg_id=astra.algorithm.create(cfg); astra.algorithm.run(alg_id); dt=time.time()-t0
            slab_part=astra.data3d.get(vol_id).astype(np.float32)
            astra.algorithm.delete(alg_id); astra.data3d.delete(proj_id); astra.data3d.delete(vol_id)
            slab_sum += slab_part
            outer_batch.set_postfix(batch=f"{a0}-{a1-1}", secs=f"{dt:.1f}"); outer_batch.update(1)
            a0=a1
        outer_batch.close()
        dtheta=np.deg2rad(float(np.median(np.diff(angles_deg)))) if len(angles_deg)>1 else 1.0
        slab_sum *= dtheta
        vmax=float(np.percentile(slab_sum,99.9)); vmax=1.0 if vmax<=0 else vmax
        slab_u16=np.clip((slab_sum/vmax)*65535.0,0,65535).astype(np.uint16)
        sink.append(slab_u16)   # 단일 파일로 순차 기록
        z0=z1; outer_slab.update(1)
    outer_slab.close()

# ===== main =====
def main():
    p=argparse.ArgumentParser(description="CBCT → single .raw + .mhd (cone_vec, mm offsets)")
    p.add_argument('--in_folder', default='./projection')
    p.add_argument('--out_raw',   default='recon_result.raw')
    p.add_argument('--width', type=int, default=2500)
    p.add_argument('--height',type=int, default=1200)
    p.add_argument('--count', type=int, default=-1)
    p.add_argument('--dtype', default='u2', choices=list(DT_MAP.keys()))
    p.add_argument('--little_endian', action='store_true', default=True)
    # geometry defaults
    p.add_argument('--px_u_mm', type=float, default=0.095)
    p.add_argument('--px_v_mm', type=float, default=0.095)
    p.add_argument('--sod_mm',  type=float, default=280.0)
    p.add_argument('--sdd_mm',  type=float, default=860.0)
    # angles
    p.add_argument('--angle_step_deg', type=float, default=0.25)
    p.add_argument('--angle_start_deg',type=float, default=0.0)
    # rotation & direction
    p.add_argument('--rotation', choices=['object','gantry'], default='object')
    p.add_argument('--direction',choices=['ccw','cw'], default='ccw')
    # volume
    p.add_argument('--vol_x', type=int, default=512)
    p.add_argument('--vol_y', type=int, default=512)
    p.add_argument('--vol_z', type=int, default=512)
    p.add_argument('--vox_mm', type=float, default=0.2)
    # mode/filter
    p.add_argument('--mode', default='auto', choices=['auto','fdk','stream'])
    p.add_argument('--filter', default='ram-lak', choices=['ram-lak','shepp-logan','cosine','hann'])
    p.add_argument('--angle_batch', type=int, default=64)
    # flips
    p.add_argument('--flip_u', action='store_true')
    p.add_argument('--flip_v', action='store_true')
    # cal
    p.add_argument('--cal_path', default='./calibration_geometry.txt')
    # memory
    p.add_argument('--max_ram_gb', type=float, default=8.0)
    p.add_argument('--slab_z', type=int, default=0)
    args=p.parse_args() if len(sys.argv)>1 else p.parse_args([])

    # input
    if not os.path.isdir(args.in_folder):
        try:
            from PyQt5 import QtWidgets
            app=QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
            picked=QtWidgets.QFileDialog.getExistingDirectory(None,"Select folder with RAW projections")
            if not picked: print("No folder selected. Exit."); return
            args.in_folder=picked
        except Exception:
            print(f"[ERR] No such folder: {args.in_folder}"); return

    # 1) load projections
    stack=load_stack(args.in_folder, args.width, args.height,
                     count=(None if args.count is None or args.count<0 else int(args.count)),
                     dtype_str=args.dtype, little_endian=args.little_endian)
    if args.flip_u: stack=np.flip(stack, axis=2)
    if args.flip_v: stack=np.flip(stack, axis=1)
    B,V,U=stack.shape

    # 2) calibration
    cal_path=find_calibration_file(args.in_folder, args.cal_path)
    cal=None
    if cal_path:
        print(f"[CAL] Using: {cal_path}")
        try: cal=read_calibration(cal_path)
        except Exception as e: print(f"[WARN] CAL parse failed ({e}) → using defaults.")
    m, angles_input, ip, op, dx, dy, sx, sy, sod_cal, sdd_cal = prepare_params(B, cal, args.angle_step_deg, args.angle_start_deg)

    # 3) angle sign
    sign_dir=+1.0 if args.direction=='ccw' else -1.0
    if args.rotation=='object':
        angles_deg=(-angles_input[:m]) * sign_dir
        print(f"[ANGLE] rotation=object, direction={args.direction} → -angles × {sign_dir:+.0f}")
    else:
        angles_deg=( angles_input[:m]) * sign_dir
        print(f"[ANGLE] rotation=gantry,  direction={args.direction} →  angles × {sign_dir:+.0f}")

    # 4) geometry numbers
    sod=sod_cal if sod_cal is not None else args.sod_mm
    sdd=sdd_cal if sdd_cal is not None else args.sdd_mm
    vox_mm=args.vox_mm if args.vox_mm>0 else object_iso_pitch((args.px_u_mm+args.px_v_mm)*0.5, sod, sdd)

    # 5) grid auto if needed
    X,Y,Z = args.vol_x, args.vol_y, args.vol_z
    if X<=0 or Y<=0 or Z<=0:
        N,_,_,_ = propose_grid(U,V,len(angles_deg),vox_mm,args.px_u_mm,args.px_v_mm,sod,sdd)
        X=Y=Z=N
        print(f"[AUTO] vox={vox_mm:.6f} mm, views={len(angles_deg)} → grid={N}^3")
    vol_dim=(int(Z),int(Y),int(X))

    # 6) mode & slab
    want_bytes=X*Y*Z*4.0
    limit_bytes=args.max_ram_gb*(1024**3)
    need_slab=want_bytes>limit_bytes
    if args.mode=='auto': args.mode = 'stream' if need_slab else 'fdk'
    if need_slab and args.mode=='fdk':
        print("[WARN] --mode fdk exceeds RAM; switching to streaming slab mode."); args.mode='stream'
    slab_z=int(args.slab_z)
    if args.mode=='stream':
        if slab_z<=0:
            target=limit_bytes/3.0
            slab_z=max(8, int(target//(Y*X*4.0))); slab_z=min(slab_z,Z); slab_z=max(8,int(8*round(slab_z/8)))
        print(f"[SLAB] slab_z={slab_z}")

    # 7) build vectors
    vectors=build_cone_vec_vectors(
        U,V, angles_deg, sod, sdd, args.px_u_mm, args.px_v_mm,
        inplane_deg=ip, outplane_deg=op,
        det_off_u_mm=dx, det_off_v_mm=dy,
        src_off_u_mm=sx,  src_off_v_mm=sy
    )

    # 8) reconstruct → single RAW
    global GLOBAL_STACK_U16
    GLOBAL_STACK_U16 = stack[:m]

    if args.mode=='fdk':
        # 주의: 큰 볼륨은 RAM 초과; fdk는 작은 볼륨일 때만
        vol_f32=run_fdk_full_cone_vec(GLOBAL_STACK_U16, vol_dim, vectors, vox_mm, filter_type=args.filter)
        vmax=float(np.percentile(vol_f32,99.9)); vmax=1.0 if vmax<=0 else vmax
        vol_u16=np.clip((vol_f32/vmax)*65535.0, 0, 65535).astype(np.uint16)
        f, raw_path = _open_for_write_or_retarget(args.out_raw)
        f.write(vol_u16.tobytes(order='C')); f.flush(); f.close()
        write_mhd_for_raw(raw_path, X, Y, Z, vox_mm)
        print(f"[OK] Saved RAW: {raw_path} shape(Z,Y,X)={vol_u16.shape} dtype=uint16 LE")
    else:
        sink = SingleRawWriter(args.out_raw, X, Y, Z, vox_mm)
        run_stream_slabbed_to_single(sink, slab_z, angles_deg, vectors, U,V,X,Y,Z, vox_mm,
                                     filter_type=args.filter, angle_batch=args.angle_batch)
        sink.close_and_write_mhd()
        print(f"[OK] Saved RAW(single): {sink.path} shape(Z,Y,X)=({Z},{Y},{X}) dtype=uint16 LE")

GLOBAL_STACK_U16=None

if __name__=="__main__":
    main()
