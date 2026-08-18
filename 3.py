"""
Dataset loaders for QESS-Mark.

Real datasets you can drop in (see run.py CONFIG):
  * Images : Kodak, DIV2K, COCO, BOSSBase  -> load_folder(path)
  * Color  : same folders (reads as RGB)   -> load_color_folder(path)
  * Video  : DAVIS, UVG, or any .mp4/.avi  -> load_videos_from_folder(path)

If no path is given, procedural 'natural-like' data is generated so the code
runs anywhere. THE PAPER NUMBERS SO FAR USED THE PROCEDURAL DATA; point the
CONFIG at a real folder to evaluate on Kodak/DIV2K/DAVIS.
"""
import os, glob
import numpy as np
import cv2


def _prep(img, size):
    if img is None: return None
    if img.ndim == 3: img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float64)
    if img.max() > 1.0: img /= 255.0
    return np.clip(0.03 + 0.94 * img, 0.0, 1.0)


def load_folder(path, size=256, limit=None,
                exts=("png", "jpg", "jpeg", "bmp", "tif", "tiff", "pgm")):
    """Load grayscale images from a folder (recursive)."""
    files = []
    for e in exts:
        files += glob.glob(os.path.join(path, "**", "*." + e), recursive=True)
        files += glob.glob(os.path.join(path, "**", "*." + e.upper()), recursive=True)
    files = sorted(set(files))
    if limit: files = files[:limit]
    if not files:
        raise FileNotFoundError("No images found under %r" % path)
    out = [_prep(cv2.imread(f, cv2.IMREAD_GRAYSCALE), size) for f in files]
    out = [o for o in out if o is not None]
    print("[folder] loaded %d images from %s at %dx%d" % (len(out), path, size, size))
    return out


def load_color_folder(path, size=256, limit=None,
                      exts=("png", "jpg", "jpeg", "bmp", "tif", "tiff")):
    """Load COLOR images -> list of (Y, CrCb); embed in Y, keep chroma."""
    files = []
    for e in exts:
        files += glob.glob(os.path.join(path, "**", "*." + e), recursive=True)
        files += glob.glob(os.path.join(path, "**", "*." + e.upper()), recursive=True)
    files = sorted(set(files))
    if limit: files = files[:limit]
    if not files:
        raise FileNotFoundError("No color images under %r" % path)
    out = []
    for f in files:
        bgr = cv2.imread(f, cv2.IMREAD_COLOR)
        if bgr is None: continue
        bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
        ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float64) / 255.0
        Y = np.clip(0.03 + 0.94 * ycc[:, :, 0], 0, 1)
        out.append((Y, ycc[:, :, 1:]))
    print("[color] loaded %d color images from %s at %dx%d" % (len(out), path, size, size))
    return out


def load_video(path, size=256, max_frames=24, stride=1):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError("Cannot open video %r" % path)
    frames, idx = [], 0
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok: break
        if idx % stride == 0: frames.append(_prep(fr, size))
        idx += 1
    cap.release()
    if not frames: raise RuntimeError("No frames read from %r" % path)
    print("[video] loaded %d frames from %s at %dx%d" % (len(frames), path, size, size))
    return frames


def load_videos_from_folder(path, size=256, max_frames=24, max_videos=3,
                            exts=("mp4", "avi", "mov", "mkv", "y4m")):
    vids = []
    for e in exts:
        vids += glob.glob(os.path.join(path, "**", "*." + e), recursive=True)
    vids = sorted(set(vids))[:max_videos]
    if not vids:
        raise FileNotFoundError("No videos under %r" % path)
    return [load_video(v, size=size, max_frames=max_frames) for v in vids]


def color_psnr_ssim(Y, crcb, Y_wm, psnr_fn, ssim_fn):
    o = np.dstack([Y, crcb]); w = np.dstack([Y_wm, crcb])
    o_rgb = cv2.cvtColor((np.clip(o, 0, 1) * 255).astype(np.uint8), cv2.COLOR_YCrCb2RGB) / 255.0
    w_rgb = cv2.cvtColor((np.clip(w, 0, 1) * 255).astype(np.uint8), cv2.COLOR_YCrCb2RGB) / 255.0
    return psnr_fn(o_rgb, w_rgb), ssim_fn(o_rgb.mean(2), w_rgb.mean(2))


# ---------------- procedural fallback (used if no path given) ----------------
def _norm(a): a = a - a.min(); return a / (a.max() + 1e-9)


def synth_images(n=30, size=256, seed=0):
    rng = np.random.default_rng(seed); out = []
    for i in range(n):
        yy, xx = np.mgrid[0:size, 0:size] / size; k = i % 6
        if k == 0: img = _norm(np.sin(rng.integers(3, 9) * np.pi * xx + rng.random()) * np.cos(rng.integers(2, 7) * np.pi * yy))
        elif k == 1: img = _norm(cv2.GaussianBlur(rng.random((size, size)), (0, 0), sigmaX=size / 24))
        elif k == 2:
            img = np.zeros((size, size))
            for _ in range(rng.integers(4, 10)):
                cv2.circle(img, (int(rng.integers(0, size)), int(rng.integers(0, size))),
                           int(rng.integers(size // 12, size // 4)), float(rng.random()), -1)
            img = _norm(cv2.GaussianBlur(img, (0, 0), sigmaX=2))
        elif k == 3: img = _norm(np.sin(2 * np.pi * rng.integers(6, 16) * (xx + 0.3 * yy)))
        elif k == 4:
            g = _norm(rng.random((size, size))); img = _norm(cv2.Sobel(g, cv2.CV_64F, 1, 1, ksize=5) + g)
        else:
            cx, cy = rng.random(2); img = _norm(np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) * rng.integers(6, 16)))
        out.append((0.05 + 0.9 * img).astype(np.float64))
    print("[synth] generated %d procedural images at %dx%d" % (len(out), size, size))
    return out


def synth_color_images(n=24, size=256, seed=0):
    rng = np.random.default_rng(seed); out = []
    for i in range(n):
        yy, xx = np.mgrid[0:size, 0:size] / size
        r = _norm(np.sin(rng.integers(3, 8) * np.pi * xx + rng.random()) * np.cos(rng.integers(2, 6) * np.pi * yy))
        g = _norm(cv2.GaussianBlur(rng.random((size, size)), (0, 0), sigmaX=size / 20))
        b = _norm(np.sin(2 * np.pi * rng.integers(4, 12) * (xx + 0.3 * yy)))
        rgb = np.stack([r, g, b], -1)
        for _ in range(rng.integers(3, 7)):
            cv2.circle(rgb, (int(rng.integers(0, size)), int(rng.integers(0, size))),
                       int(rng.integers(size // 12, size // 4)), tuple(float(x) for x in rng.random(3)), -1)
        rgb = (np.clip(cv2.GaussianBlur(rgb, (0, 0), sigmaX=2), 0, 1) * 255).astype(np.uint8)
        ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.float64) / 255.0
        out.append((np.clip(0.03 + 0.94 * ycc[:, :, 0], 0, 1), ycc[:, :, 1:]))
    print("[synth] generated %d procedural color images at %dx%d" % (len(out), size, size))
    return out


def synth_video(n_frames=24, size=256, seed=1, motion=1.2):
    rng = np.random.default_rng(seed)
    base = _norm(cv2.GaussianBlur(rng.random((size, size)), (0, 0), sigmaX=size / 20))
    for _ in range(6):
        cv2.circle(base, (int(rng.integers(0, size)), int(rng.integers(0, size))),
                   int(rng.integers(size // 10, size // 4)), float(rng.random()), -1)
    base = _norm(cv2.GaussianBlur(base, (0, 0), sigmaX=2)); frames = []
    for t in range(n_frames):
        M = np.float32([[1, 0, motion * t], [0, 1, 0.6 * motion * t]])
        sh = cv2.warpAffine(base.astype(np.float32), M, (size, size), borderMode=cv2.BORDER_REFLECT)
        frames.append((0.05 + 0.9 * _norm(sh)).astype(np.float64))
    print("[synth] generated procedural video with %d frames at %dx%d" % (len(frames), size, size))
    return frames


def train_test_split(imgs, n_train=None, seed=0):
    rng = np.random.default_rng(seed); idx = rng.permutation(len(imgs))
    imgs = [imgs[i] for i in idx]
    if n_train is None: n_train = int(0.6 * len(imgs))
    return imgs[:n_train], imgs[n_train:]
