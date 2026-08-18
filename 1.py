"""
dataset_loader.py  --  real-data loading for QESS-Mark
======================================================
Three ways to supply data, all returning the SAME format the pipeline expects:
a list of float64 grayscale images in [0,1] of shape (size, size), size a power
of two (default 64).

  MODE A  load_folder(path)      : your own images (png/jpg/bmp/tif) in a folder
  MODE B  load_medmnist(flag)    : auto-download MedMNIST (e.g. 'chestmnist')
  MODE C  load_video(path)       : frames from a video file (mp4/avi/...)

Only numpy + opencv are required. MedMNIST mode additionally needs
`pip install medmnist` (which pulls in torch/torchvision-free numpy arrays).
"""

import os
import glob
import numpy as np
import cv2


# ---------------------------------------------------------------------------
def _prep(img_gray_uint8_or_float, size):
    """Grayscale -> resize to (size,size) -> float64 in [0,1]."""
    img = img_gray_uint8_or_float
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float64)
    if img.max() > 1.0:
        img /= 255.0
    # keep away from hard 0/1 so the watermark has headroom both directions
    return np.clip(0.05 + 0.9 * img, 0.0, 1.0)


# ---------------------------------------------------------------------------
def load_folder(path, size=64, limit=None, exts=("png", "jpg", "jpeg",
                                                 "bmp", "tif", "tiff")):
    """MODE A: load every image file in `path`."""
    files = []
    for e in exts:
        files += glob.glob(os.path.join(path, "*.%s" % e))
        files += glob.glob(os.path.join(path, "*.%s" % e.upper()))
    files = sorted(set(files))
    if limit:
        files = files[:limit]
    if not files:
        raise FileNotFoundError("No images found in %r" % path)
    imgs = []
    for f in files:
        raw = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if raw is None:
            continue
        imgs.append(_prep(raw, size))
    print("[folder] loaded %d images from %s" % (len(imgs), path))
    return imgs


# ---------------------------------------------------------------------------
def load_medmnist(flag="chestmnist", split="train", size=64, limit=200):
    """
    MODE B: load a MedMNIST 2-D dataset (needs `pip install medmnist`).
    `flag` examples: 'chestmnist', 'pneumoniamnist', 'breastmnist',
    'dermamnist', 'organamnist', ...
    """
    import medmnist
    from medmnist import INFO
    info = INFO[flag]
    DataClass = getattr(medmnist, info["python_class"])
    # size_flag picks the native resolution (28/64/128/224); we take >=64 then resize
    try:
        ds = DataClass(split=split, download=True, size=64)
    except TypeError:
        ds = DataClass(split=split, download=True)  # older API (28x28 only)
    imgs = []
    n = min(limit, len(ds))
    for i in range(n):
        arr = np.asarray(ds[i][0])          # PIL/np, grayscale
        imgs.append(_prep(arr, size))
    print("[medmnist] loaded %d %s (%s) images at %dx%d"
          % (len(imgs), flag, split, size, size))
    return imgs


# ---------------------------------------------------------------------------
def load_video(path, size=64, max_frames=12, stride=1):
    """MODE C: read frames from a video file -> list of grayscale patches."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError("Cannot open video %r" % path)
    frames, idx = [], 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            frames.append(_prep(frame, size))
        idx += 1
    cap.release()
    if not frames:
        raise RuntimeError("No frames read from %r" % path)
    print("[video] loaded %d frames from %s" % (len(frames), path))
    return frames


# ---------------------------------------------------------------------------
def train_test_split(imgs, n_train=None, seed=0):
    """Shuffle and split a list of images into (train, test)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(imgs))
    imgs = [imgs[i] for i in idx]
    if n_train is None:
        n_train = int(0.7 * len(imgs))
    return imgs[:n_train], imgs[n_train:]
