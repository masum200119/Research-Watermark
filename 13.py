"""Real-data loader for QESS-Mark. Modes: folder, medmnist, video."""
import os
import glob
import numpy as np
import cv2


def _prep(img, size):
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float64)
    if img.max() > 1.0:
        img /= 255.0
    return np.clip(0.05 + 0.9 * img, 0.0, 1.0)


def load_folder(path, size=64, limit=None,
                exts=("png", "jpg", "jpeg", "bmp", "tif", "tiff")):
    files = []
    for e in exts:
        files += glob.glob(os.path.join(path, "*.%s" % e))
        files += glob.glob(os.path.join(path, "*.%s" % e.upper()))
    files = sorted(set(files))
    if limit:
        files = files[:limit]
    if not files:
        raise FileNotFoundError("No images found in %r" % path)
    imgs = [_prep(cv2.imread(f, cv2.IMREAD_GRAYSCALE), size)
            for f in files if cv2.imread(f, cv2.IMREAD_GRAYSCALE) is not None]
    print("[folder] loaded %d images from %s" % (len(imgs), path))
    return imgs


def load_medmnist(flag="chestmnist", split="train", size=64, limit=200):
    import medmnist
    from medmnist import INFO
    info = INFO[flag]
    DataClass = getattr(medmnist, info["python_class"])
    try:
        ds = DataClass(split=split, download=True, size=64)
    except TypeError:
        ds = DataClass(split=split, download=True)
    n = min(limit, len(ds))
    imgs = [_prep(np.asarray(ds[i][0]), size) for i in range(n)]
    print("[medmnist] loaded %d %s (%s) at %dx%d" % (len(imgs), flag, split, size, size))
    return imgs


def load_video(path, size=64, max_frames=12, stride=1):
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


def train_test_split(imgs, n_train=None, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(imgs))
    imgs = [imgs[i] for i in idx]
    if n_train is None:
        n_train = int(0.7 * len(imgs))
    return imgs[:n_train], imgs[n_train:]
