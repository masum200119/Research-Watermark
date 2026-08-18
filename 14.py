"""QESS-Mark core (verified)."""
import numpy as np
import cv2
from scipy.linalg import hadamard


def _ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def _rz(t):
    e = np.exp(1j * t / 2)
    return np.array([[np.conj(e), 0], [0, e]], dtype=np.complex128)


class StateVector:
    def __init__(self, n):
        self.n = n
        self.dim = 2 ** n
        self.reset()

    def reset(self):
        self.state = np.zeros(self.dim, dtype=np.complex128)
        self.state[0] = 1.0
        return self

    def _apply_1q(self, U, target):
        st = self.state.reshape([2] * self.n)
        st = np.tensordot(U, st, axes=([1], [target]))
        st = np.moveaxis(st, 0, target)
        self.state = st.reshape(self.dim)

    def ry(self, t, q):
        self._apply_1q(_ry(t), q)

    def rz(self, t, q):
        self._apply_1q(_rz(t), q)

    def cnot(self, control, target):
        st = self.state.reshape([2] * self.n)
        idx = [slice(None)] * self.n
        idx[control] = 1
        sub = st[tuple(idx)]
        st[tuple(idx)] = np.flip(sub, axis=target if target < control else target - 1)
        self.state = st.reshape(self.dim)

    def probs(self):
        p = np.abs(self.state) ** 2
        return p / (p.sum() + 1e-12)


def run_circuit(index, params, key_angles, n_qubits, n_layers):
    sv = StateVector(n_qubits)
    for q in range(n_qubits):
        bit = (index >> q) & 1
        sv.ry(np.pi * bit + key_angles[q], q)
    for l in range(n_layers):
        for q in range(n_qubits):
            sv.ry(params[l, q, 0], q)
            sv.rz(params[l, q, 1], q)
        for q in range(n_qubits):
            sv.cnot(q, (q + 1) % n_qubits)
    return sv.probs()


def generate_chips(params, key_angles, n_qubits, n_layers, n_bits):
    D = 2 ** n_qubits
    chips = np.zeros((n_bits, D))
    for j in range(n_bits):
        p = run_circuit(j, params, key_angles, n_qubits, n_layers)
        c = p - p.mean()
        chips[j] = c / (np.linalg.norm(c) + 1e-12)
    return chips


def chip_cross_correlation(chips):
    G = chips @ chips.T
    k = G.shape[0]
    off = G - np.diag(np.diag(G))
    return np.abs(off).sum() / (k * (k - 1) + 1e-12)


def default_params(n_qubits, n_layers, seed=0):
    return np.random.default_rng(seed).uniform(-np.pi, np.pi, (n_layers, n_qubits, 2))


def key_from_seed(n_qubits, seed=1234):
    return np.random.default_rng(seed).uniform(-np.pi, np.pi, n_qubits)


_ISQRT2 = 1 / np.sqrt(2)


def dwt2(img):
    x = img.astype(np.float64)
    a = (x[:, 0::2] + x[:, 1::2]) * _ISQRT2
    d = (x[:, 0::2] - x[:, 1::2]) * _ISQRT2
    LL = (a[0::2] + a[1::2]) * _ISQRT2
    HL = (a[0::2] - a[1::2]) * _ISQRT2
    LH = (d[0::2] + d[1::2]) * _ISQRT2
    HH = (d[0::2] - d[1::2]) * _ISQRT2
    return LL, LH, HL, HH


def idwt2(LL, LH, HL, HH):
    hh, wh = LL.shape
    a = np.zeros((2 * hh, wh))
    d = np.zeros((2 * hh, wh))
    a[0::2] = (LL + HL) * _ISQRT2
    a[1::2] = (LL - HL) * _ISQRT2
    d[0::2] = (LH + HH) * _ISQRT2
    d[1::2] = (LH - HH) * _ISQRT2
    x = np.zeros((2 * hh, 2 * wh))
    x[:, 0::2] = (a + d) * _ISQRT2
    x[:, 1::2] = (a - d) * _ISQRT2
    return x


def midband_indices(shape, n_coeffs, key_seed):
    H, W = shape
    return np.random.default_rng(key_seed).permutation(2 * H * W)[:n_coeffs]


def _u8(img):
    return np.clip(img * 255, 0, 255).astype(np.uint8)


def _f(img):
    return img.astype(np.float64) / 255


def a_identity(img, **k):
    return img.copy()


def a_jpeg(img, quality=50, **k):
    ok, enc = cv2.imencode(".jpg", _u8(img), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return _f(cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE))


def a_gauss(img, sigma=0.05, seed=None, **k):
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 1)


def a_snp(img, amount=0.02, seed=None, **k):
    rng = np.random.default_rng(seed)
    out = img.copy()
    m = rng.random(img.shape)
    out[m < amount / 2] = 0
    out[m > 1 - amount / 2] = 1
    return out


def a_blur(img, ksize=3, **k):
    k_ = ksize + (1 if ksize % 2 == 0 else 0)
    return np.clip(cv2.GaussianBlur(img, (k_, k_), 0), 0, 1)


def a_median(img, ksize=3, **k):
    k_ = ksize + (1 if ksize % 2 == 0 else 0)
    return _f(cv2.medianBlur(_u8(img), k_))


def a_scale(img, factor=0.5, **k):
    h, w = img.shape
    small = cv2.resize(img, (max(1, int(w * factor)), max(1, int(h * factor))),
                       interpolation=cv2.INTER_AREA)
    return np.clip(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), 0, 1)


def a_crop(img, keep=0.75, **k):
    h, w = img.shape
    ch, cw = int(h * np.sqrt(keep)), int(w * np.sqrt(keep))
    out = np.zeros_like(img)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    out[y0:y0 + ch, x0:x0 + cw] = img[y0:y0 + ch, x0:x0 + cw]
    return out


ATTACKS = {
    "clean": (a_identity, {}),
    "jpeg_q70": (a_jpeg, {"quality": 70}),
    "jpeg_q50": (a_jpeg, {"quality": 50}),
    "jpeg_q30": (a_jpeg, {"quality": 30}),
    "gauss_0.03": (a_gauss, {"sigma": 0.03}),
    "gauss_0.06": (a_gauss, {"sigma": 0.06}),
    "snp_0.02": (a_snp, {"amount": 0.02}),
    "blur_3": (a_blur, {"ksize": 3}),
    "median_3": (a_median, {"ksize": 3}),
    "scale_0.5": (a_scale, {"factor": 0.5}),
    "crop_0.75": (a_crop, {"keep": 0.75}),
    "crop_0.5": (a_crop, {"keep": 0.5}),
}
# NOTE: scale + median now INCLUDED in training so the model learns them too.
TRAIN_ATTACKS = ["clean", "jpeg_q50", "jpeg_q30", "gauss_0.04",
                 "blur_3", "median_3", "scale_0.5", "crop_0.75"]


def apply_named(name, img, seed=None):
    if name == "gauss_0.04":
        return a_gauss(img, sigma=0.04, seed=seed)
    fn, kw = ATTACKS[name]
    kw = dict(kw)
    if seed is not None:
        kw["seed"] = seed
    return fn(img, **kw)


def psnr(a, b, data_range=1.0):
    mse = np.mean((a - b) ** 2)
    return 99.0 if mse <= 1e-12 else 10 * np.log10(data_range ** 2 / mse)


def ssim(a, b, data_range=1.0):
    mu_a, mu_b = a.mean(), b.mean()
    va, vb = a.var(), b.var()
    cov = ((a - mu_a) * (b - mu_b)).mean()
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    return ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / \
           ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))


def ber(bt, bp):
    return float(np.mean((np.asarray(bt) > 0).astype(int) !=
                         (np.asarray(bp) > 0).astype(int)))


def nc(bt, bp):
    bt = np.where(np.asarray(bt) > 0, 1.0, -1.0)
    bp = np.where(np.asarray(bp) > 0, 1.0, -1.0)
    return float(bt @ bp / (np.linalg.norm(bt) * np.linalg.norm(bp) + 1e-12))


class QESSMark:
    def __init__(self, img_size=64, n_qubits=8, n_layers=2, n_bits=16,
                 coeff_seed=2024, key_seed=1234, alpha=0.4):
        self.img_size = img_size
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.n_bits = n_bits
        self.D = 2 ** n_qubits
        self.alpha = alpha
        self.key_angles = key_from_seed(n_qubits, key_seed)
        self.params = default_params(n_qubits, n_layers, seed=7)
        half = img_size // 2
        self.coeff_idx = midband_indices((half, half), self.D, coeff_seed)

    def chips(self, params=None):
        p = self.params if params is None else params
        return generate_chips(p, self.key_angles, self.n_qubits,
                              self.n_layers, self.n_bits)

    def _get_vec(self, img):
        LL, LH, HL, HH = dwt2(img)
        return np.concatenate([LH.ravel(), HL.ravel()]), (LL, LH, HL, HH)

    def _set_vec(self, vec, bands):
        LL, LH, HL, HH = bands
        n = LH.size
        return idwt2(LL, vec[:n].reshape(LH.shape),
                     vec[n:2 * n].reshape(HL.shape), HH)

    def embed(self, img, bits, alpha=None, chips=None):
        a = self.alpha if alpha is None else alpha
        b = np.where(np.asarray(bits) > 0, 1.0, -1.0)
        if chips is None:
            chips = self.chips()
        payload = a * (b[:, None] * chips).sum(0)
        vec, bands = self._get_vec(img)
        vec = vec.copy()
        vec[self.coeff_idx] += payload
        return np.clip(self._set_vec(vec, bands), 0, 1)

    def extract(self, img, chips=None):
        if chips is None:
            chips = self.chips()
        vec, _ = self._get_vec(img)
        s = vec[self.coeff_idx]
        s = s - s.mean()
        r = chips @ s
        return (r > 0).astype(int), r


def _norm(a):
    a = a - a.min()
    return a / (a.max() + 1e-9)


def make_images(n=8, size=64, seed=0):
    rng = np.random.default_rng(seed)
    imgs = []
    for i in range(n):
        yy, xx = np.mgrid[0:size, 0:size] / size
        kind = i % 4
        if kind == 0:
            img = _norm(np.sin(3 * np.pi * xx + rng.random()) *
                        np.cos(2 * np.pi * yy + rng.random()))
        elif kind == 1:
            cx, cy = rng.random(2)
            img = _norm(np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) * 8))
        elif kind == 2:
            f = rng.integers(4, 10)
            img = _norm(np.sin(2 * np.pi * f * (xx + 0.3 * yy)))
        else:
            img = _norm(cv2.GaussianBlur(rng.random((size, size)), (0, 0),
                                         sigmaX=size / 12))
        imgs.append((0.15 + 0.7 * img).astype(np.float64))
    return imgs


def make_video(n_frames=12, size=64, seed=1):
    rng = np.random.default_rng(seed)
    base = _norm(cv2.GaussianBlur(rng.random((size, size)), (0, 0), sigmaX=4))
    frames = []
    for t in range(n_frames):
        M = np.float32([[1, 0, 0.7 * t], [0, 1, 0.4 * t]])
        sh = cv2.warpAffine(base, M, (size, size), borderMode=cv2.BORDER_REFLECT)
        frames.append((0.15 + 0.7 * _norm(sh)).astype(np.float64))
    return frames


def pn_chips(n_bits, D, seed=0):
    c = np.random.default_rng(seed).choice([-1.0, 1.0], (n_bits, D))
    c = c - c.mean(1, keepdims=True)
    return c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-12)


def hadamard_chips(n_bits, D, seed=0):
    H = hadamard(D).astype(np.float64)
    rows = np.random.default_rng(seed).permutation(D)[:n_bits]
    c = H[rows] - H[rows].mean(1, keepdims=True)
    return c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-12)


def _softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


class Trainer:
    def __init__(self, wm, imgs, target_psnr=34.0, w_orth=2.5, w_psnr=0.03, seed=0):
        self.wm = wm
        self.imgs = imgs
        self.target_psnr = target_psnr
        self.w_orth = w_orth
        self.w_psnr = w_psnr
        self.rng = np.random.default_rng(seed)
        self.pshape = wm.params.shape
        self.n_param = int(np.prod(self.pshape))
        self.theta = np.concatenate([wm.params.ravel(), [np.log(wm.alpha)]])

    def _unpack(self, theta):
        params = theta[:self.n_param].reshape(self.pshape)
        alpha = float(np.exp(theta[self.n_param]))
        return params, alpha

    def loss(self, theta, n_batch=3, seed=None):
        rng = np.random.default_rng(seed)
        params, alpha = self._unpack(theta)
        chips = self.wm.chips(params)
        L_orth = chip_cross_correlation(chips)
        L_det = 0.0
        L_psnr = 0.0
        for i in rng.integers(0, len(self.imgs), n_batch):
            img = self.imgs[i]
            bits = rng.integers(0, 2, self.wm.n_bits)
            b = np.where(bits > 0, 1.0, -1.0)
            w = self.wm.embed(img, bits, alpha=alpha, chips=chips)
            L_psnr += max(0.0, self.target_psnr - psnr(img, w))
            atk = TRAIN_ATTACKS[rng.integers(0, len(TRAIN_ATTACKS))]
            wa = apply_named(atk, w, seed=int(rng.integers(1000000)))
            _, r = self.wm.extract(wa, chips=chips)
            L_det += _softplus(-(b * r) / (np.abs(r).mean() + 1e-6)).mean()
        L_det /= n_batch
        L_psnr /= n_batch
        total = L_det + self.w_orth * L_orth + self.w_psnr * L_psnr
        return total, {"det": L_det, "orth": L_orth, "psnr": L_psnr}

    def fit(self, n_iter=200, a0=0.25, c0=0.15, n_batch=3, verbose=True):
        theta = self.theta.copy()
        A = 0.1 * n_iter
        history = []
        best = (np.inf, theta.copy())
        for k in range(n_iter):
            ak = a0 / (k + 1 + A) ** 0.602
            ck = c0 / (k + 1) ** 0.101
            delta = self.rng.choice([-1.0, 1.0], theta.shape)
            s = int(self.rng.integers(1000000))
            Lp, _ = self.loss(theta + ck * delta, n_batch=n_batch, seed=s)
            Lm, _ = self.loss(theta - ck * delta, n_batch=n_batch, seed=s)
            ghat = (Lp - Lm) / (2 * ck) * delta
            theta = theta - ak * ghat
            theta[-1] = np.clip(theta[-1], np.log(0.02), np.log(2.0))
            Lc, parts = self.loss(theta, n_batch=6, seed=12345)
            history.append((k, Lc, parts["det"], parts["orth"], parts["psnr"],
                            float(np.exp(theta[-1]))))
            if Lc < best[0]:
                best = (Lc, theta.copy())
            if verbose and (k % 20 == 0 or k == n_iter - 1):
                print("iter %3d  L=%.4f  det=%.4f orth=%.4f alpha=%.3f"
                      % (k, Lc, parts["det"], parts["orth"], np.exp(theta[-1])))
        params, alpha = self._unpack(best[1])
        self.wm.params = params
        self.wm.alpha = alpha
        return history


def evaluate_chips(wm, chips, test_imgs, n_trials=5, seed=0):
    rng = np.random.default_rng(seed)
    order = list(ATTACKS.keys()) + ["gauss_0.04"]
    ber_d = {a: [] for a in order}
    psnrs, ssims = [], []
    for img in test_imgs:
        for _ in range(n_trials):
            bits = rng.integers(0, 2, wm.n_bits)
            w = wm.embed(img, bits, chips=chips)
            psnrs.append(psnr(img, w))
            ssims.append(ssim(img, w))
            for a in order:
                wa = apply_named(a, w, seed=int(rng.integers(1000000)))
                bh, _ = wm.extract(wa, chips=chips)
                ber_d[a].append(ber(bits, bh))
    return {"psnr": float(np.mean(psnrs)), "ssim": float(np.mean(ssims)),
            "ber": {a: float(np.mean(ber_d[a])) for a in order}, "attacks": order}


def _rotate(chips, t):
    return np.roll(chips, (t * 7) % chips.shape[1], axis=1)


def run_video_experiment(wm, frames, chips, seed=0):
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, wm.n_bits)
    wm_frames = [wm.embed(f, bits, chips=_rotate(chips, t))
                 for t, f in enumerate(frames)]
    ps = np.mean([psnr(frames[t], wm_frames[t]) for t in range(len(frames))])

    def attack(drop=0.0, shuffle=False, jpeg_q=None):
        n = len(wm_frames)
        keep = list(range(n))
        if drop > 0:
            d = set(rng.choice(n, int(round(drop * n)), replace=False).tolist())
            keep = [i for i in keep if i not in d]
        idxs = list(range(len(keep)))
        if shuffle:
            rng.shuffle(idxs)
        out = []
        for j in idxs:
            f = wm_frames[keep[j]]
            if jpeg_q is not None:
                f = a_jpeg(f, quality=jpeg_q)
            out.append((f, keep[j]))
        return out

    scenarios = {
        "clean_all": {},
        "drop_30%": {"drop": 0.30},
        "drop_50%": {"drop": 0.50},
        "shuffle+drop_30%": {"drop": 0.30, "shuffle": True},
        "jpeg50+drop_30%": {"drop": 0.30, "jpeg_q": 50},
    }
    res = {"psnr": float(ps)}
    for name, kw in scenarios.items():
        r_total = np.zeros(wm.n_bits)
        used = attack(**kw)
        for f, t in used:
            _, r = wm.extract(f, chips=_rotate(chips, t))
            r_total += r
        bh = (r_total > 0).astype(int)
        res[name] = {"ber": ber(bits, bh), "nc": nc(bits, bh), "frames": len(used)}
    return res


def make_val_split(train_imgs, n_val=12):
    """Split a training list into (train, val) for restart selection."""
    n_val = min(n_val, max(1, len(train_imgs) // 4))
    return train_imgs[n_val:], train_imgs[:n_val]


def _val_ber(wm, chips, val_imgs, attacks=("clean", "jpeg_q50", "blur_3"),
             n_trials=4, seed=123):
    rng = np.random.default_rng(seed)
    errs = []
    for img in val_imgs:
        for _ in range(n_trials):
            bits = rng.integers(0, 2, wm.n_bits)
            w = wm.embed(img, bits, chips=chips)
            for atk in attacks:
                wa = apply_named(atk, w, seed=int(rng.integers(1000000)))
                bh, _ = wm.extract(wa, chips=chips)
                errs.append(ber(bits, bh))
    return float(np.mean(errs))


def train_robust(train_imgs, img_size=64, n_qubits=8, n_layers=2, n_bits=16,
                 alpha=0.4, n_restarts=3, n_iter=150, master_seed=1,
                 target_psnr=34.0, verbose=False):
    """
    Train QESS with `n_restarts` random restarts, selecting the model with the
    lowest VALIDATION BER. This substantially reduces (but does not fully
    eliminate) SPSA training instability. Returns (best_wm, best_val_ber).
    """
    tr_imgs, val_imgs = make_val_split(train_imgs)
    best_wm, best_val = None, np.inf
    for r in range(n_restarts):
        wm = QESSMark(img_size=img_size, n_qubits=n_qubits, n_layers=n_layers,
                      n_bits=n_bits, alpha=alpha)
        wm.params = default_params(n_qubits, n_layers, seed=master_seed * 100 + r)
        tr = Trainer(wm, tr_imgs, target_psnr=target_psnr,
                     w_orth=2.5, w_psnr=0.03, seed=master_seed * 10 + r)
        tr.fit(n_iter=n_iter, n_batch=3, verbose=False)
        vb = _val_ber(wm, wm.chips(), val_imgs)
        if verbose:
            print("  restart %d: val_ber=%.3f xcorr=%.3f"
                  % (r, vb, chip_cross_correlation(wm.chips())))
        if vb < best_val:
            best_val, best_wm = vb, wm
    return best_wm, best_val
