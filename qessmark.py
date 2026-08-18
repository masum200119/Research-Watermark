"""QESS-Mark core: VQC state-vector simulator, Haar DWT, attacks, metrics,
embedding engine, SPSA trainer, and the decorrelating detector."""
import numpy as np
import cv2
from scipy.linalg import hadamard


# ============================ quantum circuit ============================
def _ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def _rz(t):
    e = np.exp(1j * t / 2)
    return np.array([[np.conj(e), 0], [0, e]], dtype=np.complex128)


class StateVector:
    def __init__(self, n):
        self.n = n; self.dim = 2 ** n; self.reset()

    def reset(self):
        self.state = np.zeros(self.dim, dtype=np.complex128); self.state[0] = 1.0; return self

    def _apply_1q(self, U, t):
        st = self.state.reshape([2] * self.n)
        st = np.moveaxis(np.tensordot(U, st, axes=([1], [t])), 0, t)
        self.state = st.reshape(self.dim)

    def ry(self, th, q): self._apply_1q(_ry(th), q)
    def rz(self, th, q): self._apply_1q(_rz(th), q)

    def cnot(self, c, t):
        st = self.state.reshape([2] * self.n)
        idx = [slice(None)] * self.n; idx[c] = 1
        sub = st[tuple(idx)]
        st[tuple(idx)] = np.flip(sub, axis=t if t < c else t - 1)
        self.state = st.reshape(self.dim)

    def probs(self):
        p = np.abs(self.state) ** 2
        return p / (p.sum() + 1e-12)


def run_circuit(index, params, key_angles, nq, nl):
    sv = StateVector(nq)
    for q in range(nq):
        sv.ry(np.pi * ((index >> q) & 1) + key_angles[q], q)
    for l in range(nl):
        for q in range(nq):
            sv.ry(params[l, q, 0], q); sv.rz(params[l, q, 1], q)
        for q in range(nq):
            sv.cnot(q, (q + 1) % nq)
    return sv.probs()


def _nisq(p, shots=0, depol=0.0, rng=None):
    D = len(p)
    if depol > 0:
        p = (1 - depol) * p + depol * np.ones(D) / D; p = p / p.sum()
    if shots and shots > 0:
        rng = rng or np.random.default_rng()
        p = rng.multinomial(shots, p) / shots
    return p


def generate_chips(params, key_angles, nq, nl, nbits, shots=0, depol=0.0, rng=None):
    D = 2 ** nq; chips = np.zeros((nbits, D))
    for j in range(nbits):
        p = run_circuit(j, params, key_angles, nq, nl)
        if shots or depol:
            p = _nisq(p, shots=shots, depol=depol, rng=rng)
        c = p - p.mean(); chips[j] = c / (np.linalg.norm(c) + 1e-12)
    return chips


def chip_cross_correlation(ch):
    G = ch @ ch.T; k = G.shape[0]
    return np.abs(G - np.diag(np.diag(G))).sum() / (k * (k - 1) + 1e-12)


def default_params(nq, nl, seed=0):
    return np.random.default_rng(seed).uniform(-np.pi, np.pi, (nl, nq, 2))


def key_from_seed(nq, seed=1234):
    return np.random.default_rng(seed).uniform(-np.pi, np.pi, nq)


# ============================ Haar DWT ============================
_S = 1 / np.sqrt(2)


def dwt2(img):
    x = img.astype(np.float64)
    a = (x[:, 0::2] + x[:, 1::2]) * _S; d = (x[:, 0::2] - x[:, 1::2]) * _S
    LL = (a[0::2] + a[1::2]) * _S; HL = (a[0::2] - a[1::2]) * _S
    LH = (d[0::2] + d[1::2]) * _S; HH = (d[0::2] - d[1::2]) * _S
    return LL, LH, HL, HH


def idwt2(LL, LH, HL, HH):
    h, w = LL.shape; a = np.zeros((2 * h, w)); d = np.zeros((2 * h, w))
    a[0::2] = (LL + HL) * _S; a[1::2] = (LL - HL) * _S
    d[0::2] = (LH + HH) * _S; d[1::2] = (LH - HH) * _S
    x = np.zeros((2 * h, 2 * w)); x[:, 0::2] = (a + d) * _S; x[:, 1::2] = (a - d) * _S
    return x


def midband_indices(shape, n, seed):
    H, W = shape
    return np.random.default_rng(seed).permutation(2 * H * W)[:n]


# ============================ attacks ============================
def _u8(x): return np.clip(x * 255, 0, 255).astype(np.uint8)
def _f(x): return x.astype(np.float64) / 255


def a_identity(x, **k): return x.copy()
def a_jpeg(x, quality=50, **k):
    ok, e = cv2.imencode(".jpg", _u8(x), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return _f(cv2.imdecode(e, cv2.IMREAD_GRAYSCALE))
def a_gauss(x, sigma=0.05, seed=None, **k):
    return np.clip(x + np.random.default_rng(seed).normal(0, sigma, x.shape), 0, 1)
def a_snp(x, amount=0.02, seed=None, **k):
    r = np.random.default_rng(seed); o = x.copy(); m = r.random(x.shape)
    o[m < amount / 2] = 0; o[m > 1 - amount / 2] = 1; return o
def a_blur(x, ksize=3, **k):
    kk = ksize + (1 - ksize % 2); return np.clip(cv2.GaussianBlur(x, (kk, kk), 0), 0, 1)
def a_median(x, ksize=3, **k):
    kk = ksize + (1 - ksize % 2); return _f(cv2.medianBlur(_u8(x), kk))
def a_scale(x, factor=0.5, **k):
    h, w = x.shape
    s = cv2.resize(x, (max(1, int(w * factor)), max(1, int(h * factor))), interpolation=cv2.INTER_AREA)
    return np.clip(cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR), 0, 1)
def a_crop(x, keep=0.75, **k):
    h, w = x.shape; ch, cw = int(h * np.sqrt(keep)), int(w * np.sqrt(keep))
    o = np.zeros_like(x); y0, x0 = (h - ch) // 2, (w - cw) // 2
    o[y0:y0 + ch, x0:x0 + cw] = x[y0:y0 + ch, x0:x0 + cw]; return o


ATTACKS = {"clean": (a_identity, {}), "jpeg_q70": (a_jpeg, {"quality": 70}),
           "jpeg_q50": (a_jpeg, {"quality": 50}), "jpeg_q30": (a_jpeg, {"quality": 30}),
           "gauss_0.03": (a_gauss, {"sigma": 0.03}), "gauss_0.06": (a_gauss, {"sigma": 0.06}),
           "snp_0.02": (a_snp, {"amount": 0.02}), "blur_3": (a_blur, {"ksize": 3}),
           "median_3": (a_median, {"ksize": 3}), "scale_0.5": (a_scale, {"factor": 0.5}),
           "crop_0.75": (a_crop, {"keep": 0.75}), "crop_0.5": (a_crop, {"keep": 0.5})}
TRAIN_ATTACKS = ["clean", "jpeg_q50", "jpeg_q30", "gauss_0.04", "blur_3", "median_3", "scale_0.5", "crop_0.75"]


def apply_named(name, x, seed=None):
    if name == "gauss_0.04":
        return a_gauss(x, sigma=0.04, seed=seed)
    fn, kw = ATTACKS[name]; kw = dict(kw)
    if seed is not None: kw["seed"] = seed
    return fn(x, **kw)


# ============================ metrics ============================
def psnr(a, b, dr=1.0):
    m = np.mean((a - b) ** 2); return 99.0 if m <= 1e-12 else 10 * np.log10(dr ** 2 / m)
def ssim(a, b, dr=1.0):
    ma, mb = a.mean(), b.mean(); va, vb = a.var(), b.var(); cov = ((a - ma) * (b - mb)).mean()
    c1, c2 = (0.01 * dr) ** 2, (0.03 * dr) ** 2
    return ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))
def ber(bt, bp):
    return float(np.mean((np.asarray(bt) > 0).astype(int) != (np.asarray(bp) > 0).astype(int)))
def nc(bt, bp):
    bt = np.where(np.asarray(bt) > 0, 1.0, -1.0); bp = np.where(np.asarray(bp) > 0, 1.0, -1.0)
    return float(bt @ bp / (np.linalg.norm(bt) * np.linalg.norm(bp) + 1e-12))


# ============================ QESS engine ============================
class QESSMark:
    def __init__(self, img_size=256, n_qubits=8, n_layers=2, n_bits=16,
                 coeff_seed=2024, key_seed=1234, alpha=0.5):
        self.img_size = img_size; self.n_qubits = n_qubits; self.n_layers = n_layers
        self.n_bits = n_bits; self.D = 2 ** n_qubits; self.alpha = alpha
        self.key_angles = key_from_seed(n_qubits, key_seed)
        self.params = default_params(n_qubits, n_layers, seed=7)
        self.coeff_idx = midband_indices((img_size // 2, img_size // 2), self.D, coeff_seed)

    def chips(self, params=None, shots=0, depol=0.0, rng=None):
        p = self.params if params is None else params
        return generate_chips(p, self.key_angles, self.n_qubits, self.n_layers,
                              self.n_bits, shots=shots, depol=depol, rng=rng)

    def _get(self, img):
        LL, LH, HL, HH = dwt2(img)
        return np.concatenate([LH.ravel(), HL.ravel()]), (LL, LH, HL, HH)

    def _set(self, vec, bands):
        LL, LH, HL, HH = bands; n = LH.size
        return idwt2(LL, vec[:n].reshape(LH.shape), vec[n:2 * n].reshape(HL.shape), HH)

    def embed(self, img, bits, alpha=None, chips=None):
        a = self.alpha if alpha is None else alpha
        b = np.where(np.asarray(bits) > 0, 1.0, -1.0)
        if chips is None: chips = self.chips()
        vec, bands = self._get(img); vec = vec.copy()
        vec[self.coeff_idx] += a * (b[:, None] * chips).sum(0)
        return np.clip(self._set(vec, bands), 0, 1)

    def extract(self, img, chips=None, decorrelate=True):
        """Blind extraction. decorrelate=True uses the zero-forcing detector
        b=sign(G^{-1} W s) which removes inter-bit interference (default)."""
        if chips is None: chips = self.chips()
        vec, _ = self._get(img); s = vec[self.coeff_idx]; s = s - s.mean()
        r = chips @ s
        if decorrelate:
            G = chips @ chips.T
            r = np.linalg.inv(G + 1e-6 * np.eye(G.shape[0])) @ r
        return (r > 0).astype(int), r


# ============================ classical baselines ============================
def pn_chips(nbits, D, seed=0):
    c = np.random.default_rng(seed).choice([-1.0, 1.0], (nbits, D))
    c = c - c.mean(1, keepdims=True)
    return c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-12)


def hadamard_chips(nbits, D, seed=0):
    H = hadamard(D).astype(np.float64)
    rows = np.random.default_rng(seed).permutation(D)[:nbits]
    c = H[rows] - H[rows].mean(1, keepdims=True)
    return c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-12)


# ============================ SPSA trainer ============================
def _softplus(x): return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


class Trainer:
    def __init__(self, wm, imgs, target_psnr=40.0, w_orth=2.5, w_psnr=0.03, seed=0):
        self.wm = wm; self.imgs = imgs; self.tp = target_psnr
        self.wo = w_orth; self.wp = w_psnr; self.rng = np.random.default_rng(seed)
        self.ps = wm.params.shape; self.np_ = int(np.prod(self.ps))
        self.theta = np.concatenate([wm.params.ravel(), [np.log(wm.alpha)]])

    def _un(self, th):
        return th[:self.np_].reshape(self.ps), float(np.exp(th[self.np_]))

    def loss(self, th, nb=3, seed=None):
        rng = np.random.default_rng(seed); params, alpha = self._un(th)
        ch = self.wm.chips(params); Lo = chip_cross_correlation(ch); Ld = Lp = 0.0
        for i in rng.integers(0, len(self.imgs), nb):
            img = self.imgs[i]; bits = rng.integers(0, 2, self.wm.n_bits)
            b = np.where(bits > 0, 1.0, -1.0)
            w = self.wm.embed(img, bits, alpha=alpha, chips=ch)
            Lp += max(0.0, self.tp - psnr(img, w))
            atk = TRAIN_ATTACKS[rng.integers(0, len(TRAIN_ATTACKS))]
            wa = apply_named(atk, w, seed=int(rng.integers(1e6)))
            _, r = self.wm.extract(wa, chips=ch, decorrelate=False)
            Ld += _softplus(-(b * r) / (np.abs(r).mean() + 1e-6)).mean()
        return Ld / nb + self.wo * Lo + self.wp * (Lp / nb), None

    def fit(self, n_iter=150, a0=0.25, c0=0.15, nb=3):
        th = self.theta.copy(); A = 0.1 * n_iter; best = (np.inf, th.copy())
        for k in range(n_iter):
            ak = a0 / (k + 1 + A) ** 0.602; ck = c0 / (k + 1) ** 0.101
            d = self.rng.choice([-1.0, 1.0], th.shape); s = int(self.rng.integers(1e6))
            Lp, _ = self.loss(th + ck * d, nb, s); Lm, _ = self.loss(th - ck * d, nb, s)
            th = th - ak * (Lp - Lm) / (2 * ck) * d
            th[-1] = np.clip(th[-1], np.log(0.02), np.log(2.0))
            Lc, _ = self.loss(th, 6, 12345)
            if Lc < best[0]: best = (Lc, th.copy())
        p, a = self._un(best[1]); self.wm.params = p; self.wm.alpha = a
        return best[0]


def _val_ber(wm, ch, val, attacks=("clean", "jpeg_q50", "blur_3"), n=4, seed=123):
    rng = np.random.default_rng(seed); e = []
    for img in val:
        for _ in range(n):
            bits = rng.integers(0, 2, wm.n_bits); w = wm.embed(img, bits, chips=ch)
            for a in attacks:
                wa = apply_named(a, w, seed=int(rng.integers(1e6)))
                bh, _ = wm.extract(wa, chips=ch); e.append(ber(bits, bh))
    return float(np.mean(e))


def train_robust(imgs, img_size=256, n_qubits=8, n_layers=2, n_bits=16, alpha=0.5,
                 n_restarts=3, n_iter=150, master_seed=1, target_psnr=40.0):
    """Train with random restarts; keep the model with lowest validation BER."""
    nv = min(8, max(1, len(imgs) // 4)); val = imgs[:nv]; tr = imgs[nv:]
    best_wm, best = None, np.inf
    for r in range(n_restarts):
        wm = QESSMark(img_size=img_size, n_qubits=n_qubits, n_layers=n_layers,
                      n_bits=n_bits, alpha=alpha)
        wm.params = default_params(n_qubits, n_layers, seed=master_seed * 100 + r)
        Trainer(wm, tr, target_psnr=target_psnr, seed=master_seed * 10 + r).fit(n_iter=n_iter)
        vb = _val_ber(wm, wm.chips(), val)
        if vb < best: best, best_wm = vb, wm
    return best_wm, best


def evaluate_chips(wm, chips, test, n_trials=5, seed=0, decorrelate=True):
    rng = np.random.default_rng(seed); order = list(ATTACKS) + ["gauss_0.04"]
    bd = {a: [] for a in order}; ps, ss = [], []
    for img in test:
        for _ in range(n_trials):
            bits = rng.integers(0, 2, wm.n_bits); w = wm.embed(img, bits, chips=chips)
            ps.append(psnr(img, w)); ss.append(ssim(img, w))
            for a in order:
                wa = apply_named(a, w, seed=int(rng.integers(1e6)))
                bh, _ = wm.extract(wa, chips=chips, decorrelate=decorrelate)
                bd[a].append(ber(bits, bh))
    return {"psnr": float(np.mean(ps)), "ssim": float(np.mean(ss)),
            "ber": {a: float(np.mean(bd[a])) for a in order}, "attacks": order}


def rotate_chips(ch, t): return np.roll(ch, (t * 7) % ch.shape[1], axis=1)
