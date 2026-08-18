"""
============================================================================
QESS-Mark : main experiment runner
============================================================================

  >>>>>>>>>>>>>>>>>>>>  ADD YOUR DATASET HERE  <<<<<<<<<<<<<<<<<<<<
  Edit the CONFIG block below. Set the paths to your downloaded datasets.
  Leave a path as "" (empty) to use the built-in procedural fallback.

  Folder layout examples
  ----------------------
    Kodak   : /data/kodak/*.png          -> IMAGE_DIR = "/data/kodak"
    DIV2K   : /data/DIV2K_valid_HR/*.png -> IMAGE_DIR = "/data/DIV2K_valid_HR"
    COCO    : /data/coco/val2017/*.jpg   -> IMAGE_DIR = "/data/coco/val2017"
    DAVIS   : /data/DAVIS/JPEGImages/... or a folder of .mp4 files
              -> VIDEO_DIR = "/data/DAVIS/videos"   (must contain .mp4/.avi)

  Run:
    pip install numpy scipy opencv-python matplotlib
    python run.py
============================================================================
"""

# =========================== CONFIG : EDIT ME ==============================
IMAGE_DIR       = ""     # e.g. "/data/DIV2K_valid_HR"   (grayscale-embed eval)
COLOR_IMAGE_DIR = ""     # e.g. "/data/kodak"            (color eval; RGB files)
VIDEO_DIR       = ""     # e.g. "/data/DAVIS/videos"     (folder of .mp4/.avi)
VIDEO_FILE      = ""     # e.g. "/data/clip.mp4"         (single video, optional)

SIZE      = 256          # images/frames resized to SIZE x SIZE (power of two)
N_IMAGES  = 30           # max images to load (None = all)
N_SEEDS   = 10           # training seeds for the robustness table
N_ITERS   = 120          # SPSA iterations per restart
N_QUBITS  = 8            # chip length D = 2**N_QUBITS
N_BITS    = 16           # payload bits
OUTDIR    = "results"    # where CSV/JSON/figures are written
# ===========================================================================

import os, json, csv
import numpy as np
import qessmark as Q
import datasets as D


def get_images():
    if IMAGE_DIR:
        return D.load_folder(IMAGE_DIR, size=SIZE, limit=N_IMAGES)
    print("[info] IMAGE_DIR empty -> using procedural images")
    return D.synth_images(n=N_IMAGES or 30, size=SIZE, seed=0)


def get_color():
    if COLOR_IMAGE_DIR:
        return D.load_color_folder(COLOR_IMAGE_DIR, size=SIZE, limit=N_IMAGES)
    print("[info] COLOR_IMAGE_DIR empty -> using procedural color images")
    return D.synth_color_images(n=24, size=SIZE, seed=7)


def get_videos():
    if VIDEO_DIR:
        return D.load_videos_from_folder(VIDEO_DIR, size=SIZE, max_frames=24)
    if VIDEO_FILE:
        return [D.load_video(VIDEO_FILE, size=SIZE, max_frames=24)]
    print("[info] VIDEO_DIR/VIDEO_FILE empty -> using procedural videos")
    return [D.synth_video(24, SIZE, seed=s) for s in (1, 2, 3)]


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    imgs = get_images()
    train, test = D.train_test_split(imgs, seed=0)
    print("images: %d train / %d test @ %d" % (len(train), len(test), SIZE))

    # ---------- robustness parity (multi-seed, decorrelating detector) ----------
    print("\n== robustness parity (%d seeds) ==" % N_SEEDS)
    attacks = list(Q.ATTACKS) + ["gauss_0.04"]
    methods = ["PN", "Hadamard", "QESS"]
    acc = {m: {a: [] for a in attacks} for m in methods}
    psn, ssm = [], []
    for s in range(N_SEEDS):
        wm, _ = Q.train_robust(train, img_size=SIZE, n_qubits=N_QUBITS, n_bits=N_BITS,
                               n_restarts=2, n_iter=N_ITERS, master_seed=s + 1, target_psnr=42.0)
        books = {"PN": Q.pn_chips(N_BITS, wm.D, seed=s + 20),
                 "Hadamard": Q.hadamard_chips(N_BITS, wm.D, seed=s + 20),
                 "QESS": wm.chips()}
        for m, ch in books.items():
            r = Q.evaluate_chips(wm, ch, test, n_trials=3, seed=s + 7, decorrelate=True)
            for a in attacks:
                acc[m][a].append(r["ber"][a])
            if m == "QESS":
                psn.append(r["psnr"]); ssm.append(r["ssim"])
        print("  seed %d done" % (s + 1), flush=True)

    # write CSV
    with open(os.path.join(OUTDIR, "robustness.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["attack"] + [m + "_mean" for m in methods] + [m + "_std" for m in methods])
        for a in attacks:
            w.writerow([a] + ["%.3f" % np.mean(acc[m][a]) for m in methods]
                       + ["%.3f" % np.std(acc[m][a]) for m in methods])
    summary = {m: float(np.mean([np.mean(acc[m][a]) for a in attacks])) for m in methods}
    print("  mean BER:", {m: round(v, 3) for m, v in summary.items()})
    print("  PSNR=%.1f SSIM=%.3f" % (np.mean(psn), np.mean(ssm)))

    # ---------- informed-attacker (security) ----------
    print("\n== informed-attacker ==")
    wm, _ = Q.train_robust(train, img_size=SIZE, n_qubits=N_QUBITS, n_bits=N_BITS,
                           n_restarts=3, n_iter=N_ITERS, master_seed=1, target_psnr=42.0)
    qess = wm.chips(); had = Q.hadamard_chips(N_BITS, wm.D, seed=999)
    pn = Q.pn_chips(N_BITS, wm.D, seed=424242)
    rng = np.random.default_rng(0)
    att = {"Hadamard": [], "PN": [], "QESS": []}
    for img in test[:8]:
        for _ in range(4):
            bits = rng.integers(0, 2, N_BITS)
            wq = wm.embed(img, bits, chips=qess); wh = wm.embed(img, bits, chips=had); wp = wm.embed(img, bits, chips=pn)
            att["Hadamard"].append(Q.ber(bits, wm.extract(wh, chips=had)[0]))  # attacker = public matrix
            att["PN"].append(np.mean([Q.ber(bits, wm.extract(wp, chips=Q.pn_chips(N_BITS, wm.D, seed=int(rng.integers(1, 1e8))))[0]) for _ in range(20)]))
            bq = []
            for _ in range(20):
                clone = Q.QESSMark(img_size=SIZE, n_qubits=N_QUBITS, n_bits=N_BITS, key_seed=int(rng.integers(1, 1e8)), alpha=wm.alpha)
                clone.params = wm.params.copy(); clone.coeff_idx = wm.coeff_idx.copy()
                bq.append(Q.ber(bits, clone.extract(wq, chips=clone.chips())[0]))
            att["QESS"].append(np.mean(bq))
    print("  attacker BER: Hadamard=%.3f PN=%.3f QESS=%.3f"
          % (np.mean(att["Hadamard"]), np.mean(att["PN"]), np.mean(att["QESS"])))

    # ---------- color ----------
    print("\n== color ==")
    col = get_color(); Ys = [c[0] for c in col]
    wmc, _ = Q.train_robust(Ys[:max(4, int(0.7 * len(Ys)))], img_size=SIZE, n_qubits=N_QUBITS,
                            n_bits=N_BITS, n_restarts=3, n_iter=N_ITERS, master_seed=1, target_psnr=42.0)
    chc = wmc.chips(); rng = np.random.default_rng(0)
    catk = ["clean", "jpeg_q50", "gauss_0.06", "blur_3", "crop_0.5"]
    cber = {a: [] for a in catk}; cp = []
    for Y, crcb in col[max(4, int(0.7 * len(Ys))):]:
        for _ in range(5):
            bits = rng.integers(0, 2, N_BITS); w = wmc.embed(Y, bits, chips=chc)
            p, _ = D.color_psnr_ssim(Y, crcb, w, Q.psnr, Q.ssim); cp.append(p)
            for a in catk:
                wa = Q.apply_named(a, w, seed=int(rng.integers(1e6)))
                cber[a].append(Q.ber(bits, wmc.extract(wa, chips=chc)[0]))
    print("  color PSNR=%.1f | BER:" % np.mean(cp), {a: round(np.mean(cber[a]), 3) for a in catk})

    # ---------- video ----------
    print("\n== video ==")
    videos = get_videos()
    pool = [f for v in videos for f in v]
    wmv, _ = Q.train_robust(pool, img_size=SIZE, n_qubits=N_QUBITS, n_bits=N_BITS,
                            n_restarts=2, n_iter=N_ITERS, master_seed=1, target_psnr=42.0)
    chv = wmv.chips(); rng = np.random.default_rng(5)
    for drop in [0.0, 0.3, 0.5]:
        pcl = []
        for frames in videos:
            bits = rng.integers(0, 2, N_BITS)
            wf = [wmv.embed(f, bits, chips=Q.rotate_chips(chv, t)) for t, f in enumerate(frames)]
            n = len(wf); nd = int(round(drop * n))
            keep = [i for i in range(n) if i not in set(rng.choice(n, nd, replace=False).tolist())] or [0]
            r = np.zeros(N_BITS)
            for t in keep:
                _, rr = wmv.extract(Q.a_jpeg(wf[t], quality=50), chips=Q.rotate_chips(chv, t)); r += rr
            pcl.append(Q.ber(bits, (r > 0).astype(int)))
        print("  drop %2d%% -> BER %.3f" % (int(drop * 100), np.mean(pcl)))

    json.dump({"robustness_mean": summary, "psnr": float(np.mean(psn)), "ssim": float(np.mean(ssm)),
               "attacker": {k: float(np.mean(v)) for k, v in att.items()},
               "color_psnr": float(np.mean(cp))},
              open(os.path.join(OUTDIR, "summary.json"), "w"), indent=1)
    print("\nSaved %s/robustness.csv and %s/summary.json" % (OUTDIR, OUTDIR))


if __name__ == "__main__":
    main()
