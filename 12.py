"""
run_real.py -- QESS-Mark on a REAL dataset, with multi-seed statistics.
=======================================================================
Usage examples:
    python run_real.py --data folder --path ./demo_imgs --video ./demo.mp4
    python run_real.py --data medmnist --flag chestmnist --limit 300
    python run_real.py --data synthetic          (fallback, no data needed)

Outputs (written to ./results_real/):
    results_mean_std.csv   BER mean+/-std per attack, per method, over seeds
    summary.txt            human-readable summary + PSNR/SSIM
"""

import os
import csv
import argparse
import numpy as np

import qessmark_single as Q
import dataset_loader as dl


def get_data(args):
    if args.data == "folder":
        imgs = dl.load_folder(args.path, size=args.size, limit=args.limit)
        train, test = dl.train_test_split(imgs, seed=0)
    elif args.data == "medmnist":
        train = dl.load_medmnist(args.flag, "train", size=args.size, limit=args.limit)
        test = dl.load_medmnist(args.flag, "test", size=args.size,
                                limit=max(30, args.limit // 3))
    else:  # synthetic
        train = Q.make_images(12, args.size, seed=0)
        test = Q.make_images(8, args.size, seed=99)
        print("[synthetic] %d train / %d test" % (len(train), len(test)))

    if args.video and os.path.exists(args.video):
        frames = dl.load_video(args.video, size=args.size, max_frames=12)
    else:
        frames = Q.make_video(12, args.size, seed=1)
        print("[video] using synthetic 12-frame clip")
    return train, test, frames


def one_seed(train, test, frames, size, n_iter, seed):
    """Train QESS for one seed; return per-method BER dicts + ours PSNR/SSIM/video."""
    wm = Q.QESSMark(img_size=size, n_qubits=8, n_layers=2, n_bits=16, alpha=0.4)
    cc0 = Q.chip_cross_correlation(wm.chips())
    tr = Q.Trainer(wm, train, target_psnr=34.0, w_orth=2.5, w_psnr=0.03, seed=seed)
    tr.fit(n_iter=n_iter, n_batch=3, verbose=False)
    chips_tr = wm.chips().copy()
    cc1 = Q.chip_cross_correlation(chips_tr)

    codebooks = {
        "PN": Q.pn_chips(16, wm.D, seed=seed + 10),
        "Hadamard": Q.hadamard_chips(16, wm.D, seed=seed + 10),
        "QESS(ours)": chips_tr,
    }
    per_method = {}
    ours_psnr = ours_ssim = None
    for name, ch in codebooks.items():
        r = Q.evaluate_chips(wm, ch, test, n_trials=5, seed=seed + 7)
        per_method[name] = r["ber"]
        if name == "QESS(ours)":
            ours_psnr, ours_ssim = r["psnr"], r["ssim"]
            attacks = r["attacks"]
    vid = Q.run_video_experiment(wm, frames, chips_tr, seed=seed + 5)
    return per_method, attacks, ours_psnr, ours_ssim, (cc0, cc1), vid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="synthetic",
                    choices=["folder", "medmnist", "synthetic"])
    ap.add_argument("--path", default="./demo_imgs")
    ap.add_argument("--flag", default="chestmnist")
    ap.add_argument("--video", default="")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    out = "results_real"
    os.makedirs(out, exist_ok=True)
    train, test, frames = get_data(args)

    methods = ["PN", "Hadamard", "QESS(ours)"]
    all_ber = {m: {} for m in methods}   # method -> attack -> list over seeds
    psnrs, ssims, ccs, vids = [], [], [], []

    for s in range(args.seeds):
        print("\n=== seed %d/%d (training %d iters) ===" % (s + 1, args.seeds, args.iters))
        per_method, attacks, ps, ss, cc, vid = one_seed(
            train, test, frames, args.size, args.iters, seed=s + 1)
        for m in methods:
            for a in attacks:
                all_ber[m].setdefault(a, []).append(per_method[m][a])
        psnrs.append(ps); ssims.append(ss); ccs.append(cc); vids.append(vid)
        print("  cross-corr %.3f->%.3f | PSNR %.2f SSIM %.3f | "
              "QESS meanBER %.3f"
              % (cc[0], cc[1], ps, ss,
                 np.mean([per_method['QESS(ours)'][a] for a in attacks])))

    # ---- aggregate ----
    def ms(vals):
        return float(np.mean(vals)), float(np.std(vals))

    csv_path = os.path.join(out, "results_mean_std.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["attack"] + ["%s_mean" % m for m in methods]
                   + ["%s_std" % m for m in methods])
        for a in attacks:
            row = [a]
            means, stds = [], []
            for m in methods:
                mu, sd = ms(all_ber[m][a])
                means.append("%.3f" % mu); stds.append("%.3f" % sd)
            w.writerow(row + means + stds)
        # mean over attacks
        row = ["MEAN"]
        for m in methods:
            allv = [v for a in attacks for v in all_ber[m][a]]
            row.append("%.3f" % np.mean(allv))
        w.writerow(row + [""] * len(methods))

    # ---- summary ----
    sum_path = os.path.join(out, "summary.txt")
    with open(sum_path, "w") as f:
        f.write("QESS-Mark real-data experiment\n")
        f.write("data=%s size=%d seeds=%d iters=%d\n"
                % (args.data, args.size, args.seeds, args.iters))
        f.write("train=%d test=%d frames=%d\n\n"
                % (len(train), len(test), len(frames)))
        f.write("Cross-corr (mean over seeds): %.3f -> %.3f\n"
                % (np.mean([c[0] for c in ccs]), np.mean([c[1] for c in ccs])))
        f.write("Embedding PSNR %.2f+/-%.2f dB, SSIM %.3f+/-%.3f\n\n"
                % (np.mean(psnrs), np.std(psnrs), np.mean(ssims), np.std(ssims)))
        f.write("BER mean+/-std over %d seeds (lower=better)\n" % args.seeds)
        f.write("%-12s %14s %14s %14s\n" % ("attack", *methods))
        for a in attacks:
            cells = []
            for m in methods:
                mu, sd = ms(all_ber[m][a])
                cells.append("%.3f+/-%.3f" % (mu, sd))
            f.write("%-12s %14s %14s %14s\n" % (a, *cells))
        f.write("%-12s " % "MEAN")
        for m in methods:
            allv = [v for a in attacks for v in all_ber[m][a]]
            f.write("%14s " % ("%.3f" % np.mean(allv)))
        f.write("\n\nVideo (QESS, mean BER over seeds):\n")
        for k in vids[0]:
            if k == "psnr":
                continue
            f.write("  %-18s %.3f\n" % (k, np.mean([v[k]["ber"] for v in vids])))

    print("\n" + open(sum_path).read())
    print("saved:", csv_path, "and", sum_path)


if __name__ == "__main__":
    main()
