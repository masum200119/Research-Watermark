# QESS-Mark — runnable code with dataset support

Keyed, learnable quantum-entangled spread-spectrum watermarking, with a
decorrelating detector, informed-attacker security test, color support, NISQ
noise model, and multi-seed evaluation.

## Install
```bash
pip install numpy scipy opencv-python matplotlib
```

## >>> WHERE TO ADD YOUR DATASET <<<
Open **`run.py`** and edit the CONFIG block at the top:

```python
IMAGE_DIR       = ""   # grayscale-embed eval : e.g. "/data/DIV2K_valid_HR"
COLOR_IMAGE_DIR = ""   # color eval (RGB)     : e.g. "/data/kodak"
VIDEO_DIR       = ""   # folder of .mp4/.avi  : e.g. "/data/DAVIS/videos"
VIDEO_FILE      = ""   # single video (opt.)  : e.g. "/data/clip.mp4"
```
* Leave a path **empty** (`""`) to use the built-in procedural data.
* Any folder of `.png/.jpg/...` works (searched recursively).
* Images/frames are auto-resized to `SIZE` (default 256).

### Getting the standard datasets
| Dataset | What | Put the folder at | Set |
|---|---|---|---|
| **Kodak** | 24 PNGs | `/data/kodak/` | `COLOR_IMAGE_DIR` (or `IMAGE_DIR`) |
| **DIV2K** | HR PNGs (valid set) | `/data/DIV2K_valid_HR/` | `IMAGE_DIR` |
| **COCO** | `val2017/*.jpg` | `/data/coco/val2017/` | `IMAGE_DIR` |
| **DAVIS** | convert clips to `.mp4` | `/data/DAVIS/videos/` | `VIDEO_DIR` |
| **UVG** | `.mp4`/`.y4m` clips | `/data/UVG/` | `VIDEO_DIR` |

> DAVIS ships as frame folders; make videos once with, e.g.,
> `ffmpeg -framerate 24 -i JPEGImages/480p/bear/%05d.jpg /data/DAVIS/videos/bear.mp4`

## Run
```bash
python run.py
```
Outputs go to `results/`:
* `robustness.csv` — per-attack BER (mean & std over seeds) for PN / Hadamard / QESS
* `summary.json`   — headline numbers (means, PSNR/SSIM, attacker BER, color PSNR)

## Files
```
qessmark.py   core: VQC simulator, Haar DWT, attacks, metrics, QESS engine,
              PN/Hadamard baselines, SPSA trainer, decorrelating detector, NISQ
datasets.py   loaders: load_folder / load_color_folder / load_videos_from_folder
              (+ procedural fallbacks). THIS is where dataset reading happens.
run.py        CONFIG block (add dataset paths) + the 4 experiments
```

## Notes
* `extract(..., decorrelate=True)` (default) uses the zero-forcing detector that
  removes inter-bit interference → near-zero clean BER regardless of convergence.
* NISQ noise: `wm.chips(shots=1024, depol=0.05)` injects finite-shot +
  depolarizing noise into chip generation.
* Quantum circuit runs on the included NumPy state-vector simulator — no
  PennyLane/Qiskit and no GPU required. It maps 1:1 onto a PennyLane QNode if you
  later want real hardware.
