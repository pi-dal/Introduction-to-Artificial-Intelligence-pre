# Introduction to Artificial Intelligence — Label-Free Live-Cell Mitotic Cycle Classification

**Team:** Guanye Li (李冠烨) · Chennan Xu (许辰楠) · Yihan Xing (邢艺瀚)  
**Slides:** [Live Slidev Deck](https://talks.pi-dal.com/2026-12-23-Label-Free-Cell-Cycle/) · [Download PPTX (with editable speaker notes)](slidev-deck/BBBC048_Slidev演示.pptx) · [Download PDF (rasterized export)](slidev-deck/BBBC048_Slidev演示.pdf)  
**License:** [MIT](LICENSE)

Classify 7 mitotic cell-cycle phases (`G1`, `S`, `G2`, `Prophase`, `Metaphase`, `Anaphase`, `Telophase`) on **32,266** Jurkat imaging flow cytometry cells from [Broad Institute BBBC048](https://bbbc.broadinstitute.org/BBBC048) **without fluorescent nuclear dye at inference time**.

---

## Why This Project

Standard fluorescence microscopy relies on DNA stains such as propidium iodide (PI), whose phototoxicity hinders non-destructive, long-term live-cell tracking. Meanwhile, BBBC048 exhibits a **955:1 class imbalance** (`97.8%` interphase cells; only **15 Anaphase** and **27 Telophase** cells in the entire 32,266-cell dataset — predicting only the majority class `G1` scores `44.4%`, while a standard cross-entropy CNN `M1` reaches `77.8%` overall accuracy with only `48.6%` balanced accuracy and `27.8%` mitotic recall).

Naively dropping the fluorescence channel (`M5`) collapses rare-phase accuracy (Metaphase recall drops to **20%**, Macro-F1 **68.8%**). We address this with a 2-channel natural-light student (**`M6_LabelFree_KD_ResNet18`**) trained via:

1. **7-Phase Cyclic Ordinal Loss** — encodes circular biological order (`G1 → … → Telophase → G1`) using soft cyclic targets, capped inverse-frequency class weights, and squared angular penalties.
2. **Small-Image ResNet-18 Adaptation** — replaces the `7×7 stride=2` stem + `MaxPool` with a `3×3 stride=1` center-cropped conv to preserve 4× spatial resolution on `66×66` cells.
3. **Cross-Modal Distillation + Virtual DNA Staining (2-Stage Protocol)** — during training only, a frozen 3-channel stained teacher (`M4*`) guides the 2-channel student (`M6`) across logits and 512-d embeddings while an auxiliary decoder reconstructs pixel-level PI fluorescence from Brightfield + Darkfield (**full image `PSNR = 33.35 dB`, `r = 0.9911`**; strictly inside the **nuclear foreground mask `ch4 > 0.05`: `PSNR = 25.12 dB`, `r = 0.9795`, `MAE = 0.0447`**, compared against a trivial Brightfield/Darkfield baseline `r = 0.3803`, `MAE = 0.2321`).
4. **Zero-Dye 4-View Rotational Inference + MC-Dropout Quality Control** — at deployment, the stained teacher and fluorescence dye are completely removed; 4 orthogonal `90°` rotations match free-spinning flow symmetry, and MC-Dropout routes the most uncertain frames for human review.

![Virtual DNA Staining from Brightfield and Darkfield](outputs/figures/fig8_virtual_staining.png)

---

## Benchmark Results (Held-Out Test Set, N = 4,840)

All 7 locally evaluated checkpoints were benchmarked under **both `1×` single-pass and `4×` rotational TTA** (`outputs/summary.json`, `outputs/confusion_matrices.json`). The table below lists each model's deployment protocol alongside the actual Colab stained teacher (`M4*`):

| Model | Inference Input | Protocol | Acc | BalAcc | Macro-F1 | Mitotic Recall | Cyclic MAE | Macro-AUC |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `M1_SimpleCNN_CE` (3-layer CNN baseline) | 3ch stained | `1×` | 77.8% | 48.6% | 51.5% | 27.8% | 0.23 steps | 95.2% |
| `M2_BioCNN_Cyclic` (residual + cyclic loss) | 3ch stained | `1×` | 78.7% | 81.7% | 76.1% | 84.7% | 0.22 steps | 96.7% |
| `M3_CBAM_Cyclic` (lightweight attention) | 3ch stained | `1×` | 78.1% | 83.0% | 81.2% | 88.1% | 0.22 steps | 96.6% |
| `M4_ResNet18_Cyclic` (local stained ref) | 3ch stained | `1×` | 80.0% | 86.5% | 85.4% | 92.0% | 0.20 steps | 97.2% |
| `M4*_Colab_Teacher` (distillation teacher) | 3ch stained | `1×` | 81.3% | **87.3%** | **88.0%** | **92.6%** | **0.19 steps** | 97.3% |
| `M5_LabelFree_CBAM` (naive no-dye baseline) | 2ch label-free | `1×` | 76.3% | 70.5% | 68.8% | 67.4% | 0.24 steps | 95.3% |
| `M6a_LabelFree_ResNet18` (no-KD control) | 2ch label-free | `4×` | 78.0% | **78.7%** | 79.3% | **81.2%** | 0.22 steps | 96.6% |
| **`M6_LabelFree_KD_ResNet18` (deployed)** | **2ch label-free** | **`4×`** | **81.4%** | 78.5% | **80.5%** | 77.0% | **0.19 steps** | **97.4%** |

### Protocol Parity & Multi-Objective Trade-Offs

- **Same-protocol comparison (`1×` vs `1×`, `4×` vs `4×`)**: Under identical `1×` single-pass inference, zero-dye `M6 (1×)` achieves `81.0%` Acc / `0.193` MAE / `97.2%` Macro-AUC (exceeding local stained `M4 (1×)` at `80.0% / 0.204 / 97.2%` and approaching the Colab teacher `M4*` at `81.3% / 0.189 / 97.3%`). Under `4×` rotational TTA, local stained `M4 (4×)` reaches `81.0% / 87.0% BalAcc / 0.192 MAE / 97.4% AUC`, while zero-dye `M6 (4×)` reaches `81.4% / 78.5% BalAcc / 0.189 MAE / 97.4% AUC`.
- **Honest trade-off (`M6` vs `M4*` and `M6a`)**: Pixel-level virtual staining (`66×66 = 4,356` targets, foreground `r = 0.9795`), soft-label distillation, and rotational averaging lift overall accuracy (`+3.4%` over `M6a`), Macro-F1 (`80.5%`), Cyclic MAE (`0.189`), and Macro-AUC (`97.4%`), matching/beating local stained `M4` on **5/7 phases** (`G1`, `S`, `Prophase`, `Anaphase`, `Telophase`) while trailing on `G2` (`81.1%` vs `89.0%`) and rare `Metaphase` (`30%` vs `90–100%` on `N=10` test cells; `M6a` keeps higher Metaphase recall at `70%` and mitotic recall at `81.2%` vs `77.0%`). All 7 Metaphase misses by `M6` land strictly on adjacent `Prophase` (zero cross-cycle jumps).
- **Manifold trajectory (`N = 1,457` stratified test cells)**: Extracting 512-d zero-dye features from `M6` (450 cells per interphase class + all 107 mitotic test cells) recovers a continuous Diffusion Map curve separating interphase and mitosis with phase-order Spearman `ρ = 0.90` (vs `0.87` for stained `M4`). Computing G1-anchored Diffusion Pseudotime yields `ρ = 0.69` (vs `0.60` for `M4`), with Telophase folding back toward G1 along the circular loop.
- **Full-test MC-Dropout quality control (`N = 4,840`, single-pass MC=12)**: Correct predictions show mean predictive entropy `0.457` vs `0.653` for errors. Routing the top `15%` highest-entropy cells to manual review raises zero-dye automated accuracy on the remaining `85%` from **`81.1% → 85.4%`**. Note: standalone MC-Dropout entropy shows limited separation on mild random synthetic corruptions (`OOD AUROC = 0.578`), while severe defocus/bubble artifacts (`H = 1.53–1.67`) are reliably flagged.

---

## Quickstart

### Prerequisites

- Python 3.12+ with [`uv`](https://docs.astral.sh/uv/)
- Node.js 20+ with [`pnpm`](https://pnpm.io/)

### 1. Install Dependencies

```bash
uv sync
# Optional (for users behind slower PyPI routes):
# uv sync --default-index https://mirrors.aliyun.com/pypi/simple
```

### 2. Download Pre-trained Checkpoints (Recommended)

Fetch the inference-ready checkpoints (`M6`, `vstain_decoder`, `M6a`, `M4`, `M5`) directly from GitHub Release `v1.0.0`:

```bash
uv run python scripts/download_weights.py
```

### 3. Or Train Models from Scratch

BBBC048 downloads automatically on first run via atomic HTTP Range requests (fetching only the `180.8 MB` `CellCycle.zip` subset instead of the `1.5 GB` archive) and caches to `data/bbbc048_cells.npz`:

```bash
# Train M1–M5 baselines and ablations locally
uv run python run_experiments.py
```

To reproduce the 2-stage cross-modal distillation and virtual DNA staining (`M6` & `M6a`) on a free Google Colab T4 GPU (**~45–55 min** end-to-end: ~11 min stained teacher `M4*`, ~11 min no-KD `M6a`, ~28 min 2-stage `M6` KD + Virtual Staining):

1. Open [`notebooks/train_m6_colab_t4.ipynb`](notebooks/train_m6_colab_t4.ipynb) in Google Colab (`Runtime → T4 GPU`) and run all cells (it executes the single canonical script [`scripts/run_m6_on_colab.py`](scripts/run_m6_on_colab.py)).
2. Place downloaded weights into `outputs/checkpoints/`:
   - `m6_best.pt` → `outputs/checkpoints/M6_LabelFree_KD_ResNet18/best.pt`
   - `m6_vstain_decoder.pt` → `outputs/checkpoints/M6_LabelFree_KD_ResNet18/vstain_decoder.pt`
   - `m6a_best.pt` → `outputs/checkpoints/M6a_LabelFree_ResNet18/best.pt`
   - `m4_best.pt` → `outputs/checkpoints/M4_ResNet18_Cyclic/best.pt` (optional)
3. Re-evaluate all models under unified `1×` / `4×` protocols and refresh figures:
   ```bash
   uv run python scripts/eval_and_refresh_m6.py
   ```

### 4. Run the Live Microscope Workbench (FastAPI + Vue 3)

```bash
cd web && pnpm install && pnpm run typecheck && pnpm run build && cd ..
uv run python server.py --port 8000
```

Open `http://127.0.0.1:8000` (bound to loopback `127.0.0.1` by default; pass `--host 0.0.0.0` explicitly only on trusted LANs) to inspect single cells with real-time **AI Virtual DNA Staining**, Grad-CAM, and light/dark fluorescence modes, run 300-cell virtual flow cytometry with sanitized CSV export, or pause/resume model training live.

![Vue 3 Live Microscope Workbench](outputs/screenshots_v2/vue_inspect_light.png)

### 5. Run Tests & View Slides

```bash
# Python unit & FastAPI security tests
uv sync --group dev
uv run pytest -v

# Interactive Slidev presentation (with presenter notes & timer)
cd slidev-deck && pnpm install && pnpm dev
```

Ready-to-present exports are checked into [`slidev-deck/`](slidev-deck/):
- [`BBBC048_Slidev演示.pptx`](slidev-deck/BBBC048_Slidev演示.pptx): 16 full-bleed high-DPI slides with editable presenter notes (timestamps `0:00–9:15`).
- [`BBBC048_Slidev演示.pdf`](slidev-deck/BBBC048_Slidev演示.pdf): rasterized 16-page presentation handout.

---

## Repository Overview

| Path | Description |
|---|---|
| [`src/`](src/) | Models (`SimpleCNN`, `BioCNN`, `CBAM`, `ResNet18Cell`, `VirtualStainDecoder`), cyclic loss, atomic HTTP-Range dataset loader, Grad-CAM, Diffusion Map manifold, and evaluation suite |
| [`scripts/`](scripts/) | Canonical Colab T4 distillation trainer (`run_m6_on_colab.py`), Release weight downloader (`download_weights.py`), unified `1×`/`4×` evaluator (`eval_and_refresh_m6.py`), Playwright UI capture, and Slidev PDF/PPTX exporters |
| [`notebooks/`](notebooks/) | Self-contained Google Colab T4 notebook ([`train_m6_colab_t4.ipynb`](notebooks/train_m6_colab_t4.ipynb)) invoking `scripts/run_m6_on_colab.py` |
| [`server.py`](server.py) & [`web/`](web/) | Hardened FastAPI backend (`weights_only=True`, path containment, inference lock) and Vue 3 + UnoCSS + `@antfu/design` workbench |
| [`slidev-deck/`](slidev-deck/) | 16-slide Slidev deck, custom Vue SVG diagrams, and exported PDF / PPTX |
| [`outputs/`](outputs/) | Unified JSON/CSV benchmarks ([`summary.json`](outputs/summary.json), [`confusion_matrices.json`](outputs/confusion_matrices.json)), figures, demo specimens, and UI screenshots |
| [`tests/`](tests/) & [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | Pytest suite (cyclic loss, architectures, MC-Dropout, path/CSV/API security) and GitHub Actions CI (`pytest`, `vue-tsc`, `vite build`, Slidev build) |

---

## Limitations & Future Work

- **Rare-class test variance & M6/M6a trade-off**: The held-out test set contains only 2 Anaphase, 4 Telophase, and 10 Metaphase cells (`M6a` hits `70%` Metaphase recall vs `30%` for `M6`, where all 7 misses land on adjacent `Prophase`). Multi-fold cross-validation and `M6 + M6a` ensembling are immediate next steps.
- **Standalone OOD calibration & Metaphase contrast**: MC-Dropout predictive entropy alone has modest separation on mild synthetic corruptions (`AUROC = 0.578`). Combining feature-space Mahalanobis / energy OOD scoring with self-supervised brightfield pretraining can improve both Metaphase sensitivity and artifact rejection.
- **Single-instrument domain**: All BBBC048 cells come from one imaging flow cytometer and one cell line (Jurkat); cross-instrument normalization and dead-cell filtering are needed before clinical or multi-lab deployment.
