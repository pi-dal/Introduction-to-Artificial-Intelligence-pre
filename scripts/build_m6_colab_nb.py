"""生成薄封装、与 scripts/run_m6_on_colab.py 100% 单一数据源一致的 Colab T4 训练 Notebook。"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/pi-dal/Introduction-to-Artificial-Intelligence-pre.git"


def build_notebook(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "accelerator": "GPU",
    }
    cells = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
    code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

    md(f"""
# BBBC048 Label-Free Cell Cycle — Colab T4 Reproduction (`M4` Teacher + `M6a` + `M6` Two-Stage KD & Virtual Staining)

- **Repository**: [{REPO_URL}]({REPO_URL})
- **Hardware**: Google Colab Tesla T4 GPU (`Runtime -> Change runtime type -> T4 GPU`)
- **Estimated Wall-Clock Runtime on T4**: **~45–55 minutes** total (~11 min for 3ch Teacher `M4` 16 epochs + ~11 min for 2ch `M6a` control 16 epochs + ~28 min for 2ch `M6` Stage-1 22 epochs & Stage-2 6 epochs class-weighted refinement).
- **Single Source of Truth**: This notebook clones the repository and executes `scripts/run_m6_on_colab.py` directly so hyperparameters never drift.

### Local Checkpoint Placement After Download
Place downloaded files into your local checkout at:
- `/content/m6_best.pt` -> `outputs/checkpoints/M6_LabelFree_KD_ResNet18/best.pt`
- `/content/m6_vstain_decoder.pt` -> `outputs/checkpoints/M6_LabelFree_KD_ResNet18/vstain_decoder.pt`
- `/content/m6a_best.pt` -> `outputs/checkpoints/M6a_LabelFree_ResNet18/best.pt`
- `/content/m4_best.pt` -> `outputs/checkpoints/M4_ResNet18_Cyclic/best.pt`
""")

    code("""
import torch, subprocess
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print(subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"]).decode())
""")

    code(f"""
import os
from pathlib import Path

REPO_DIR = Path("/content/Introduction-to-Artificial-Intelligence-pre")
if not REPO_DIR.exists():
    !git clone {REPO_URL} {{REPO_DIR}}
else:
    !git -C {{REPO_DIR}} pull --ff-only

os.chdir(REPO_DIR)
!ls -la scripts/run_m6_on_colab.py
""")

    code("""
# Runs M4 (3ch teacher) + M6a (2ch control) + M6 (2ch Stage-1 + Stage-2 class-weighted KD & Virtual DNA Staining)
!python3 scripts/run_m6_on_colab.py
""")

    code("""
import json
from IPython.display import Image, display

summary = json.loads(open("/content/m6_colab_summary.json", encoding="utf-8").read())
print(json.dumps(summary, indent=2, ensure_ascii=False))
display(Image("/content/fig_virtual_staining.png", width=950))
""")

    code("""
# Optional: package all trained artifacts into a single zip for download
!zip -j /content/m6_trained_weights.zip \
    /content/m6_best.pt \
    /content/m6_vstain_decoder.pt \
    /content/m6a_best.pt \
    /content/m4_best.pt \
    /content/m6_colab_summary.json \
    /content/fig_virtual_staining.png
!ls -lh /content/m6_trained_weights.zip
""")

    nb["cells"] = cells
    nbf.write(nb, out_path)
    print(f"Generated canonical Colab notebook: {out_path}")


if __name__ == "__main__":
    build_notebook(ROOT / "notebooks" / "train_m6_colab_t4.ipynb")
