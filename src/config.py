"""项目全局配置：BBBC048 细胞周期生物学顺序、通道语义、形态学卡片与可视化配色。"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CKPT_DIR = OUTPUT_DIR / "checkpoints"
FIG_DIR = OUTPUT_DIR / "figures"
SAMPLE_DIR = OUTPUT_DIR / "samples"

# 官方 Broad Institute BBBC048 精准 HTTP Range（跳过 902MB scRNA.tar.gz，直取 180.82MB CellCycle.zip）
BBBC048_ZIP_URL = "https://data.broadinstitute.org/bbbc/BBBC048/BBBC048v1.zip"
BBBC048_GT_URL = "https://data.broadinstitute.org/bbbc/BBBC048/Ground_truth.lst"
CELLCYCLE_BYTE_START = 1238263214
CELLCYCLE_BYTE_END = 1419087746  # inclusive, 180,824,533 bytes

# 严格按真实生物学有丝分裂闭环顺序编码（0..6）
PHASE_NAMES = [
    "G1",
    "S",
    "G2",
    "Prophase",
    "Metaphase",
    "Anaphase",
    "Telophase",
]

PHASE_CN = {
    "G1": "G1 期（DNA 合成前期）",
    "S": "S 期（DNA 复制期）",
    "G2": "G2 期（有丝分裂准备期）",
    "Prophase": "前期（Prophase）",
    "Metaphase": "中期（Metaphase）",
    "Anaphase": "后期（Anaphase）",
    "Telophase": "末期（Telophase）",
}

PHASE_SHORT_CN = [
    "G1",
    "S",
    "G2",
    "前期\nPro",
    "中期\nMeta",
    "后期\nAna",
    "末期\nTelo",
]

# 细胞周期连续色谱（从间期蓝绿过渡到有丝分裂期暖橙紫，呈现环状连续感）
PHASE_COLORS = [
    "#2E86AB",  # G1 - 钴蓝
    "#1B998B",  # S - 青绿
    "#68B684",  # G2 - 嫩绿
    "#F4A261",  # Prophase - 琥珀橙
    "#E76F51",  # Metaphase - 珊瑚红
    "#C81D25",  # Anaphase - 猩红
    "#7B2CBF",  # Telophase - 紫罗兰
]

# 通道索引严格对应 data.py 中打包的 [Ch3, Ch6, Ch4]
# 0: Ch3 Brightfield (明场透射光, 无标记)
# 1: Ch6 Darkfield   (暗场侧向散射光 SSC, 无标记)
# 2: Ch4 PI DNA      (碘化丙啶核荧光, 需染色)
CHANNEL_NAMES = [
    "Ch3 明场 (Brightfield)",
    "Ch6 暗场散射 (Darkfield/SSC)",
    "Ch4 核荧光 (PI DNA)",
]

LABEL_FREE_INDICES = [0, 1]  # 仅明场 + 暗场，完全屏蔽荧光染色通道
FULL_CHANNEL_INDICES = [0, 1, 2]

PHASE_BIOLOGY_CARDS = {
    "G1": "细胞体积较小、核型规则呈单一圆形，DNA 含量为 2N；处于蛋白合成与生长准备阶段。",
    "S": "细胞开始增大、核荧光强度介于 2N~4N 之间；染色质进行半保留复制，暗场颗粒散射略增。",
    "G2": "细胞明显增大、DNA 含量达到 4N，核仍呈完整球形；准备进入核膜解体与纺锤体组装。",
    "Prophase": "有丝分裂起始：染色质高度浓缩成可见条状，核仁逐渐消失，荧光信号呈现致密斑块纹理。",
    "Metaphase": "染色质凝缩达极致并整齐排列于细胞中央赤道板，核荧光呈典型高亮带状/棒状分布。",
    "Anaphase": "姐妹染色单体在纺锤丝牵引下向细胞两极分离，呈清晰的“双叶对称”荧光分布（极稀有态，仅占 0.05%）。",
    "Telophase": "两团子代染色体到达两极、细胞质开始缢裂（胞质分裂），明场可见细胞拉长呈哑铃形。",
}
