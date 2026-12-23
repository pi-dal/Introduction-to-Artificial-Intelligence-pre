"""使用 Playwright + Chrome 抓取全新 Vue 3 + UnoCSS + @antfu/design 生物感工作台实机截图（日间与荧光暗室双模式）。"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "screenshots_v2"
URL = "http://127.0.0.1:8000/"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        launch_kw = {"executable_path": chrome, "headless": True} if Path(chrome).exists() else {"headless": True}
        browser = p.chromium.launch(**launch_kw)
        context = browser.new_context(
            viewport={"width": 1440, "height": 860},
            device_scale_factor=2,
        )
        page = context.new_page()
        page.goto(URL, wait_until="domcontentloaded", timeout=30000)
        # 等待首屏真实 Anaphase 细胞推理与 Grad-CAM 加载完成
        page.wait_for_selector("text=高置信度自动判读通过", timeout=30000)
        time.sleep(1.2)

        # 1) 日间模式 · 单细胞显微诊断（默认 M6 2ch 零染色 + Metaphase + 切换到 AI 虚拟荧光染色视图）
        vbtn = page.locator("button:has-text('AI 虚拟荧光')").first
        if vbtn.count() > 0:
            vbtn.click()
            time.sleep(0.5)
        page.screenshot(path=str(OUT_DIR / "vue_inspect_light.png"), full_page=False)
        print("Captured vue_inspect_light.png (M6 2ch + AI Virtual Stain)")

        # 2) 切换荧光暗室模式 · 同页 Anaphase 暗室视觉（细胞核荧光与生命绿光极具冲击力）
        page.locator("button[title='切换荧光暗室模式'], button[aria-label='切换荧光暗室模式']").first.click()
        time.sleep(0.8)
        page.screenshot(path=str(OUT_DIR / "vue_inspect_dark.png"), full_page=False)
        print("Captured vue_inspect_dark.png")

        # 3) 暗室模式下点击 OOD 伪影样本，展示真实贝叶斯拒识预警
        page.locator("button:has-text('OOD')").first.click()
        page.wait_for_selector("text=贝叶斯不确定性预警", timeout=25000)
        time.sleep(0.8)
        page.screenshot(path=str(OUT_DIR / "vue_inspect_ood_dark.png"), full_page=False)
        print("Captured vue_inspect_ood_dark.png")

        # 切回日间模式抓取虚拟流式细胞仪与训练状态机
        page.locator("button[title='切换日间显微模式'], button[aria-label='切换日间显微模式']").first.click()
        time.sleep(0.6)

        # 4) 虚拟流式细胞仪（300 细胞自动统计 + PI/MI + 比例条 + 排序表）
        page.get_by_role("tab", name="虚拟流式细胞仪").click()
        page.wait_for_selector("text=细胞群落周期分布", timeout=25000)
        time.sleep(1.0)
        page.screenshot(path=str(OUT_DIR / "vue_cytometer_light.png"), full_page=False)
        print("Captured vue_cytometer_light.png")

        # 5) 模型控训状态机（快速 2 轮实测展示实时双曲线 + 4 类断点 + 日志）
        page.get_by_role("tab", name="模型控训状态机").click()
        time.sleep(0.6)
        exp_inp = page.locator("input[value='BioLab_CBAM_Live']").first
        if exp_inp.count() > 0:
            exp_inp.fill("UI_Live_Verify")
        page.get_by_role("button", name="从头开始").click()
        deadline = time.time() + 75
        while time.time() < deadline:
            txt = page.inner_text("body")
            if "Epoch 02/" in txt:
                break
            time.sleep(2.0)
        page.get_by_role("button", name="暂停并存盘").click()
        pause_wait = time.time() + 35
        while time.time() < pause_wait:
            txt = page.inner_text("body")
            if "paused" in txt.lower():
                break
            time.sleep(1.5)
        time.sleep(1.2)
        page.screenshot(path=str(OUT_DIR / "vue_train_light.png"), full_page=False)
        print("Captured vue_train_light.png")
        page.get_by_role("button", name="停止训练").click()
        time.sleep(0.6)

        # 6) 多架构评测与流形看板
        page.get_by_role("tab", name="多架构评测与流形").click()
        time.sleep(1.0)
        page.screenshot(path=str(OUT_DIR / "vue_benchmark_light.png"), full_page=False)
        print("Captured vue_benchmark_light.png")

        browser.close()

    tmp_ckpt = ROOT / "outputs" / "checkpoints" / "UI_Live_Verify"
    if tmp_ckpt.exists():
        shutil.rmtree(tmp_ckpt, ignore_errors=True)
    slide_imgs = ROOT / "slidev-deck" / "public" / "images"
    slide_imgs.mkdir(parents=True, exist_ok=True)
    for fn in [
        "vue_inspect_light.png",
        "vue_inspect_dark.png",
        "vue_inspect_ood_dark.png",
        "vue_cytometer_light.png",
        "vue_train_light.png",
        "vue_benchmark_light.png",
    ]:
        src = OUT_DIR / fn
        if src.exists():
            shutil.copy2(src, slide_imgs / fn)
    print("All 6 Vue + @antfu/design screenshots captured & synced cleanly.")


if __name__ == "__main__":
    main()
