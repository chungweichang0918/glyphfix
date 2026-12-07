"""把 docs/figures/*.svg 以無頭瀏覽器（Edge／Chrome）輸出成 2 倍解析度 PNG。

用法：python scripts/render_figures.py [--browser 路徑]
瀏覽器使用系統已安裝的中文字型渲染 SVG，因此需要系統有 Noto Sans TC 或微軟正黑體。
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome", "chromium", "msedge",
]


def find_browser(explicit: str | None) -> str:
    for c in ([explicit] if explicit else []) + CANDIDATES:
        if c and (Path(c).exists() or shutil.which(c)):
            return c
    raise SystemExit("找不到 Edge／Chrome，請用 --browser 指定路徑")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--browser")
    ap.add_argument("--scale", type=float, default=2.0)
    args = ap.parse_args()
    browser = find_browser(args.browser)
    for svg in sorted(FIG.glob("*.svg")):
        head = svg.read_text(encoding="utf-8")[:400]
        w = int(re.search(r'width="(\d+)"', head).group(1))
        h = int(re.search(r'height="(\d+)"', head).group(1))
        out = svg.with_suffix(".png")
        # Edge 結束後可能仍短暫佔用設定檔目錄，清理失敗不影響輸出
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as prof:
            subprocess.run([
                browser, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                f"--user-data-dir={prof}", f"--force-device-scale-factor={args.scale}",
                f"--window-size={w},{h}", f"--screenshot={out}", svg.as_uri(),
            ], check=True, capture_output=True, timeout=120)
        print(f"{svg.name} → {out.name}")


if __name__ == "__main__":
    main()
