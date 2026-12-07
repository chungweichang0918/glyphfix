"""設定檔載入與字型解析。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else DEFAULT_CONFIG
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_font(cfg: dict[str, Any], kind: str = "traditional") -> str:
    """回傳第一個存在的字型路徑；找不到時丟出清楚的錯誤訊息。"""
    from glyphfix.repair.glyph import set_font_weight

    fonts = cfg.get("fonts", {})
    set_font_weight(fonts.get("weight"))
    candidates = [fonts.get(kind)] + list(fonts.get(f"fallback_{kind}", [])) + list(fonts.get("fallback", []))
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if p.exists():
            return str(p)
    raise FileNotFoundError(
        f"找不到 {kind} 字型。請下載 Noto Sans TC（SIL OFL 1.1）並在 configs/default.yaml 的 fonts 設定路徑。"
        f" 已嘗試：{candidates}"
    )
