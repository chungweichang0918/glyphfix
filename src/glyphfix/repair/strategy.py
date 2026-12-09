"""依錯誤類型產生修正計畫（遮罩範圍、字形引導強度、denoise、重試升級）。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from glyphfix.classification.classify import Analysis
from glyphfix.types import Box, CharError, ErrorType, RepairPlan


@dataclass
class Strategy:
    mask_scope: str
    dilation: float
    guidance: float
    denoise: float
    max_retries: int
    escalate: dict[str, float]

    def at_attempt(self, attempt: int) -> "Strategy":
        """第 attempt 次嘗試（從 0 起算）的參數：每失敗一次依 escalate 增加，上限 1.0。"""
        e = self.escalate
        return Strategy(
            self.mask_scope,
            min(1.0, self.dilation + e.get("dilation", 0.0) * attempt),
            min(1.0, self.guidance + e.get("guidance", 0.0) * attempt),
            min(1.0, self.denoise + e.get("denoise", 0.0) * attempt),
            self.max_retries,
            e,
        )


def load_strategies(cfg: dict[str, Any]) -> dict[ErrorType, Strategy]:
    out = {}
    for et in ErrorType:
        s = cfg["strategies"][et.value]
        out[et] = Strategy(s["mask_scope"], float(s["dilation"]), float(s["guidance"]),
                           float(s["denoise"]), int(s["max_retries"]), dict(s.get("escalate", {})))
    return out


def build_plans(analysis: Analysis, strategies: dict[ErrorType, Strategy],
                attempts: dict[str, int], image_size: tuple[int, int]) -> list[RepairPlan]:
    """把一輪偵測到的錯誤轉成修正計畫。

    - 若有任何「整行」層級的錯誤（假字、漏字），合併成一個整行計畫，避免重疊遮罩互相覆蓋。
    - 否則每個錯誤一個單字計畫。
    - attempts 記錄每個錯誤鍵已嘗試次數；超過 max_retries 的錯誤不再產生計畫。
    """
    w, h = image_size
    line_box = analysis.line_box
    layout = analysis.line.layout if analysis.line is not None else "h"
    plans: list[RepairPlan] = []
    word_errors = [e for e in analysis.errors if strategies[e.type].mask_scope == "word"]

    # 整行計畫：把目標字串依書寫方向重新排進整行（橫書一列、直書一欄）。
    # 多行版面無法決定每行放幾個字，改為逐字處理（漏字的位置由 classify._estimate_missing_boxes 估計）。
    # 2026-12-05 Colab 實測發現舊版不分方向，一律排成橫書。
    if word_errors and line_box is not None and layout in ("h", "v"):
        # 取整行錯誤中最嚴格（denoise 最高）的策略
        lead = max(word_errors, key=lambda e: strategies[e.type].denoise)
        key = error_key(lead)
        n = attempts.get(key, 0)
        st = strategies[lead.type]
        if n < st.max_retries:
            s = st.at_attempt(n)
            # 整行重排只用 OCR 實際讀到的範圍：漏字的估計字框會沿書寫方向往外推，可能超出招牌甚至畫面
            # （Colab 實測：直書「讀書倉」補成 5 字時，估計框超出畫面底部，「名」被畫到招牌外）。
            # 橫書的左右範圍取「OCR 讀到的範圍」與「逐字框（含漏字估計框）」的聯集，上下仍用逐字框：
            # - 只用逐字框：2026-12-07 Colab「歡迎蒞臨指導」逐字框被擠在左側，重排後原本的「导」留在右邊，OCR 卻判定成功；
            # - 只用 OCR 範圍：「犇羴鱻火鍋」OCR 只讀到「火鍋」，5 個字擠不進 2 個字的範圍；
            # - 上下也取聯集：OCR 偵測框上下有留白，字被放大、遮罩變大，背景 SSIM 掉到 0.93。
            if analysis.line is None:
                wb = line_box
            elif layout == "v":
                wb = analysis.line.box
            else:
                ob = analysis.line.box
                wb = Box(min(ob.x0, line_box.x0), line_box.y0, max(ob.x1, line_box.x1), line_box.y1)
            plans.append(RepairPlan(lead, wb.expand(s.dilation, w, h), analysis.target,
                                    wb, s.guidance, s.denoise, n, wb, layout))
            # 整行範圍之外的多字（未讀區塊、殘留的舊字）另外擦除，否則整行重排後它們還留在畫面上
            # （v4，2026-12-09；擦除計畫排在後面，不會蓋掉剛重排的整行）
            for e in analysis.errors:
                if e.type != ErrorType.EXTRA_CHAR or e.box is None or _inside(e.box, wb):
                    continue
                eb = e.box.expand(0.0, w, h)
                se = strategies[e.type]
                ne = attempts.get(error_key(e), 0)
                if eb.w >= 4 and eb.h >= 4 and ne < se.max_retries:
                    sa = se.at_attempt(ne)
                    plans.append(RepairPlan(e, eb.expand(sa.dilation, w, h), "", eb, sa.guidance, sa.denoise,
                                            ne, line_box, layout))
        return plans

    for e in analysis.errors:
        if e.box is None:
            continue
        # 漏字的估計字框可能落在畫面外（2026-12-06 Colab C 組：直書「讀書會報名」逐字補字時，
        # 估計框在畫面底部之外，裁切後是空的而當掉）。裁到畫面內，太小就放棄這個錯誤。
        eb = e.box.expand(0.0, w, h)
        if eb.w < 4 or eb.h < 4:
            continue
        st = strategies[e.type]
        n = attempts.get(error_key(e), 0)
        if n >= st.max_retries:
            continue
        s = st.at_attempt(n)
        glyph = "" if e.type == ErrorType.EXTRA_CHAR else (e.target_char or "")
        plans.append(RepairPlan(e, eb.expand(s.dilation, w, h), glyph, eb,
                                s.guidance, s.denoise, n, line_box, layout))
    return plans


def _inside(a: Box, b: Box) -> bool:
    """a 的中心是否落在 b 內。"""
    cx, cy = (a.x0 + a.x1) / 2, (a.y0 + a.y1) / 2
    return b.x0 <= cx <= b.x1 and b.y0 <= cy <= b.y1


def error_key(e: CharError) -> str:
    """跨輪次辨識同一個錯誤：用目標位置（多字則用 OCR 字）當鍵。"""
    if e.target_index is not None:
        return f"t{e.target_index}"
    return f"x{e.observed}@{e.box.to_list() if e.box else None}"


def union_box(plans: list[RepairPlan]) -> Box | None:
    return Box.union([p.mask_box for p in plans]) if plans else None
