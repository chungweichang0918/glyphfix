"""產生人工目視評分網頁（盲測）。

對 A 組中 OCR 判定有錯的圖，把 P、D、C 三組的修正結果以隨機順序標成「甲、乙、丙」並排，
評分者不知道哪張是哪一組，逐張判斷：
  1. 文字是否正確（與目標字串完全相同：不多字、不漏字、沒有殘留舊字、沒有簡體）
  2. 自然程度 1–5（是否看得出修改過）
評分存在瀏覽器（localStorage），完成後按「下載結果」得到 CSV，再用 analyze_human_eval.py 分析。

用法：
  python scripts/make_human_eval.py --results results/gpu --out results/human_eval
  # 第 2 輪（v4）：只放修正結果和上一版不同的題目（--previous 指向上一版的結果資料夾）
  python scripts/make_human_eval.py --results results/gpu --previous results/gpu_v3 --round 2 --out results/human_eval_r2
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

GROUPS = ["P", "D", "C"]
SLOTS = ["甲", "乙", "丙"]
SEED = 20261209


def _same_image(a: Path, b: Path) -> bool:
    import numpy as np
    from PIL import Image

    if not b.exists():
        return False
    x, y = np.asarray(Image.open(a).convert("RGB")), np.asarray(Image.open(b).convert("RGB"))
    return x.shape == y.shape and bool((x == y).all())


def build_items(results: Path, previous: Path | None = None, seeds: set[int] | None = None,
                seed: int = SEED) -> list[dict]:
    """previous 有值時（第 2 輪）：只放 P／D／C 至少一組的最終圖和上一版不同的題目（新種子的圖一律算不同）。
    A 組初始正確的圖會略過；但上一版沒有、這一版新加的題目仍會放入。"""
    items = []
    for p in sorted((results / "A").glob("*_rec.json")):
        a = json.loads(p.read_text(encoding="utf-8"))
        if seeds is not None and a["seed"] not in seeds:
            continue
        key = f"{a['id']}_s{a['seed']}"
        if not all((results / g / f"{key}.png").exists() for g in GROUPS):
            continue
        if a.get("success") and (previous is None or all(_same_image(results / g / f"{key}.png", results / "A" / f"{key}.png") for g in GROUPS)):
            continue   # 原圖已正確（第 2 輪起：且各組都沒有修改），不需評分
        if previous is not None and all(_same_image(results / g / f"{key}.png", previous / g / f"{key}.png")
                                        for g in GROUPS):
            continue   # 和上一輪評過的圖完全相同
        items.append({"key": key, "target": a["target"]})
    rng = random.Random(seed)
    rng.shuffle(items)
    for it in items:
        order = GROUPS[:]
        rng.shuffle(order)
        it["slots"] = [{"slot": s, "group": g} for s, g in zip(SLOTS, order)]
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/gpu")
    ap.add_argument("--out", default="results/human_eval")
    ap.add_argument("--previous", default=None, help="上一輪評分用的結果資料夾（第 2 輪只放有改變的題目）")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--seeds", default=None, help="只放這些種子，例如 0 或 0,1")
    args = ap.parse_args()
    results, out = Path(args.results).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    seeds = {int(s) for s in args.seeds.split(",")} if args.seeds else None
    items = build_items(results, Path(args.previous).resolve() if args.previous else None, seeds,
                        SEED + (args.round - 1))
    rel = Path(os.path.relpath(results, out)).as_posix()
    csv_name = "human_eval.csv" if args.round == 1 else f"human_eval_r{args.round}.csv"
    html = (TEMPLATE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)).replace("__REL__", rel)
            .replace("__STORE__", f"glyphfix_human_eval_v{args.round}").replace("__CSV__", csv_name)
            .replace("__ROUND__", "" if args.round == 1 else f"（第 {args.round} 輪）"))
    (out / "index.html").write_text(html, encoding="utf-8")
    print(f"{len(items)} 題 × {len(GROUPS)} 張 → {out / 'index.html'}")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<title>GlyphFix 人工目視評分__ROUND__</title>
<style>
  body { font-family: "Microsoft JhengHei", "Noto Sans TC", sans-serif; margin: 0; background: #f4f4f2; color: #222; }
  header { background: #fff; padding: 12px 20px; border-bottom: 1px solid #ddd; display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }
  header h1 { font-size: 18px; margin: 0; }
  #progress { font-size: 15px; color: #555; }
  main { max-width: 1400px; margin: 0 auto; padding: 16px 20px 40px; }
  details { background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 10px 14px; margin-bottom: 14px; }
  .target { font-size: 30px; font-weight: bold; letter-spacing: 4px; margin: 6px 0 12px; }
  .row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
  .card { background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 8px; }
  .card.ref { background: #eceae4; }
  .card h3 { margin: 0 0 6px; font-size: 16px; }
  .card img { width: 100%; cursor: zoom-in; border-radius: 4px; display: block; }
  .q { margin-top: 8px; font-size: 14px; }
  .opts { display: flex; gap: 4px; flex-wrap: wrap; margin-top: 4px; }
  .opts button { border: 1px solid #bbb; background: #fff; border-radius: 6px; padding: 5px 9px; cursor: pointer; font-size: 14px; }
  .opts button.on { background: #1f5fbf; color: #fff; border-color: #1f5fbf; }
  nav { display: flex; gap: 10px; margin-top: 16px; align-items: center; }
  nav button, header button { font-size: 15px; padding: 7px 16px; border-radius: 6px; border: 1px solid #888; background: #fff; cursor: pointer; }
  nav button.primary { background: #1f5fbf; color: #fff; border-color: #1f5fbf; }
  nav button:disabled { opacity: .4; cursor: default; }
  #msg { color: #b00; font-size: 14px; }
  #zoom { position: fixed; inset: 0; background: rgba(0,0,0,.85); display: none; align-items: center; justify-content: center; cursor: zoom-out; }
  #zoom img { max-width: 96vw; max-height: 96vh; }
  textarea { width: 100%; box-sizing: border-box; margin-top: 10px; font-size: 14px; }
  table.scale td { padding: 1px 8px; }
</style>
</head>
<body>
<header>
  <h1>GlyphFix 人工目視評分（盲測）__ROUND__</h1>
  <span id="progress"></span>
  <button id="download">下載結果 CSV</button>
</header>
<main>
  <details open>
    <summary><b>評分說明</b>（看完可收起）</summary>
    <p>每題上方是<b>目標文字</b>，左邊灰底是<b>修正前的原圖</b>，右邊「甲、乙、丙」是三種方法的修正結果，順序每題隨機，不會告訴你是哪一種方法。
       三張可能有一模一樣的（代表該方法沒有修改），照實評分即可。點圖片可放大。</p>
    <p><b>1. 文字是否正確</b>：畫面上的文字與目標<b>完全相同</b>才選「正確」。多字、漏字、殘留舊字、出現簡體字或看不懂的假字，都選「有錯」。</p>
    <p><b>2. 自然程度</b>（只看修改的地方，和原圖比）：</p>
    <table class="scale">
      <tr><td>5</td><td>完全自然，看不出修改過（沒有修改也選 5）</td></tr>
      <tr><td>4</td><td>大致自然，仔細看才發現</td></tr>
      <tr><td>3</td><td>看得出修改，但不突兀</td></tr>
      <tr><td>2</td><td>明顯不協調（顏色、字體、材質或邊緣）</td></tr>
      <tr><td>1</td><td>很突兀，或畫面被破壞</td></tr>
    </table>
    <p>進度會自動存在這個瀏覽器，可以關掉之後再回來繼續。全部做完後按右上角「下載結果 CSV」。</p>
  </details>
  <div id="item"></div>
  <nav>
    <button id="prev">← 上一題</button>
    <button id="next" class="primary">下一題 →</button>
    <span id="msg"></span>
  </nav>
</main>
<div id="zoom"><img alt=""></div>
<script>
const ITEMS = __ITEMS__;
const REL = "__REL__";
const STORE = "__STORE__";
let state = JSON.parse(localStorage.getItem(STORE) || '{"idx":0,"ans":{}}');
const save = () => localStorage.setItem(STORE, JSON.stringify(state));
const img = (g, key) => `${REL}/${g}/${key}.png`;

function answered(it) {
  return it.slots.every(s => { const a = state.ans[`${it.key}|${s.slot}`] || {}; return a.correct && a.natural; });
}
function done() { return ITEMS.filter(answered).length; }

function render() {
  const it = ITEMS[state.idx];
  document.getElementById("progress").textContent = `第 ${state.idx + 1} / ${ITEMS.length} 題  已完成 ${done()} 題`;
  let h = `<div class="target">目標：${it.target}</div><div class="row">`;
  h += `<div class="card ref"><h3>原圖（修正前）</h3><img src="${img("A", it.key)}"></div>`;
  for (const s of it.slots) {
    const k = `${it.key}|${s.slot}`, a = state.ans[k] || {};
    const b = (field, v, label) => `<button class="${a[field] === v ? "on" : ""}" data-k="${k}" data-f="${field}" data-v="${v}">${label}</button>`;
    h += `<div class="card"><h3>${s.slot}</h3><img src="${img(s.group, it.key)}">
      <div class="q">文字<div class="opts">${b("correct", "yes", "正確")}${b("correct", "no", "有錯")}</div></div>
      <div class="q">自然程度<div class="opts">${[1, 2, 3, 4, 5].map(v => b("natural", String(v), v)).join("")}</div></div></div>`;
  }
  h += `</div><textarea id="note" rows="2" placeholder="（選填）這題的備註">${state.ans[it.key + "|note"] || ""}</textarea>`;
  document.getElementById("item").innerHTML = h;
  document.getElementById("prev").disabled = state.idx === 0;
  document.getElementById("next").textContent = state.idx === ITEMS.length - 1 ? "完成" : "下一題 →";
  document.getElementById("msg").textContent = "";
  document.getElementById("note").oninput = e => { state.ans[it.key + "|note"] = e.target.value; save(); };
}

document.addEventListener("click", e => {
  const t = e.target;
  if (t.dataset && t.dataset.k) {
    const a = state.ans[t.dataset.k] || (state.ans[t.dataset.k] = {});
    a[t.dataset.f] = t.dataset.v; save(); render();
  } else if (t.tagName === "IMG" && t.closest(".card")) {
    const z = document.getElementById("zoom"); z.querySelector("img").src = t.src; z.style.display = "flex";
  } else if (t.closest("#zoom")) {
    document.getElementById("zoom").style.display = "none";
  }
});
document.getElementById("prev").onclick = () => { state.idx--; save(); render(); window.scrollTo(0, 0); };
document.getElementById("next").onclick = () => {
  if (!answered(ITEMS[state.idx])) { document.getElementById("msg").textContent = "這題還有沒評的項目"; return; }
  if (state.idx < ITEMS.length - 1) { state.idx++; save(); render(); window.scrollTo(0, 0); return; }
  const left = ITEMS.length - done();
  document.getElementById("msg").textContent = left ? `還有 ${left} 題沒做完` : "全部完成！請按右上角「下載結果 CSV」。";
};
document.getElementById("download").onclick = () => {
  const rows = [["id", "target", "slot", "group", "correct", "natural", "note"]];
  for (const it of ITEMS) for (const s of it.slots) {
    const a = state.ans[`${it.key}|${s.slot}`] || {};
    rows.push([it.key, it.target, s.slot, s.group, a.correct || "", a.natural || "", state.ans[it.key + "|note"] || ""]);
  }
  const csv = String.fromCharCode(0xFEFF) + rows.map(r => r.map(v => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  const link = document.createElement("a"); link.href = url; link.download = "__CSV__"; link.click();
};
if (state.idx >= ITEMS.length) state.idx = 0;
render();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
