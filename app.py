"""繁中 GlyphFix 的 Gradio Web App。

  python app.py                 # 本機：http://127.0.0.1:7860
  python app.py --share         # Colab：產生可分享的暫時網址
有 GPU（CUDA／MPS）時使用 Z-Image；沒有時自動切到示範模式（合成圖 + 字形貼入），介面會標示。
"""
from __future__ import annotations

import argparse

import gradio as gr

from glyphfix.webapp import CHECK_COLUMNS, COMPARE_COLUMNS, ROUND_COLUMNS, AppCore

EXAMPLES = [
    ["體育館", "學校體育館外牆的金屬立體字招牌，晴天"],
    ["鬱金香花展", "植物園入口的活動海報，斜角透視拍攝"],
    ["颱風警報", "電視新聞畫面下方的標題字幕條"],
    ["春風化雨", "傳統書院大門上方的直書書法匾額，文字由上到下排列"],
]
PARAM_LABELS = {"推論步數（steps）": "steps", "CFG 強度（guidance）": "guidance", "排程器 shift": "shift",
                "提示寫法（prompt）": "prompt", "重繪強度（denoise）": "denoise"}


def build(core: AppCore | None = None) -> gr.Blocks:
    core = core or AppCore()

    def wrap(fn):
        def inner(*a):
            try:
                return fn(*a)
            except ValueError as e:
                raise gr.Error(str(e))
        return inner

    with gr.Blocks(title="繁中 GlyphFix") as demo:
        gr.Markdown("# 繁中 GlyphFix：繁體中文文字生成的閉環修正系統\n"
                    "輸入要出現在圖中的繁體字 → 生成圖片 → 用 OCR 找出寫錯的字 → 只重畫錯的字；"
                    "只有文字變準、而且背景沒壞時才接受修正。")
        gr.Markdown(core.mode_text())
        with gr.Row():
            target = gr.Textbox(label="目標文字（橫書、最多 16 字）", value="體育館", scale=1)
            scene = gr.Textbox(label="場景描述", value="學校體育館外牆的金屬立體字招牌，晴天", scale=2)
            seed = gr.Number(label="種子", value=0, precision=0, scale=0, minimum=0)
        gr.Examples(EXAMPLES, [target, scene], label="範例（第四個是系統不支援的直書）")

        with gr.Tab("① 生成"):
            with gr.Row():
                with gr.Column(scale=1):
                    if core.real:
                        steps = gr.Slider(2, 20, value=9, step=1, label="推論步數（官方範例 9）")
                        guidance = gr.Slider(0, 6, value=0, step=0.5, label="guidance（官方範例 0，不使用 CFG）")
                        shift = gr.Slider(1, 8, value=3, step=0.5, label="排程器 shift（模型預設 3）")
                        inject = gr.State("auto")
                    else:
                        steps, guidance, shift = gr.State(None), gr.State(None), gr.State(None)
                        inject = gr.Dropdown(["自動輪流", "簡繁混用", "缺筆畫", "錯字", "假字", "不注入錯誤"], value="簡繁混用",
                                             label="示範模式：要注入的錯誤類型")
                    btn_gen = gr.Button("生成圖片", variant="primary")
                    gen_info = gr.Markdown()
                img_gen = gr.Image(label="生成結果", type="numpy", interactive=False, scale=2)

        with gr.Tab("② 檢查"):
            gr.Markdown("可以直接檢查剛生成的圖，也可以上傳自己的圖片（例如其他模型生成的圖）。")
            with gr.Row():
                img_in = gr.Image(label="要檢查的圖片（可上傳）", type="numpy", sources=["upload", "clipboard"])
                img_boxes = gr.Image(label="OCR 文字框：綠色正確、紅色有錯", type="numpy", interactive=False)
            btn_check = gr.Button("檢查文字", variant="primary")
            check_summary = gr.Markdown()
            check_table = gr.Dataframe(headers=CHECK_COLUMNS, label="逐字判定與證據", interactive=False, wrap=True)

        with gr.Tab("③ 修正"):
            gr.Markdown("對「② 檢查」分頁中的圖片執行閉環修正，最多 3 輪。")
            with gr.Row():
                group = gr.Radio([("完整系統（依錯誤類型）", "D"), ("不分錯誤類型", "C"), ("只貼字形（不用擴散模型）", "P")],
                                 value="D", label="修正方式")
                btn_fix = gr.Button("執行修正", variant="primary")
            fix_status = gr.Markdown()
            with gr.Row():
                img_final = gr.Image(label="最終圖", type="numpy", interactive=False)
                fix_gallery = gr.Gallery(label="過程：初始圖 → 每輪遮罩與候選圖 → 最終圖", columns=3, height=420)
            fix_table = gr.Dataframe(headers=ROUND_COLUMNS, label="每輪的驗收紀錄", interactive=False, wrap=True)
            fix_log = gr.File(label="下載修正紀錄（JSON）")

        with gr.Tab("④ 參數比較"):
            gr.Markdown("同一個目標文字與種子，每次只改一個條件，並排比較結果。"
                        "「重繪強度」比較的是「② 檢查」分頁中那張圖的單輪修正。")
            with gr.Row():
                param = gr.Dropdown(list(PARAM_LABELS), value="推論步數（steps）", label="要比較的條件")
                btn_cmp = gr.Button("開始比較", variant="primary")
            cmp_note = gr.Markdown()
            cmp_gallery = gr.Gallery(label="並排結果", columns=4, height=380)
            cmp_table = gr.Dataframe(headers=COMPARE_COLUMNS, interactive=False, wrap=True)

        def do_gen(t, s, sd, st, g, sh, inj):
            img, info = core.generate(t, s, sd, st, g, sh, inj)
            return img, info, img

        btn_gen.click(wrap(do_gen), [target, scene, seed, steps, guidance, shift, inject], [img_gen, gen_info, img_in])
        btn_check.click(wrap(core.inspect), [target, img_in], [img_boxes, check_table, check_summary])
        btn_fix.click(wrap(lambda t, s, im, sd, g: core.repair(t, s, im, sd, g)), [target, scene, img_in, seed, group],
                      [img_final, fix_gallery, fix_table, fix_status, fix_log])
        btn_cmp.click(wrap(lambda t, s, sd, p, im: core.compare(t, s, sd, PARAM_LABELS[p], im)),
                      [target, scene, seed, param, img_in], [cmp_gallery, cmp_table, cmp_note])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="產生可分享的暫時網址（Colab 使用）")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    build().launch(share=args.share, server_port=args.port)
