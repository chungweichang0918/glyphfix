# 繁中 GlyphFix：繁體中文文字生成的閉環修正系統（最小可行性原型）

TAICA「生成式 AI：文字與圖像生成的原理與實務」期末專案。

圖像生成模型常把繁體中文寫錯，例如錯字、缺筆畫、簡繁混用與假字。GlyphFix 的流程是：先用 OCR 找出錯字，依錯誤類型選擇遮罩與字形引導強度，只局部重繪寫錯的字；接著重新評分，**只有文字變準、且背景沒有明顯受損時才接受**修正結果。

- 規劃書：[docs/proposal.md](docs/proposal.md)
- 線上繳交版：[docs/submission.md](docs/submission.md)
- 文獻與選型查證：[docs/research-notes.md](docs/research-notes.md)
- 可行性報告（只記錄實際執行結果）：[results/feasibility-report.md](results/feasibility-report.md)
- 概念圖：[docs/figures/](docs/figures/)

GitHub 上只放程式、設定、提示詞與 Colab 筆記本；上面的規劃書與報告不在公開 repo 中。
Colab 實驗結果放在 [Release `results`](https://github.com/chungweichang0918/glyphfix/releases/tag/results)，筆記本預設會自動下載。

> **目前狀態（2026-12-09）**：本機（CPU）已跑通閉環、實驗腳本與 Web App（「合成後端」：程式合成的圖 + 字形貼入）。
> Z-Image 的生成與局部重繪已在 Colab T4 上執行第 3 版正式實驗，做法見 [docs/run-on-gpu.md](docs/run-on-gpu.md)。
> 第 4 版（看過第 3 版結果與人工評分後的改進：未讀假字與殘留舊字的偵測、筆畫粗細比對、逐張選 denoise、
> 第二個 OCR 交叉驗證、種子 1、以最難的圖做消融）已在 Colab 跑完（2026-12-11），結果在 Release；
> 60 張中 OCR 判定修好：P 52、D 47、C 45、A 18。種子 0 有錯的 21 張經作者盲測目視評分（第 2 輪），
> 人工判定正確：P 21、D 14、C 10；D 組有 6 張是 OCR 高估（擴散重繪把字改得變形，OCR 仍讀得出來）。
> Colab 固定連結：<https://colab.research.google.com/github/chungweichang0918/glyphfix/blob/main/notebooks/glyphfix_colab.ipynb>

## 1. 從零重現

需求：Windows／macOS／Linux、Python 3.11–3.13、[uv](https://docs.astral.sh/uv/)。不需要 GPU。

```bash
git clone <待補：GitHub 連結> glyphfix
cd glyphfix
uv sync --extra dev
```

### 字型

字形模板預設使用 Noto Sans TC／SC（SIL OFL 1.1）。路徑設定在 `configs/default.yaml` 的 `fonts`：
- Windows 11 通常已內建 `C:/Windows/Fonts/NotoSansTC-VF.ttf` 與 `NotoSansSC-VF.ttf`。
- 其他系統請從 <https://github.com/notofonts/noto-cjk> 下載 Noto Sans CJK TC／SC，放到 `fonts/` 後修改設定路徑。找不到字型時，程式會顯示錯誤訊息並列出已嘗試的路徑。

### 執行測試與示範

```bash
uv run pytest                                   # 單元測試（含實際載入 RapidOCR 的整合測試）
uv run glyphfix build-prompts                   # 由 data/prompts/demo20_source.yaml 產生 demo20.jsonl
uv run glyphfix validate-data                   # 驗證資料格式
uv run glyphfix template "鬱金香花展" --out template.png   # 從目標文字產生字形模板
uv run glyphfix make-samples --seed 0           # 產生 20 張合成樣本（16 張注入錯誤 + 4 張乾淨對照）
uv run glyphfix demo --seed 0 --out results/runs/demo_typed_s0             # 依錯誤類型修正（D 組流程）
uv run glyphfix demo --seed 0 --untyped --out results/runs/demo_untyped_s0 # 不分類型（C 組流程）
uv run python scripts/summarize_demo.py results/runs/demo_typed_s0          # 彙總
```

對單張圖片執行（例如手動用網頁介面生成的圖）：

```bash
uv run glyphfix run path/to/image.png --target "體育館"
```

輸出：`results/runs/<圖檔名>_0_initial.png`、`_1_final.png`，以及 `_log.json`。修正紀錄包含每輪的錯誤清單、判定規則、遮罩、參數、候選 OCR 結果、CER、文字區外 SSIM，以及接受或拒絕的原因。

`RapidOCR` 的 wheel 內建 PP-OCR 系列模型，第一次執行不需要另外下載。

## 2. 專案結構

```text
glyphfix/
├─ app.py                        Gradio Web App（生成、檢查、修正、參數比較）
├─ configs/default.yaml          門檻、修正策略、異體字白名單、字型路徑與字重
├─ data/prompts/
│  ├─ core60_source.yaml         核心測試集 60 筆的作者原始表
│  ├─ core60.jsonl               60 筆提示（自動欄位由程式計算）
│  ├─ demo20*.yaml|jsonl         最初的 20 筆示範
│  └─ schema.json                資料格式（含人工標註欄位）
├─ notebooks/glyphfix_colab.ipynb  在 Colab T4 上執行 Z-Image 實驗
├─ src/glyphfix/
│  ├─ generation/                base.py（合成樣本）、zimage.py（Z-Image 後端）、fake.py（無 GPU 的合成後端）
│  ├─ detection/ocr.py           RapidOCR、兩階段裁切重讀
│  ├─ classification/            簡繁對照（OpenCC t2s）＋ 錯誤分類規則 R1–R8
│  ├─ repair/                    字形模板、骨架比對、遮罩、依類型策略、GlyphPaste／Diffusion 重繪器
│  ├─ evaluation/                對齊、CER、簡繁混淆率、文字區外 SSIM／LPIPS
│  ├─ data/dataset.py            載入、驗證、難度規則
│  ├─ pipeline.py                閉環主流程
│  ├─ experiments.py             GPU 實驗腳本（A／B／C／D／P、參數比較、消融、彙總）
│  ├─ webapp.py                  Web App 核心邏輯
│  └─ cli.py                     命令列
├─ tests/                        單元測試（53 個）
├─ scripts/                      示範彙總、概念圖輸出、Markdown 轉 Word
├─ results/                      可行性報告、示範圖
└─ docs/                         規劃書、繳交版、研究筆記、GPU 執行說明、概念圖
```

## 3. Web App

```bash
uv sync --extra dev --extra app
```

```bash
uv run python app.py
```

開啟 <http://127.0.0.1:7860>。四個分頁：生成、檢查、修正、參數比較。
沒有 GPU 時會自動進入示範模式（合成圖 + 字形貼入），介面上會標示。

## 4. 在 GPU 上執行實驗

見 [docs/run-on-gpu.md](docs/run-on-gpu.md)。Colab 用 `notebooks/glyphfix_colab.ipynb`，Mac 用同一套指令：

```bash
python -m glyphfix.experiments selfcheck --out <結果資料夾>
```

實驗指令：`selfcheck`、`three-tests`、`gen`、`groups`、`sweep`、`denoise`、`ablations`、`summarize`，都可以中斷後續跑。

## 5. 授權

- 程式碼：MIT（預定）
- 示範提示資料：CC BY 4.0（預定）
- 字型：Noto Sans CJK，SIL OFL 1.1（不隨專案散布）
- 套件：RapidOCR（Apache-2.0）、OpenCC（Apache-2.0）等，見 `requirements.lock.txt`
