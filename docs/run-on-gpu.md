# 在 GPU 上執行：Colab（主要）與 Mac mini（備案）

本機（RTX 4050 Laptop，6 GB VRAM）跑不動 Z-Image，所以擴散模型的生成與局部重繪在 Colab 執行。
兩條路線用的是同一套腳本（`python -m glyphfix.experiments …`），結果檔格式相同，可以互相接續。

> 狀態（2026-12-05）：真實的 Z-Image 在 Colab T4 上**生成與局部重繪都已驗證成功**（768×768：生成約 135 秒、
> 重繪約 72 秒、VRAM 峰值 9.63 GB），詳見 `results/feasibility-report.md` 5.8、5.9 節。正式實驗尚未執行。

## A. Colab（免費版 T4）

| 項目 | 內容 |
|---|---|
| GPU | T4，約 15 GB VRAM、約 12 GB 記憶體（Google 不公布確切上限，以實際分配為準） |
| 模型 | `unsloth/Z-Image-Turbo-unsloth-bnb-4bit`：Z-Image-Turbo 的 4-bit 量化版，6.82 GB，Apache-2.0 |
| 為什麼不用原版 | `Tongyi-MAI/Z-Image-Turbo` 共 32.9 GB，超過免費 Colab 的記憶體 |
| 量化的影響 | 量化可能讓文字品質比原版差（**待驗證**）；報告中需註明使用的是量化版 |

步驟：
1. 開啟固定連結 <https://colab.research.google.com/github/chungweichang0918/glyphfix/blob/main/notebooks/glyphfix_colab.ipynb>，
   執行階段類型選 **T4 GPU**。筆記本 1-3 會從 GitHub 下載最新版程式並印出版本（commit），不用上傳檔案。
   1-2 的 `SAVE_TO` 預設為 `'github'`：從 [Release `results`](https://github.com/chungweichang0918/glyphfix/releases/tag/results)
   下載已完成的實驗結果，不需雲端硬碟授權（給老師或他人試用）；要跑新實驗並保留結果時改成 `'drive'`。
2. 由上到下執行：1 環境準備 → 2 自我檢查 → 3 實驗（3-1 A 組 → 3-2、3-3 固定 denoise 比較 → 3-4～3-7 P、D、C、B
   → 3-8 三次實際操作測試 → 3-9、3-10 生成參數比較 → 3-11 消融 → 3-12 種子 1 → 3-13 第二個 OCR 交叉驗證）→ 4 彙總。
   **第 4 版（2026-12-09）重跑**：用 `SAVE_TO = 'drive'`（要保留新結果），第 2 節可略過（模型會在 3-5 第一次用到時下載）。
   已完成的 sweep、denoise 會自動跳過；P／D／C、消融與三次測試會用第 4 版重做；A、B 只重新評分。
   估計 T4 約 7–8 小時（D、C 各約 1 小時、消融約 2–3 小時、種子 1 約 3 小時），可分幾次執行。
3. 結果存在雲端硬碟的 `glyphfix_results/`：
   - `selfcheck/`、`three_tests/`（含 `three_tests.md`）
   - `A/`、`P/`、`D/`、`C/`、`B/`：每張圖的 PNG、評分 `_rec.json`、修正紀錄 `_log.json`
   - `sweep/`、`denoise/`：參數比較
   - `summary.md`、`summary.json`、`records.csv`：彙總表

精度固定 bf16（fp16 會讓 Z-Image 溢位成 NaN）。筆記本預設解析度 768（1024 實測每張 196 秒，768 為 135 秒）。
各格的預估時間寫在該格第一行的註解。
第 3 版的 D 組 denoise 由 3-2（`denoise`）、3-3（`calibrate`）決定：接受數最多者，同分取較低值，寫入 `OUT/calibration.json`。
第 4 版起 D、C 與消融組改為每輪由高到低試 0.7／0.5／0.3、取最高且通過檢查的值（設定檔 `repair.denoise_candidates`，
看過第 3 版結果後才加入）；`calibration.json` 只給消融組 D-fixdn（維持第 3 版做法）使用。
分析或修正程式改版時，舊版的評分與 P／D／C 結果會自動重做（B 組只重新評分）。
第二個 OCR（`crosscheck`，設定檔 `ocr2`：PP-OCRv5 server 辨識模型，第一次使用時下載約 81 MB）只替最終圖打第二份分數，不參與修正。
Colab 可能中途斷線：重新連線後先跑第 1 節，再回到中斷的那格，已完成的圖會跳過。

## B. Mac mini（Apple Silicon）：跑原版模型（2026-12-05 實測失敗，暫停）

> **狀態**：在本專案的 Mac mini（M6、24 GB）上嘗試 5 次，都沒有得到有效的生成結果（最好的一次產生全畫面雜訊），
> 詳見 `results/feasibility-report.md` 5.7 節。以下步驟保留供日後在記憶體更大的 Mac 上嘗試。
> 之後在 Colab 找到一個共同原因：舊版程式用 `from_pipe` 建立重繪管線時，diffusers 會把共用元件轉成 fp32
> （5.8 節）。Mac 上的混合型別與記憶體不足很可能也是它造成的（**推測，未在 Mac 重新驗證**）。

本專案的 Mac mini：**Apple M6、24 GB 統一記憶體、磁碟剩 296 GB**（2026-12-05 由使用者提供）。

bitsandbytes 不支援 Mac 的 GPU（MPS），所以 Mac 一律用原版 `Tongyi-MAI/Z-Image-Turbo`（下載 32.9 GB）。
好處是實驗結果代表原版模型，報告不必註明「量化版」。

**2026-12-05 在這台 Mac 上的實測紀錄**（torch 2.15.0、diffusers 0.43.0、macOS 27.0.1）：
1. **bf16**：模型下載（32.8 GB）與載入成功，生成第 1 步時中止：
   `MPSNDArrayMatrixMultiplication ... Destination NDArray and Accumulator NDArray cannot have different datatype`。
   → Mac 上改用 **fp16**。
2. **fp16、三個元件同時載入**：文字編碼器處理提示時記憶體不足：
   `MPS backend out of memory (MPS allocated: 30.17 GiB, ... max allowed: 30.19 GiB)`。
   → 加入**省記憶體模式**（Mac 預設開啟）：先只載入文字編碼器把提示轉成向量並存到硬碟快取，
   釋放後再只載入去噪模型與 VAE 來生成／重繪，兩組模型不同時放在記憶體裡。
3. **省記憶體模式 + fp16**：文字向量計算成功、去噪模型與 VAE 載入成功（記憶體問題解決），
   但生成第 1 步再次出現同一個 MPS 中止訊息。
4. **單獨測試運算**：fp16／bf16 矩陣相乘、Linear、bmm、SDPA（含遮罩）、addmm、fp32 Linear 全部正常。
   推測是模型內部有「fp32 輸入 × 半精度權重」的混合運算；在 CPU 上會丟出錯誤，在 MPS 上直接中止。
   → 加入**型別防護**（Mac 預設開啟）：每個 Linear／Conv／Norm 層執行前，把輸入轉成權重的型別，
   並印出實際發生轉型的層。**此防護尚未在 Mac 上實測。**
   若仍中止，設定 `GLYPHFIX_TRACE_DTYPE=1` 重跑：每一層呼叫都會印出名稱與輸入型別，中止前最後一行就是出問題的位置。

其他注意事項：
- 跑之前先**停掉 Ollama**，並關掉瀏覽器、視訊會議等大型程式。
- 用 `GLYPHFIX_SIZE=768` 把生成解析度從 1024 降到 768，減少暫存記憶體。
- 不要設定 `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`：它會拿掉記憶體上限，可能讓系統當掉。
- 省記憶體模式下若仍記憶體不足，或單張超過 3 分鐘，就改回 Colab 的量化版。

### B.1 安裝（只需做一次）

把 `glyphfix_colab.zip` 用 AirDrop 或雲端硬碟傳到 Mac mini，放在家目錄，然後在終端機執行：

```bash
cd ~ && unzip -o glyphfix_colab.zip -d glyphfix && cd glyphfix
```

```bash
python3.12 -m venv .venv && source .venv/bin/activate && pip install -U pip
```

```bash
pip install -e ".[dev,app,diffusion,lpips]"
```

```bash
mkdir -p fonts && curl -L -o fonts/NotoSansTC-VF.ttf "https://github.com/google/fonts/raw/main/ofl/notosanstc/NotoSansTC%5Bwght%5D.ttf" && curl -L -o fonts/NotoSansSC-VF.ttf "https://github.com/google/fonts/raw/main/ofl/notosanssc/NotoSansSC%5Bwght%5D.ttf"
```

```bash
python -m pytest -q tests
```

### B.2 每次執行前

```bash
brew services stop ollama
```

```bash
cd ~/glyphfix && source .venv/bin/activate && export GLYPHFIX_DEVICE=mps GLYPHFIX_SIZE=768 GLYPHFIX_DTYPE=fp16 PYTORCH_ENABLE_MPS_FALLBACK=1
```

`PYTORCH_ENABLE_MPS_FALLBACK=1`：遇到 MPS 不支援的運算時改用 CPU，而不是直接報錯。

### B.3 自我檢查（第一次會下載 32.9 GB 模型）

```bash
python -m glyphfix.experiments selfcheck --out ~/glyphfix_results
```

把印出的 JSON 貼給我。另開「活動監視器 → 記憶體」，留意記憶體壓力是否變紅。
省記憶體模式的流程：先印出「已算好 2 個提示的文字向量」，接著載入去噪模型，再開始生成。
文字向量快取在 `~/.cache/glyphfix/embeds/`，同一個提示之後不必再算。`fp32` 需要兩倍記憶體，24 GB 放不下。

### B.4 實驗與 Web App

指令與 Colab 筆記本相同，`--out` 都指到 `~/glyphfix_results`：

```bash
python -m glyphfix.experiments three-tests --out ~/glyphfix_results
```

```bash
python -m glyphfix.experiments gen --out ~/glyphfix_results --limit 30 --seeds 0
```

```bash
python -m glyphfix.experiments groups --out ~/glyphfix_results --limit 30 --seeds 0 --groups P,D,C,B
```

```bash
python -m glyphfix.experiments sweep --out ~/glyphfix_results --limit 10
```

```bash
python -m glyphfix.experiments denoise --out ~/glyphfix_results --limit 10
```

```bash
python -m glyphfix.experiments summarize --out ~/glyphfix_results
```

長時間執行時，可在指令前加上 `caffeinate -i`，避免 Mac 進入睡眠。Web App：

```bash
python app.py
```

然後在 Mac 的瀏覽器開啟 <http://127.0.0.1:7860>。跑完記得 `brew services start ollama` 把股票專案的服務開回來。

### B.5 結果傳回

把 `~/glyphfix_results` 整個資料夾壓縮後，用 AirDrop 或雲端硬碟傳回這台電腦，放到 `glyphfix/results/gpu/`，我再做彙總與報告。
**同一次實驗的所有組別都要在同一台機器、同一個模型上跑**，不要把 Mac 原版與 Colab 量化版的結果放在同一張表比較。

## C. 環境變數

| 變數 | 用途 | 預設 |
|---|---|---|
| `GLYPHFIX_DEVICE` | `cuda`／`mps`／`cpu` | 自動偵測 |
| `GLYPHFIX_GEN_MODEL` | 模型 repo id | CUDA 用量化版，其餘用原版 |
| `GLYPHFIX_DTYPE` | `bf16`／`fp16`／`fp32` | `bf16` |
| `GLYPHFIX_SIZE` | 生成解析度（像素，取 16 的倍數）；記憶體或時間吃緊時設 768 | 1024（Colab 筆記本設為 768） |
| `GLYPHFIX_LOW_MEM` | `1` 開啟／`0` 關閉省記憶體模式（文字編碼器與去噪模型分開載入） | Mac 開啟，其餘關閉 |
| `GLYPHFIX_EMBED_CACHE` | 文字向量的快取資料夾 | `~/.cache/glyphfix/embeds` |
| `GLYPHFIX_DTYPE_GUARD` | `1` 開啟／`0` 關閉型別防護 | Mac 開啟，其餘關閉 |
| `GLYPHFIX_UNIFY_DTYPE` | `1` 開啟／`0` 關閉「載入後把去噪模型統一轉成指定型別」 | Mac 開啟，其餘關閉 |
| `GLYPHFIX_TRACE_DTYPE` | `1`：每層呼叫都印出輸入型別（除錯用，輸出很多） | 關閉 |
| `GLYPHFIX_CPU_OFFLOAD` | 設為 `1` 時啟用 `enable_model_cpu_offload()`（VRAM 不足時） | 關閉 |
| `GLYPHFIX_BACKEND` | 設為 `synthetic` 時改用合成後端（沒有 GPU 時驗證流程） | 未設定 |

## D. 沒有 GPU 時可以做什麼

```bash
GLYPHFIX_BACKEND=synthetic uv run python app.py
```

Web App 會以「示範模式」啟動：圖片是程式合成的招牌，修正採用字形貼入。這只能展示流程，不能當作實驗結果。
