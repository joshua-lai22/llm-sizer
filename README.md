# LLM Sizer

開源權重 LLM 的 GPU 記憶體、推論速度與**端到端延遲（E2E latency）**估算器。單一 HTML 檔，無需安裝。

**線上版：<https://joshua-lai22.github.io/llm-sizer/>**

> 個人維護的估算工具，非 Lenovo 官方 sizing 結果。正式規劃請以
> [Lenovo LLM Sizing Tool (LP2487)](https://lenovopress.lenovo.com/lp2487-lenovo-llm-sizing-tool) 與實測為準。
> 所有數字都是 roofline（理論上限）估算，實測通常較慢，請用頁面上的「實測校正」欄位校正。

## 能回答什麼問題

- 這個模型在這組 GPU 上放不放得下？VRAM 怎麼分配（權重、KV cache、activation、框架開銷）？
- 單一請求的 **E2E 延遲 = TTFT + 輸出 tokens ÷ 單流速度** 是多少？（輸入、輸出 token 數可分開設定）
- 同一個模型與工作負載，換成 **8 卡 SXM 的 H200 / B200 / B300**，TTFT、單流速度、E2E 各差多少？
- 已有既有設備的實測值時，輸入後按同比例校正其他平台。
- 微調（LoRA / QLoRA / full）、多模型共用 GPU 池、集群拓撲（TP × PP × DP）、能耗電費、Lenovo ThinkSystem 伺服器與 E-W 交換器建議。

## 模型與 GPU

- 模型：Qwen、DeepSeek 優先，另含 GLM、Kimi、MiMo、GPT-OSS、Gemma、Inkling、Nemotron、Mistral 的開源權重。
  架構參數取自各模型在 Hugging Face 的 `config.json` 與 model card；標示 ⚠ 的項目含估計值。
- GPU：Lenovo lp0768 在售的資料中心 GPU，另有「參考基準」群組（L20、H20，非 Lenovo 在售）供既有設備對照。

## 更新方式

每週一早上由排程任務自動執行：

1. 對照 [apxml VRAM Calculator](https://apxml.com/zh/tools/vram-calculator) 的版本，有改版時評估並移植適用的變更（重新實作，不複製程式碼）。
2. 檢查各家在 Hugging Face 的新開源模型，讀取 `config.json` 後加入清單。
3. 跑 `node tests/engine.test.js`，通過才推上 `main`；GitHub Pages 隨即更新。

同步狀態記在 [`sync-state.json`](sync-state.json)，每次變更記在 [`CHANGELOG.md`](CHANGELOG.md)。

## 檔案

| 檔案 | 用途 |
|---|---|
| `index.html` | 整個工具。第一個 `<script>` 是無 DOM 依賴的計算引擎（`MODELS`、`GPUS`、`computeInference` …），第二個是 UI 與中英文字串 |
| `tests/engine.test.js` | 引擎測試：每個模型、每張 GPU 都要算得出合理數字 |
| `sync-state.json` | 每週排程的同步狀態（已對照的 apxml 版本、各家最後看到的模型） |
| `CHANGELOG.md` | 更新紀錄 |

## 本機測試

```bash
node tests/engine.test.js
```

直接用瀏覽器開 `index.html` 即可使用；「更新模型列表」等線上按鈕需要網路。
