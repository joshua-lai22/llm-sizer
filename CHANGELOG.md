# 更新紀錄

## v5.0 — 2026-12-14

由 vRAM / GPU Sizer v4 改版為 **LLM Sizer**，獨立成本 repo 並以 GitHub Pages 上線。

### 新功能

- **端到端延遲 E2E**：輸入 tokens 與輸出 tokens 分開設定（可直接輸入精確數字，如 50,000 / 30,000）。
  E2E = TTFT + 輸出 tokens ÷ 單流速度。KV 記憶體以輸入+輸出合計長度計，decode 每步讀取的 KV 取平均上下文長度。
- **8 卡 SXM 平台比較卡**：同模型、同工作負載下，HGX H200 ×8、B200 ×8、B300 ×8（TP=8、單副本）的 VRAM、TTFT、單流速度、E2E 與相對倍數。
- **實測校正**：輸入目前配置的實測 E2E，其他平台按同比例校正；配置一變就自動清除舊實測值。
- **參考基準 GPU**：L20 48GB、HGX H20 96GB（非 Lenovo 在售），供與客戶既有設備對照。

### 修正

- **流水線並行（PP）單流速度被低估 PP 倍**：v4 把氣泡係數多乘一次（8 卡 PP 單流顯示約 1 tok/s）。
  現在單一序列同時只佔用一個 stage，PP 不改善也不惡化單流延遲；多條序列可分成 min(序列數, PP) 組同時運作。
  單一請求的 TTFT 也不再假設能同時用上所有 stage 的算力。張量並行（TP）的結果與 v4 完全相同（5,760 組配置回歸比對無差異）。
- HGX B300 的 dense FP4 算力由 9,000 更正為 13,500 TFLOPS／卡（NVIDIA HGX 規格：8 卡 108 PFLOPS，為 B200 的 1.5 倍）。
- 線上刷新解析 `config.json` 時，可辨識 Qwen3.5+/Qwen4、GLM-5.3-Flash 的線性混合注意力（原本會當成一般 GQA，KV 高估約 4 倍）。

### 模型清單（Qwen、DeepSeek 置頂）

新增 15 筆、更新 2 筆，共 57 筆。架構參數取自 Hugging Face `config.json` / model card（2026-12-14 查核）。

- **Qwen**：Qwen4-35B-A3B、Qwen3.8-Flash-Next (180B-A6B)、Qwen3.8-27B、Qwen3.8-2.4T-A95B
- **DeepSeek**：DeepSeek-V4.1-Flash-1017 (763B-A16B，prefill 8B)；V4-Pro、V4-Flash 更新為正式版 0813 / 0731，
  KV 改依 config 的 compress_ratios 推估（原為保守的 MLA 估法）
- **GLM**：GLM-5.3、GLM-5.3-Flash
- **Kimi**：Kimi K2.6
- **MiMo**：MiMo-V2.6-Pro、MiMo-V2.6-Flash
- **Inkling**：Inkling-2-Small、Inkling-2-Mini
- **Nemotron**：Nemotron 3.5 Super VL 120B-A12B
- **Mistral**：Mistral Large 4 (1T-A52B)、Mistral Medium 3.5 (128B dense)

Gemma、GPT-OSS 查核後無新的開源權重。

### 對照

- apxml VRAM Calculator：v4.9（2026-12-01）。其輸出為 VRAM、生成速度、TTFT 與租賃成本，沒有輸出長度欄位與 E2E。
