# Week 12：LLM AI Agent、多模態 AI Agent、Agent Skills

本週包含三個 Quiz，全部在 `main.ipynb` 依步驟分 cell 執行，核心程式放在 `Codes/`。Agent 採用 `ReAct`（Reasoning + Acting：模型輪流寫「想法 → 呼叫工具 → 讀工具結果」，直到能回答），引擎是自己實作的（不依賴 LangChain），全部使用預訓練模型，沒有訓練步驟，在單張 RTX 3090（24 GB）上完成。

| Quiz | 任務 | Agent 大腦 | 可用動作 | 主要結果 |
|---|---|---|---|---|
| 1 | LLM AI Agent：3 個任務 × 2 種問法 | Qwen2.5-7B-Instruct；進階加 Qwen3-VL-8B-Instruct | 5 個 Function | Qwen2.5 Zero-shot 3/6；6 組測試中 Qwen3-VL-8B + Plan & Reflect 最好（6/6），Qwen2.5 最好 4/6 |
| 2 | 多模態 Agent：影像處理 + Image Stitching、網路取圖、快取、語音對話 | Qwen2.5-VL-7B-Instruct | 8 → 9 → 11 個 Function | 拼接 2/3、取圖任務 1/2、語音指令 1/1；快取（熱）63.7 s → 0.9 s（約 71×），答案逐字相同；3 輪語音對話保留上下文 |
| 3 | 更全能的 Agent：2 個 Agent Skills + 自行撰寫程式碼 | Qwen2.5-VL-7B / Qwen3-VL-8B；Skills 另用 Claude Code（商用 Agent）測試 | 2 Skills + 11 Functions + `write_code` | Skill 測試：Claude Code 與開源 Agent 都成功；影像任務：自寫程式機制有運作，但 4 次輸出都沒通過內容驗證 |

## 專案結構

```
week12/
├── main.ipynb          # 主要執行流程與每題結果分析（每個結果 cell 後有「結果解讀」）
├── README.md
├── requirements.txt
├── Codes/
│   ├── common.py       # ChatLLM / VLM（Qwen2.5-VL、Qwen3-VL）/ GeminiLLM（同一個 chat() 介面）、GPU 管理、畫圖、文字卡片「截圖」
│   ├── tools.py        # 11 個 Function、registry、兩層快取（LLM 回應快取 + Function 結果快取）
│   ├── react.py        # ReAct 引擎：3 種 prompting、格式錯誤修復、重複動作防護、trace 紀錄與視覺化
│   ├── skills.py       # Agent Skills 載入器（SKILL.md 漸進揭露）＋ write_code 沙盒
│   ├── Quiz1.py        # 任務、自動檢查、6 組測試（2 LLM × 3 prompting）
│   ├── Quiz2.py        # 拼接資料、影像任務、快取實驗、VoiceAgent、Gradio 語音介面
│   └── Quiz3.py        # Skill 測試、影像任務、輸出內容驗證、決策表 / 決策矩陣
├── Skills/
│   ├── panorama-stitching/   # SKILL.md + scripts/check_overlap.py, stitch_panorama.py
│   └── photo-enhancement/    # SKILL.md + scripts/quality_report.py, enhance.py
├── Data/               # 拼接測試照片（自動下載）、網路照片、語音檔、快取
└── Outputs/            # 所有圖片（Q{n}_*.png）、結果表（q{n}_*.csv）、執行紀錄（q{n}_runs.json）、Agent 產出檔
```

## 11 個 Function

| # | Function | 用途 | 資料來源 / 實作 |
|---|---|---|---|
| 1 | `get_weather(city, date)` | 城市某天的天氣、高低溫、降雨機率 | Open-Meteo（免金鑰） |
| 2 | `convert_currency(amount, from, to)` | 即時匯率換算 | open.er-api.com |
| 3 | `calculator(expression)` | 安全數學計算，讓 LLM 不必心算 | Python AST 白名單（不用 `eval`） |
| 4 | `get_local_time(city)` | 當地時間與 UTC 偏移（算時差） | geocoding + `zoneinfo` |
| 5 | `search_wikipedia(query)` | 維基百科條目導言（繁中） | MediaWiki API |
| 6 | `analyze_image(path)` | 亮度、對比、清晰度、雜訊、黑邊；VLM 同時看到圖片 | OpenCV |
| 7 | `edit_image(path, operation)` | resize / crop / auto_crop / rotate / CLAHE / sharpen / denoise / gamma / edges / split_views | OpenCV |
| 8 | `stitch_images(paths)` | `SIFT` 特徵點 + `RANSAC` 幾何驗證，兩兩匹配 → 剔除無關照片 → 估計順序 → Stitcher → 合理性檢查（必要時改用 scans 模式）→ 裁黑邊 | OpenCV |
| 9 | `fetch_image(query / url)` | 從 Wikimedia Commons 搜尋下載照片，附作者與授權 | Wikimedia API |
| 10 | `text_to_speech(text)` | 文字轉語音（台灣神經語音）→ mp3 | edge-tts |
| 11 | `speech_to_text(audio_path)` | 語音轉文字（繁中） | Whisper large-v3-turbo（本地 GPU） |

所有 Function 都回傳 JSON（附 `source` / `url`），錯誤也以 JSON 回傳而不拋出例外，Agent 能在 Observation 讀到錯誤並修正。

## 環境與執行

- conda 環境 `mmip_env`（Python 3.11；torch 2.15 + CUDA 13、transformers 5.23、opencv 5、gradio 6、google-genai、edge-tts），完整清單見 `requirements.txt`。
- 使用模型：Qwen2.5-7B-Instruct（Quiz 1）、Qwen2.5-VL-7B-Instruct（Quiz 2、3）、Qwen3-VL-8B-Instruct（第二個大腦）、openai/whisper-large-v3-turbo（STT）。全部 bf16、`greedy decoding`（每次都取機率最高的字，同樣的輸入一定得到同樣的輸出）。
- **第二個大腦**：預設本地 `Qwen/Qwen3-VL-8B-Instruct`（可用環境變數 `SECOND_LLM` 更換）。原本用 Gemini 免費 API，但執行時持續回傳 `503 UNAVAILABLE`、每日額度用完後被降級到 flash-lite，結果無法重現，所以改成本地模型；`GeminiLLM` 介面仍保留（`GEMINI_API_KEY` 從 `.env` 讀取，每一步都記錄實際回答的模型）。
- 顯存管理：一次只放一個模型（Qwen2.5-7B 約 15 GB；Qwen2.5-VL-7B 加 Whisper 約 18 GB；Qwen3-VL-8B 約 17.5 GB），載入新模型時自動卸載前一個。
- 需要網路：Open-Meteo、匯率、維基百科、Wikimedia、edge-tts。拼接測試照片第一次執行時會從 OpenCV 官方 `opencv_extra` 下載到 `Data/q2_stitch/src/`。
- 依序執行 `main.ipynb`。**修改 `Codes/` 後要重啟 kernel**，否則會繼續使用舊程式。
- 圖片內文字一律使用英文；圖片存成 `Q1_*`…`Q3_*`，結果表與執行紀錄存成 `q1_*`…`q3_*`。

---

## Quiz 1：LLM AI Agent（5 個 Function + ReAct）

**5 個 Function 直接呼叫**（全部成功，截圖 `Outputs/Q1_function_returns.png`）

![Q1 function returns](Outputs/Q1_function_returns.png)

| Function | 這次的回傳重點 | 用途：為什麼 Agent 需要它 | 延遲 |
|---|---|---|---|
| `get_weather` | 東京 12/4 晴朗、8.7–14.2 °C、降雨機率 0 % | LLM 不知道即時天氣，要查才能回答「要不要帶傘」 | 1.68 s |
| `convert_currency` | 30000 TWD = 146,304.54 JPY，附更新時間 | 匯率每天變動，避免模型用訓練資料裡的舊匯率 | 0.58 s |
| `calculator` | `round(634/508, 3)` = 1.248 | 讓 LLM 不必心算；AST 白名單，不執行任意程式 | 0.00 s |
| `get_local_time` | 倫敦 10:58、UTC+0、`is_dst = false` | 算時差需要當下的夏令時間狀態 | 0.96 s |
| `search_wikipedia` | 晴空塔 634 公尺，附條目 URL | 補足模型知識，並提供可以引用的來源 | 1.02 s |

**任務設計**：3 個任務 × 2 種問法，每個任務至少需要 2 個 Function，3 個任務合起來用到全部 5 個。

| 任務 | Function | A 問法（明確） | B 問法（口語、隱含需求） |
|---|---|---|---|
| T1 | 天氣 + 匯率 | 請查東京明天的天氣，30000 新台幣換成日圓大約是多少？ | 明天飛東京～需要帶傘嗎？三萬台幣大概能換多少日幣？ |
| T2 | 時間 + 計算機 | 倫敦和台北的當地時間各是幾點？相差幾個小時？ | 台北時間晚上 9 點打給倫敦的朋友，那時倫敦是幾點？ |
| T3 | 維基百科 + 計算機 | 晴空塔和台北 101 各有多高？高多少公尺？是幾倍？ | 晴空塔跟台北 101 哪個比較高？差幾公尺、大概幾倍？ |

自動檢查 = `tool_ok`（必要的 Function 都有呼叫）+ `answer_ok`（答案中的關鍵數字與 Function 回傳值一致，例如時差 8 小時、高 126 m、1.248 倍）。

**ReAct 執行**（Qwen2.5-7B、Zero-shot）：system prompt 列出 5 個 Function 的簽名與說明，模型輸出 `Thought / Action / Action Input`，引擎執行後回傳 `Observation`，直到 `Final Answer`。

| 任務 | A 問法 | B 問法 |
|---|---|---|
| T1 天氣＋匯率 | ✔ 晴朗、146,304.54 日圓 | ✔ 從「要帶傘嗎」推出要查天氣 |
| T2 時間＋計算 | ✘ 時差算成「191.8 小時」 | ✘ 答「倫敦上午 10 點」 |
| T3 維基＋計算 | ✘ 只給百分比，沒有 126 公尺 | ✔ 126 公尺、1.25 倍 |

![Q1 ReAct T1-A](Outputs/Q1_react_qwen_zero_shot_T1-A.png)

- 6 題都呼叫了正確的 Function（`tool_ok` 6/6），錯誤全部出在「拿到 Observation 之後的推理」。calculator 只保證「照算式算對」，不保證算式對。
- B 問法不一定比較難：T3 的 B 直接問「差幾公尺」反而成功，A 要求的項目較多，模型漏掉一項。

### 進階 ①：第二個 LLM × 三種 Prompting（6 組測試）

| 技巧 | 做法 |
|---|---|
| Zero-shot ReAct | 只給 Function 說明 + 格式規則 |
| Few-shot ReAct | 再加一個完整示範（大阪天氣 + 美金換台幣，與測試任務不同） |
| Plan + Reflect ReAct | 第一個 Thought 先列計畫；每次 Observation 後檢查，Final Answer 前寫 `Check:` 逐項核對 |

| LLM | Prompting | 成功 | tool_ok | answer_ok | 格式錯誤 | 平均時間 |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | Zero-shot | 3/6 | 1.00 | 0.50 | 2 | 15.0 s |
| Qwen2.5-7B | Few-shot | 2/6 | 0.67 | 0.50 | 0 | 12.0 s |
| Qwen2.5-7B | Plan + Reflect | 4/6 | 0.67 | 0.83 | 2 | 16.1 s |
| Qwen3-VL-8B | Zero-shot | 5/6 | 0.83 | 1.00 | 0 | 14.1 s |
| Qwen3-VL-8B | Few-shot | 5/6 | 0.83 | 1.00 | 0 | 13.7 s |
| Qwen3-VL-8B | Plan + Reflect | **6/6** | 1.00 | 1.00 | 0 | 18.0 s |

![Q1 six tests](Outputs/Q1_six_tests_summary.png)

**結論**
- **模型的差距比 prompting 的差距大**：Qwen3-VL-8B 三種 prompting 都 ≥ 5/6、格式錯誤 0；Qwen2.5-7B 最好 4/6。
- **Few-shot 讓 Qwen2.5 變差**：示範例子沒有用 calculator，模型連「查完就直接回答」的流程一起模仿。Few-shot 示範的不只是格式，還有解題流程。
- **Plan + Reflect 對兩個模型都最好**：計畫讓「算高度差」「算倍數」成為明確步驟，代價是最慢、生成 token 最多。
- **最難的是 T2-B**（隱含的時區推算），Qwen2.5 三種 prompting 全錯。
- 自動檢查有兩種誤差：答案對但沒用必要工具被判失敗；過程有錯（算 508/634 卻寫 634÷508）但數字在容許範圍內被判成功。
- 每題 12–18 s，幾乎都是 LLM 生成（Function 合計 < 3 s）。

### 進階 ②：展開一次任務的 ReAct 流程（Qwen3-VL-8B · Plan + Reflect · T2-B）

| 步驟 | Thought（摘要） | Action | Observation |
|---|---|---|---|
| 1 | **Plan**：查倫敦時區 → 換算 → 回答；計畫憑記憶寫「台北比倫敦快 7 小時」 | `get_local_time(倫敦)` | 倫敦 UTC+0、`is_dst = false` |
| 2 | 倫敦 UTC+0、台北 UTC+8 → 差 8 小時 | `calculator("21 - 8")` | `13` |
| 3 | **Check**：時差已確認、21:00 對應 13:00 | Final Answer：倫敦下午 1 點 | — |

![Q1 expanded ReAct](Outputs/Q1_expanded_react_trace.png)

- **Observation 修正了計畫中的錯誤**（7 → 8 小時），這正是 ReAct 和「只靠模型記憶」的差別。
- prompt tokens 975 → 1,149 → 1,283：每一步都把前面的內容接在 prompt 後面，這是 ReAct 越長越慢的原因。
- 不夠嚴謹處：台北 UTC+8 沒有查，是模型自己的知識；`21 - 8` 跨日時會出錯，應寫 `% 24`。

---

## Quiz 2：多模態 AI Agent（影像處理 + Image Stitching）

大腦換成 **Qwen2.5-VL-7B**：影像 Function 回傳的圖片會附在 Observation 裡，模型可以「看到」結果。與作業一不同，這裡新增 3 個影像處理 Function（#6–8），Agent 共有 **8 個 Function**，再加入 #9 `fetch_image`、#10 TTS、#11 STT。

**資料**：OpenCV 官方 stitching 測試照片（真實手持連拍），**打亂順序並重新命名**。
- `boat_set`：6 張船照 + 1 張不相關的報紙照片（`shot_2`），用來測試剔除能力。
- `map_set`：同一張紙本地圖分 4 次掃描，需要 `scans` 模式。
- 答案存在 `_answer_key.json`，不給 Agent 看。

![Q2 boat set](Outputs/Q2_boat_set_inputs.png)

**3 個影像 Function 直接呼叫**（截圖 `Outputs/Q2_image_function_returns.png`）

| Function | 這次的呼叫 | 回傳重點 | 用途 |
|---|---|---|---|
| `analyze_image` | `shot_1.jpg` | 3888×2592、亮度 107.2、對比 35.6、清晰度 496.1 | 讓 Agent 用**數字**判斷畫質 |
| `edit_image` | `enhance_contrast`（`CLAHE`：分區做直方圖等化的局部對比增強） | 對比 35.6 → 43.1，附輸出路徑 | 11 種編修操作；回傳前後指標，Agent 能驗證修改是否有效 |
| `stitch_images` | boat_set 7 張（已打亂） | 6 張拼成 3584×803，排除 `shot_2.jpg`，順序完全正確 | 一次完成匹配、剔除、排序、拼接、裁邊 |

![Q2 image function visuals](Outputs/Q2_image_function_visuals.png)

- 兩張照片能不能接，看 `RANSAC inliers`（特徵點配對中，符合同一個幾何轉換的點數；越多代表重疊越可靠）。報紙照片和船照的 inliers 只有 1–9，相鄰船照之間有 41–544，門檻 40 能清楚分開（`Q2_pair_inliers.png`）。輸出面積只有輸入總面積的 0.47 倍，沒有投影爆開。

### ReAct + 8 個 Function：Image Stitching

| 任務 | Agent 的做法 | 結果 | 檢查 |
|---|---|---|---|
| S1-A（明確列出要回報的項目） | 7 張全部交給 `stitch_images` | 6 張拼成 3584×803，正確說出排除 `shot_2.jpg` 並描述畫面 | ✔ |
| S1-B（口語：「順便評估品質」） | 同上，拼完就回答 | 宣稱「7 張接成」，品質沒有用 `analyze_image` 量測 | ✘ |
| S2（平面地圖掃描） | 主動指定 `mode="scans"` | 4 張拼成 1127×1137 | ✔ |

![Q2 S1-A result](Outputs/Q2_agent_result_S1-A.png)

![Q2 S2 result](Outputs/Q2_agent_result_S2.png)

- S2 選對模式，但理由寫成「需要水平方向上的拼接」；正確理由是掃描是平移、不是相機旋轉。地圖上的白線是原始紙本的摺痕，不是接縫。
- S1-B 失敗：口語問法沒有逐項列出要量測什麼，7B 模型就用「拼接成功」代替「品質評估」。同一組照片在 S1-A 問題明確時答案正確。

### 第 9 個 Function：`fetch_image` → 指定的影像處理任務

`fetch_image` 從 Wikimedia Commons 搜尋到 *Hong Kong Harbour Night 2019-06-11*，下載 1920×908 的版本，附作者 Benh LIEU SONG (Flickr)、授權 CC BY-SA 4.0。

| 任務 | 動作序列 | 結果 | 檢查 |
|---|---|---|---|
| F1 維多利亞港：取圖 → 分析 → 切 3 張 → 拼回 → 比較 | fetch → analyze → split(0.2) → stitch ✘ → **split(0.35) → stitch ✔** → analyze | 拼回 1771×751（寬度為原圖 0.92 倍），正確比較尺寸與清晰度並註明作者與授權 | ✔ |
| F2 台北 101 夜景：取圖 → 檢查 → 改善 | fetch → analyze → gamma 1.2 → CLAHE clip 0.1 | 亮度 59.0 → 46.1、對比 27.9 → 27.4，**反而變差**，卻宣稱改善 | ✘ |

![Q2 F1](Outputs/Q2_fetch_task_F1.png)

- **F1 是根據錯誤訊息修正的完整範例**：第一次 20 % 重疊切割拼接失敗，錯誤回傳附了「用較大的 overlap 重切」的提示，Agent 照做後成功。重複防護會比對輸入檔內容，所以參數相同但切圖已改變的第二次拼接不會被誤擋。
- **F2 沒有用好量測結果**：`analyze_image` 正確判斷「偏暗、對比偏低」，Agent 卻選了會變暗的 gamma 1.2（說明寫明 gamma < 1 才變亮），CLAHE 的 clip 0.1 也太小。自動檢查比對前後量測值，判為失敗。
- F1 中 Agent 呼叫了不存在的 `compare_images`，引擎回傳可用清單後改用已有的量測結果作答。

### 進階 ①：快取（Cache）有無的比較

| 層 | Key | 失效條件 |
|---|---|---|
| LLM 回應快取 | sha1(模型 + 完整 messages（圖片用像素 hash）+ stop) | 任何一個字或圖片不同就 miss |
| Function 結果快取 | sha1(函數名 + 參數 + 輸入檔**內容** hash) | 輸入檔改變；輸出檔被刪除或被覆寫（存入時記錄輸出檔 sha1）；超過 `TTL`（存活時間：天氣 30 分、匯率 1 小時；時間類不快取） |

同一個 F1 任務依序跑：無快取 ×2 → 有快取（冷）→ 有快取（熱）→ 換句話說。

| 條件 | 總時間 | LLM 時間 | LLM 快取命中 | Function 快取命中 | 和無快取答案相同 | 加速 |
|---|---|---|---|---|---|---|
| 無快取 #1 | 67.3 s | 59.0 s | 0/11 | 0/10 | ✔ | — |
| 無快取 #2 | 60.0 s | 55.5 s | 0/11 | 0/10 | ✔ | — |
| 有快取（冷） | 66.3 s | 55.3 s | 0/11 | 0/10 | ✔ | 1.0× |
| **有快取（熱）** | **0.9 s** | **0.0 s** | **11/11** | **4/10** | **✔** | **約 71×** |
| 換句話說 | 54.4 s | 52.9 s | 0/11 | 4/10 | ✘（措辭不同，任務成功） | 1.2× |

![Q2 cache comparison](Outputs/Q2_cache_comparison.png)

**結論**
- **速度**：LLM 生成約佔 90 % 時間，所以 LLM 回應快取是主要的加速來源；熱快取 11 步全部命中，約 71 倍。冷快取多出約 8 s 寫入快取與計算圖片 hash，只在第一次付出。
- **表現**：熱快取走完全相同的 11 步，Final Answer 逐字相同；greedy decoding 下同樣的輸入一定得到同樣的輸出，重用是安全的。拼接固定了 OpenCV 隨機種子、Observation 移除了耗時欄位，實驗才能重現。
- **Function 快取 4/10 是正確行為**：兩次切圖寫入同樣的檔名，內容互相覆寫，舊結果不能重用；失敗的呼叫不快取。
- **換句話說**：措辭不同，LLM 快取全部 miss。精確比對安全但命中率有限；要讓同義問題也命中需要語意相似度快取，但有回錯答案的風險。
- 快取正確性：同一張圖第二次分析命中；檔案內容改變（亮度 107.2 → 63.9）後自動失效；即時資料（`get_local_time`）永遠不快取。

### 進階 ②：Text-to-Speech（#10）與 Speech-to-Text（#11）→ 語音對話

- `text_to_speech`：edge-tts 台灣女聲，24 字合成 5.78 s 語音，耗時 1.25 s。
- `speech_to_text`：本地 Whisper large-v3-turbo，第一次含模型載入 6.1 s，之後每段 0.2–0.4 s；「多模態」被聽成「多摩泰」，專有名詞是 STT 的弱點。
- `VoiceAgent`：使用者語音 → STT → ReAct（11 個 Function，保留對話歷史）→ 口語化回答 → TTS。使用者的語音用另一個聲音合成以便重現；Q2.7 有 Gradio 麥克風介面。

| 輪 | 使用者說（STT 結果） | Agent 動作 | 語音回覆 | 評語 |
|---|---|---|---|---|
| 1 | 請幫我把船的那組照片拼成一張全景圖 | `stitch_images` | 成功將船的那組照片拼接成一張全景圖。 | ✔ |
| 2 | 拼好的那張全景清不清楚？對比不夠就增強 | `analyze_image` → `enhance_contrast` | 圖片對比度已經增加。 | ✘ 對比 33.6 → 33.6 沒變 |
| 3 | 臺北明天會下雨嗎？ | `get_weather` | 臺北明天會是陰天，不會下雨。 | ✔ |

![Q2 voice conversation](Outputs/Q2_voice_conversation.png)

- **多輪上下文**：第 2 輪「拼好的那張」沒有說檔名，Agent 從歷史找到全景圖；第 3 輪換話題也能切換到正確的 Function。
- 語音化處理：Final Answer 中含檔案路徑的子句會先移除再送 TTS。
- **V1 語音指令**：只給一個音檔，Agent 自己依序呼叫 `speech_to_text` → `stitch_images`（scans，1127×1137）→ `text_to_speech` 回報，11 個 Function 串成完整的語音任務。

---

## Quiz 3：更全能的 AI Agent（2 個 Agent Skills + 自行撰寫程式碼）

**兩個 Agent Skills**（Anthropic SKILL.md 格式：YAML front matter 的 `name` / `description` + 說明 + `scripts/`，每個腳本輸出一個 JSON）

| Skill | 用途 | 腳本 | 刻意寫明「不做什麼」 |
|---|---|---|---|
| `panorama-stitching` | 檢查重疊 → 剔除無關照片 → 估計順序 → 選 panorama / scans 模式 → 拼接 → 裁黑邊 | `check_overlap.py`、`stitch_panorama.py` | 小星球 / 魚眼等投影、動畫、標註 |
| `photo-enhancement` | 量測（亮度/對比/清晰度/雜訊/色偏）→ 自動或指定修正 → 再量測 | `quality_report.py`、`enhance.py` | 藝術風格（素描、卡通）、幾何變形 |

**漸進揭露**（progressive disclosure，同 Claude Code）：system prompt 只列 Skill 名稱與描述；要用時 `load_skill` 讀 SKILL.md，再 `run_skill_script` 執行腳本。

**自行撰寫程式碼**：`write_code` 先做靜態檢查（禁止刪檔、連網、shell、讀環境變數），存成 `Outputs/q3_workspace/gen_XX.py`，在獨立 process 中執行（逾時 120 秒），stdout / stderr / 新檔案（含圖片）回傳成 Observation。

### Skill 測試：商用 Agent（Claude Code）與開源 Agent

`main.ipynb` 會把 `Skills/*` 複製到 `week12/.claude/skills/`，在 week12 資料夾啟動 Claude Code 即可用 `/skills` 看到兩個 Skill。測試提示：
1. 請用 panorama-stitching skill 把 Data/q2_stitch/boat_set 的 7 張照片拼成全景，存到 Outputs/q3_workspace/claude_pano.jpg，並告訴我排除了哪張
2. 請用 photo-enhancement skill 檢查並改善 Outputs/q3_workspace/claude_pano.jpg 的畫質，列出前後數值

![Q3 Claude Code skill 1](Outputs/Q3_claude_code_skill1.png)

![Q3 Claude Code skill 2](Outputs/Q3_claude_code_skill2.png)

| 測試 | 結果 |
|---|---|
| Claude Code × panorama-stitching | 依 Workflow 先檢查重疊，排除報紙照片 shot_2（inliers 1–9），6 張拼成 3584×803 |
| Claude Code × photo-enhancement | 診斷出低對比、色彩偏淡；對比 33.6 → 41.5、飽和度 49.1 → 59.4，並指出雜訊增加的代價 |
| Qwen2.5-VL-7B × panorama-stitching | load → 直接拼接地圖（選 scans，1127×1137），跳過建議的重疊檢查 |
| Qwen2.5-VL-7B × photo-enhancement | load → `enhance.py --ops auto` 列出前後數值，跳過診斷，雜訊增加一倍沒有提醒 |

兩種 Agent 都會先讀 SKILL.md 再執行腳本，Skill 的漸進揭露設計可以被不同的 Agent 使用。Claude Code 完整照「診斷 → 修正 → 驗證」三步並看圖確認；7B 模型會用 Skill，但會省略步驟。

### 影像處理任務：需要 Skill，也需要自行撰寫程式碼

| 任務 | 內容 | Skill | 必須自寫程式的部分 |
|---|---|---|---|
| T1 | 船隻照片 → 全景 → 畫質改善 → **小星球投影** | 兩個都要 | 極座標投影：兩個 SKILL.md 都寫明不含此功能，11 個 Function 也沒有 |
| T2 | 上網下載馬特洪峰照片 → 改善畫質 → **鉛筆素描** | photo-enhancement | 素描風格化 |

輸出檔做內容驗證（`validate_output`）：小星球必須是正方形、黑色空白 < 25 %、圓環 > 80 % 有內容；素描必須接近灰階且背景偏亮。

| 大腦 | 任務 | Skill 的使用 | write_code（成功 / 次數） | 內容驗證 |
|---|---|---|---|---|
| Qwen2.5-VL-7B | T1 小星球 | 讀了兩個 SKILL.md，但沒有執行拼接腳本 | 0 / 3 | ✘ 沒有輸出檔 |
| Qwen2.5-VL-7B | T2 素描 | `enhance.py` | 1 / 2 | ✘ 黑底白線 |
| Qwen3-VL-8B | T1 小星球 | 兩個 Skill 都正確執行 | 1 / 1 | ✘ 黑色 55 %、圓環只填滿 58 % |
| Qwen3-VL-8B | T2 素描 | `enhance.py` | 1 / 1 | ✘ 黑底白線 |

![Q3 result T1 Qwen3](Outputs/Q3_result_T1_Qwen3.png)

**結論**
- **「自行撰寫程式碼」機制有正常運作**：4 次都在讀完 SKILL.md 後判斷沒有合適的程式，才呼叫 `write_code`。Qwen2.5 在 T2 第一次出現 `NameError`，讀到錯誤後補上 import 就成功，是完整的「寫 → 失敗 → 讀錯誤 → 修正」循環。
- **失敗在於 7–8B 模型的程式品質與自我驗證**：小星球的映射方向寫反（應該用 `inverse mapping`：對輸出圖的每個像素，反推它來自全景圖的哪個位置，才不會留下空洞）；素描寫成 Canny 邊緣（正確作法是灰階 → 反相 → 模糊 → `color dodge`（用模糊的反相圖去「提亮」原圖，只留下深色線條））。輸出圖已附在 Observation，Qwen3 仍宣稱「符合要求」。
- `validate_output` 檢查的是輸出內容而不只是「檔案存在」，所以這 4 個看似完成的結果都被判為失敗。

### 進階：展開 ReAct —— 每一步都在「2 個 Skill / 11 個 Function / 自行撰寫」之間抉擇

證明方式：system prompt 每一步都列出同一組 **14 個選項**；每一步必須寫 `Decision: skill | function | code` 並說明為什麼不選另外兩類；引擎比對宣告的類別與實際動作。

| 步驟 | Decision | 實際動作 | 理由 | 結果 |
|---|---|---|---|---|
| 1 | skill | `load_skill(panorama-stitching)` | `stitch_images` 也能拼，但描述相關的 Skill 優先讀 | 讀到完整 SKILL.md |
| 2 | skill | `run_skill_script(stitch_panorama.py)` | Skill 有現成腳本，不需要自己寫 | 排除 shot_2，3584×803 |
| 3 | skill | `load_skill(photo-enhancement)` | Skill 有「診斷 → 修正 → 驗證」流程 | 讀到完整 SKILL.md |
| 4 | skill | `run_skill_script(enhance.py --ops auto)` | 同上 | 對比 33.6 → 41.5 |
| 5 | **code** | `write_code`（小星球投影） | 兩個 SKILL.md 都寫明不含投影，11 個 Function 也沒有 | 程式執行成功，但投影錯誤 |
| 6–10 | — | `Action: none` ×4 → Final Answer | 格式錯誤，被重複防護擋下後強制作答 | 宣稱完成 |

![Q3 decision matrix](Outputs/Q3_decision_matrix_T1_Qwen3-VL-8B-Instruct.png)

![Q3 decision counts](Outputs/Q3_decision_counts.png)

- 5 個有效決策中，宣告的類別與實際動作 **5/5 一致**；決策矩陣每一列只有一格被選中，路徑是 Skill ×4 → 自行撰寫 ×1，符合「Skill 優先 → Function → 自己寫」的規則。
- 這次的失敗發生在「選對 code 之後，程式本身寫錯」，屬於執行品質問題，不是選擇問題。

---

## 已知限制

1. 大腦都是 7–8B 本地模型：會選對工具，但常在「用 Observation 的數值推理」與「自我驗證」上出錯（Q1 時差、Q2 F2 / 語音第 2 輪宣稱改善、Q3 程式寫錯仍宣稱完成）。商用 Agent（Claude Code）只用於 Skill 測試。
2. 第二個大腦原本規劃用 Gemini API，因持續 503 無法重現而改用本地 Qwen3-VL-8B。
3. 樣本數小（Q1 每組 6 題、Q2 每類 1–3 題、Q3 每個大腦 2 題），差異不具統計顯著性；自動檢查也有誤判（見 Q1 進階 ①）。
4. 網路服務（天氣、匯率、Wikimedia、edge-tts）的回傳會隨時間改變，重跑時數值可能不同。

## 輸出檔案（`Outputs/`）

| Quiz | 圖片 | 結果表 / 紀錄 |
|---|---|---|
| 1 | `Q1_function_returns.png`、`Q1_query_matrix.png`、`Q1_react_qwen_zero_shot_T1-A.png`、`Q1_react_qwen_zero_shot_T1-B.png`、`Q1_six_tests_summary.png`、`Q1_expanded_react_trace.png`、`Q1_expanded_react_timeline.png` | `q1_summary.csv`、`q1_runs.csv`、`q1_runs.json`、`q1_ground_truth.json` |
| 2 | `Q2_boat_set_inputs.png`、`Q2_map_set_inputs.png`、`Q2_pair_inliers.png`、`Q2_image_function_returns.png`、`Q2_image_function_visuals.png`、`Q2_react_stitch_S1-A.png`、`Q2_agent_result_S1-A.png`、`Q2_agent_result_S1-B.png`、`Q2_agent_result_S2.png`、`Q2_fetch_image_return.png`、`Q2_fetch_task_F1.png`、`Q2_fetch_task_F2.png`、`Q2_cache_comparison.png`、`Q2_tts_stt_returns.png`、`Q2_voice_conversation.png` | `q2_summary.csv`、`q2_cache_experiment.csv`、`q2_runs.json`；Agent 產出在 `agent_work/`、`agent_audio/` |
| 3 | `Q3_claude_code_skill1.png`、`Q3_claude_code_skill2.png`、`Q3_generated_code_T{1,2}_Qwen{2.5,3}.png`、`Q3_result_T1_Qwen3.png`、`Q3_result_T2_Qwen2.5.png`、`Q3_result_T2_Qwen3.png`、`Q3_expanded_react_T1_Qwen3-VL-8B-Instruct.png`、`Q3_decision_matrix_T1_Qwen3-VL-8B-Instruct.png`、`Q3_decision_counts.png` | `q3_summary.csv`、`q3_runs.json`；Agent 產出在 `q3_workspace/` |
