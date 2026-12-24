# 奧德賽 — 特洛伊開場 10 秒：在這台電腦完成

只需要**官方版 Blender 5.3.1**。不必安裝 Python 套件，也不執行任何未簽章的程式，所以 Smart App Control 可以開著。
EXR 用 Blender 內建的 OpenImageIO 讀寫，MP4 也由 Blender 輸出。

## 執行

1. 解壓縮到路徑只有英文的位置，例如 `C:\odyssey_troy`。硬碟請留 10 GB 空間。
2. 在該資料夾開啟 PowerShell。Blender 若不在預設位置，請改掉第一段路徑。

先跑草稿（估計 10–15 分鐘，960×540、有雜訊，用來檢查動態）：

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --factory-startup --python run.py -- --preview
```

再跑正式版（估計 1–1.5 小時，1920×1080）：

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --factory-startup --python run.py
```

最後一行出現 `DONE in …` 就是完成。

| 成品 | 位置 |
|---|---|
| 正式版 | `work\odyssey_troy_10s.mp4` |
| 草稿 | `work\odyssey_preview.mp4` |
| 完整紀錄 | `work\log.txt` |

## 說明

- **可以隨時中斷**：按 Ctrl+C 會立刻停止。之後再下同一個指令，就會接續，已完成的格不會重算。
- **五個階段**：下載貼圖（約 100 MB，只有第一次）→ 海洋模擬 → 算圖 240 格 → 合成 → 輸出 MP4。
- **已有貼圖**：先前試算下載過的 `assets` 資料夾可以直接複製到這裡，就不會重新下載。
- **電腦還能用嗎**：算圖以較低的優先權執行，過程中 Windows 不會自動睡眠；筆電請插電，不要闔上螢幕。
- **出錯時**：畫面會印出 `FAILED` 和最後 30 行訊息。請把那一段，或整個 `work\log.txt`，貼給 Claude。
- **改了場景或鏡頭以後**：請先刪除 `work\beauty`、`work\final`，否則會沿用舊的畫面。`work\vol` 和 `work\embers` 是依照目前的鏡頭預先算好的，改鏡頭就要請 Claude 重算這兩份。
