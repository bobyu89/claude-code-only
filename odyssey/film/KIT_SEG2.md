# 奧德賽 第 2 段（10–20 秒）：用顯示卡算圖

只需要**官方版 Blender 5.3.1**。不必安裝 Python 套件，也不執行任何未簽章的程式，所以 Smart App Control 可以開著。

會自動使用顯示卡：NVIDIA（OptiX／CUDA）、AMD（HIP）、Intel Arc（oneAPI）。請先把顯示卡驅動更新到最新版。

## 執行

1. 解壓縮到路徑只有英文的位置，例如 `C:\odyssey_seg2`。硬碟請留 10 GB 空間。
2. 第 1 段的 `odyssey_troy\assets` 若還在，把整個 `assets` 資料夾複製到這裡（和 `film` 並排），就只需下載一張新的天空圖。沒有也可以，會自動下載約 100 MB。
3. 在這個資料夾開啟 PowerShell。Blender 若不在預設位置，請改掉第一段路徑。

先跑草稿（960×540、有雜訊，用來確認顯示卡有用到）：

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --factory-startup --python film\run.py -- 2 --preview
```

算圖一開始會印出用了哪個裝置：

| 看到這行 | 意思 |
|---|---|
| `graphics card: …` | 顯示卡正在算，正常 |
| `the driver is too old …` | 更新顯示卡驅動後再試 |
| `NO GRAPHICS CARD FOUND …` | 找不到能用的顯示卡，改用 CPU 算（較慢） |

再跑正式版（1920×1080）：

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --factory-startup --python film\run.py -- 2
```

最後一行出現 `DONE in …` 就是完成。

| 成品 | 位置 |
|---|---|
| 正式版 | `film\work\seg2\seg2.mp4` |
| 草稿 | `film\work\seg2\seg2_preview.mp4` |
| 完整紀錄 | `film\work\seg2\log.txt` |

## 說明

- **可以隨時中斷**：按 Ctrl+C 會停止。再下同一個指令就會接續，已完成的格不會重算。
- **時間**：畫面會持續顯示剩餘時間。筆電請插電，不要闔上螢幕；過程中 Windows 不會自動睡眠。
- **顯示卡中途失敗**（例如記憶體不足）：關掉遊戲、瀏覽器等程式，再下同一個指令。還是不行，就在指令最後加上 `--device cpu` 改用 CPU，已完成的格會保留。
- **不要刪** `film\work\seg2` 裡原有的檔案：`vol`、`sparks`、`score.wav`、`bridge.png` 是雲端預先算好的。
- **成品請保留** `film\work\seg2\final` 資料夾（240 張 PNG），之後串接全片會用到。
- **出錯時**：畫面會印出 `FAILED` 和最後幾行訊息。請把那一段，或整個 `log.txt`，貼給 Claude。
