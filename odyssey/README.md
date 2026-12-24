# 奧德賽 — 特洛伊開場（10 秒測試鏡頭）

一鏡到底：夜裡從高空俯瞰焚城，木馬倒下，鏡頭越過城牆與沙灘，追上駛向暴風海面的 12 艘船。
1920×1080、24 fps、240 格，全程以 CPU 算圖。

## 分工

| 語言／工具 | 檔案 | 內容 |
|---|---|---|
| Python | `layout.py` | 攝影機、地形、船隊、火點、閃電時間；所有算圖器共用這一份 |
| Python（numpy） | `ocean.py` | FFT 海浪、船尾波、泡沫 |
| C++17 | `cpp/fire.cpp` | 3D 火焰與濃煙流體模擬 |
| C++17 | `cpp/volume.cpp` | 火、煙、塵土的體積光線步進 |
| Blender 5.3 | `blender/geo.py`、`blender/scene.py` | 程序化建模、材質、燈光、Cycles 算圖 |
| Three.js | `threejs/` | 餘燼與火星圖層（headless Chromium） |
| Python | `post/compose.py` | 合成、暴風雲與閃電、動態模糊、光暈、調色（只用 numpy 和 OpenImageIO） |
| Python | `post/score.py` | 合成配樂與音效 |
| Blender 5.3 | `post/encode.py` | 輸出 H.264 MP4 |
| Python | `run.py` | 在任何裝有官方 Blender 的電腦上，一個指令完成全片 |

## 重新產生

分成兩段，因為第二段只需要官方版 Blender，可以在不能執行未簽章程式的電腦上跑。

**第一段：預算與打包**（Linux，需要 g++、node + Playwright Chromium、ffmpeg；4 核心約 1 小時）

```bash
pip install -r requirements.txt
./make.sh /path/to/blender ../work ../assets ../kit
```

**第二段：完成影片**（在 `kit` 資料夾裡，可中斷續跑）

```bash
blender --background --factory-startup --python run.py                 # 1920x1080
blender --background --factory-startup --python run.py -- --preview    # 960x540 草稿
```

Windows 的操作步驟見 `KIT_README.md`。要改運鏡就編輯 `layout.py` 的 `KEYS`，然後兩段都要重跑。

## 素材

貼圖與天空 HDRI 來自 [Poly Haven](https://polyhaven.com)，授權為 CC0。模型、模擬、配樂都由本專案的程式產生。
