# 奧德賽 — 特洛伊開場（10 秒測試鏡頭）

一鏡到底：夜裡從高空俯瞰焚城，木馬倒下，鏡頭越過城牆與沙灘，追上駛向暴風海面的 12 艘船。
1920×1080、24 fps、240 格，全程以 CPU 算圖。

## 分工

| 語言／工具 | 檔案 | 內容 |
|---|---|---|
| Python | `layout.py` | 攝影機、地形、船隊、火點、閃電時間；所有算圖器共用這一份 |
| C++17 | `cpp/ocean.cpp` | FFT 海浪、船尾波、泡沫 |
| C++17 | `cpp/fire.cpp` | 3D 火焰與濃煙流體模擬 |
| C++17 | `cpp/volume.cpp` | 火、煙、塵土的體積光線步進 |
| Blender 5.3（`bpy`） | `blender/geo.py`、`blender/scene.py` | 程序化建模、材質、燈光、Cycles 算圖 |
| Three.js | `threejs/` | 餘燼與火星圖層（headless Chromium） |
| Python | `post/compose.py` | 合成、暴風雲與閃電、動態模糊、光暈、調色 |
| Python | `post/score.py` | 合成配樂與音效 |

## 重新產生

```bash
pip install -r requirements.txt      # Python 3.13
./make.sh ../work ../assets          # 還需要 g++、node + Playwright Chromium、ffmpeg
```

4 核心 CPU 約需 3 小時。Blender 算圖可中斷續跑；改了場景後，請先移走 `work/beauty`。
要改運鏡就編輯 `layout.py` 的 `KEYS`。

## 在自己的電腦試算

`local_test.py` 用 CPU 算三格（40、66、210），並和雲端機器比較速度。它需要一格海洋模擬資料 `testdata/`；這份資料不在 repo 裡，另外打包提供。

## 素材

貼圖與天空 HDRI 來自 [Poly Haven](https://polyhaven.com)，授權為 CC0。模型、模擬、配樂都由本專案的程式產生。
