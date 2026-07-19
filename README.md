# Video Synopsis

Pipeline tạo **video synopsis** từ camera giám sát cố định: nén timeline bằng cách xếp chồng các quỹ đạo người (person tubes) lên một background sạch, giảm thời gian xem mà vẫn giữ hoạt động chính.

## Pipeline tổng quát

```text
Video gốc
  → Detection (YOLOv12)
  → Tracking (DeepSORT)
  → Tube generation + ranking
  → Temporal rearrangement (soft collision + local search)
  → Background extraction (temporal median)
  → Foreground extraction + render synopsis MP4
```

| Stage | Việc làm | Output chính |
|------|----------|--------------|
| 1a | Phát hiện người | `outputs/detections/<name>_yolov12_person_detections.csv` |
| 1b | Theo dõi ID | `outputs/tracks/<name>_deepsort_person_tracks.csv` |
| 2 | Tạo & xếp hạng tube | `outputs/tubes/<name>_person_tubes.json` |
| 3 | Xếp lịch thời gian (nén) | `outputs/synopsis/<name>_tube_schedule.json` |
| 4 | Background sạch | `outputs/backgrounds/<name>_background.png` |
| 5 | Render synopsis | `outputs/synopsis/<name>_synopsis.mp4` |
| 6 | (Tuỳ chọn) Visualize tracking | `outputs/visualizations/...` |

## Cấu trúc thư mục

```text
VideoSynopsis/
├── videos/               # Video đầu vào (vd: Vid1.mp4) + annotation .txt
├── src/
│   ├── run_pipeline.py              # Entry point chính
│   ├── detect_person_yolov12.py
│   ├── track_person_deepsort.py
│   ├── generate_tubes.py
│   ├── temporal_rearrangement.py
│   ├── background_extraction.py
│   ├── foreground_extraction.py
│   ├── render_synopsis.py
│   ├── visualize_tracks.py
│   └── io_utils.py
├── tests/
├── outputs/              # Kết quả chạy
└── README.md
```

## Yêu cầu môi trường

Khuyến nghị **Python 3.12** (conda env `py312`):

```powershell
conda activate py312
cd D:\VinUni\VSF\VideoSynopsis\VideoSynopsis
```

Dependencies chính:

- `ultralytics` (YOLOv12, model mặc định `yolo12m.pt`)
- `deep-sort-realtime`
- `opencv-python`
- `numpy`
- `pytest` (chỉ khi chạy test)

## Cách chạy

### 1. Chạy full pipeline (từ đầu)

Đặt video tại `videos/Vid1.mp4` rồi:

```powershell
conda activate py312
cd D:\VinUni\VSF\VideoSynopsis\VideoSynopsis

python src/run_pipeline.py `
  --video videos/Vid1.mp4 `
  --output-dir outputs `
  --compression-ratio 0.30
```

### 2. Chạy lại từ tube trở đi (đã có detection + tracking)

```powershell
python src/run_pipeline.py `
  --video videos/Vid1.mp4 `
  --output-dir outputs `
  --skip-detection `
  --skip-tracking `
  --skip-visualization `
  --compression-ratio 0.30
```

### 3. Chỉ background + render (đã có tubes + schedule)

```powershell
python src/run_pipeline.py `
  --video videos/Vid1.mp4 `
  --output-dir outputs `
  --skip-detection `
  --skip-tracking `
  --skip-tube-generation `
  --no-rearrangement `
  --skip-visualization
```

### 4. Chạy từng module riêng

**Temporal rearrangement** (đổi độ nén):

```powershell
python src/temporal_rearrangement.py `
  --tubes-json outputs/tubes/Vid1_person_tubes.json `
  --output outputs/synopsis/Vid1_tube_schedule.json `
  --video-name Vid1 `
  --compression-ratio 0.20
```

**Background:**

```powershell
python src/background_extraction.py `
  --video videos/Vid1.mp4 `
  --tracks outputs/tracks/Vid1_deepsort_person_tracks.csv `
  --output outputs/backgrounds/Vid1_background.png `
  --sample-count 120
```

**Render synopsis:**

```powershell
python src/render_synopsis.py `
  --video videos/Vid1.mp4 `
  --tubes-json outputs/tubes/Vid1_person_tubes.json `
  --schedule-json outputs/synopsis/Vid1_tube_schedule.json `
  --background outputs/backgrounds/Vid1_background.png `
  --output outputs/synopsis/Vid1_synopsis.mp4 `
  --summary outputs/synopsis/Vid1_render_summary.json
```

## Tham số quan trọng

### `--compression-ratio` (mặc định `0.30`)

Mục tiêu độ dài synopsis so với **activity span** (khoảng frame có người), không phải toàn file video:

```text
target_synopsis_frames ≈ activity_frames × compression_ratio
```

- `0.20` → mục tiêu ~20% activity span (ngắn hơn)
- `0.30` → mặc định
- `0.50` → dài hơn

Độ dài thực tế (`actual_compression_ratio` trong schedule JSON) có thể lớn hơn mục tiêu vì thuật toán tránh collision và cân bằng các cost khác.

**Lưu ý:** Đổi `compression-ratio` phải chạy lại **temporal rearrangement**, rồi mới **render** lại. Background không phụ thuộc tham số này.

### Một số flag khác

| Flag | Ý nghĩa |
|------|---------|
| `--skip-detection` | Dùng detection CSV có sẵn |
| `--skip-tracking` | Dùng track CSV có sẵn |
| `--skip-tube-generation` | Dùng `person_tubes.json` có sẵn |
| `--no-rearrangement` | Không chạy lại ranking lịch; cần schedule sẵn nếu vẫn render |
| `--skip-synopsis-render` | Bỏ Stage 4–5 |
| `--skip-visualization` | Bỏ video debug tracking |
| `--search-radius` | Phạm vi tìm vị trí đặt tube (mặc định 200) |
| `--background-sample-count` | Số frame mẫu cho background (mặc định 120) |

## Output mong đợi

```text
outputs/
├── detections/
├── tracks/
├── tubes/
│   ├── <name>_person_tubes.json
│   └── <name>_person_tubes.txt
├── backgrounds/
│   └── <name>_background.png
├── synopsis/
│   ├── <name>_tube_schedule.json
│   ├── <name>_synopsis.mp4
│   └── <name>_render_summary.json
├── visualizations/
└── logs/
    └── <name>_pipeline_log.json
```

Video synopsis cuối cùng: `outputs/synopsis/<name>_synopsis.mp4`.

## Chạy test

```powershell
conda activate py312
cd D:\VinUni\VSF\VideoSynopsis\VideoSynopsis
python -m pytest tests/ -v
```

## Ghi chú

- Camera nên **cố định**; background dùng temporal median + loại vùng có người theo track.
- Foreground baseline: background difference trong bbox (không dùng instance segmentation).
- Temporal rearrangement với nhiều tube có thể chạy lâu; terminal có log tiến độ.
- Render synopsis với video dài / nhiều tube tốn RAM vì cache patch trong bộ nhớ.
