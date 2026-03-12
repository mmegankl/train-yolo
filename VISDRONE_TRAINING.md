# VisDrone -> YOLO11n (Person-Only) Training

This setup trains `yolo11n.pt` on VisDrone with only:
- class `0` (`pedestrian`)
- class `1` (`people`)

Both are merged into one class (`person`) using `single_cls=True`.

## 1) Environment

From repo root:

```powershell
python -m pip install -U pip
python -m pip install ultralytics onnx onnxruntime
```

## 2) Start training on CPU

```powershell
python yoloTest/train_visdrone_person.py
```

Quick smoke test (recommended before long run):

```powershell
python yoloTest/train_visdrone_person.py --epochs 1 --batch 4
```

Notes:
- First run auto-downloads VisDrone and converts labels via Ultralytics `VisDrone.yaml`.
- Output run folder:
  - `runs/visdrone/yolo11n_person_cpu/`
- Best checkpoint:
  - `runs/visdrone/yolo11n_person_cpu/weights/best.pt`

## 3) Export to ONNX

```powershell
python yoloTest/export_visdrone_person_onnx.py
```

Or export from a specific run:

```powershell
python yoloTest/export_visdrone_person_onnx.py --weights runs/visdrone/yolo11n_person_cpu/weights/best.pt --imgsz 640
```

The ONNX file is created next to `best.pt` (typically `best.onnx`).

## 4) Use in your inference code

In your scripts, point model path to the exported file (or `best.pt` if staying in PyTorch):

- `MODEL_PATH = "runs/visdrone/yolo11n_person_cpu/weights/best.onnx"` (ONNX)
- `FILTER_CLASS_ID = 0` (single merged person class)

## 5) Push model artifacts

Recommended files to keep in repo (or release assets):
- `runs/visdrone/yolo11n_person_cpu/weights/best.pt`
- `runs/visdrone/yolo11n_person_cpu/weights/best.onnx`
- this runbook and training script for reproducibility.
