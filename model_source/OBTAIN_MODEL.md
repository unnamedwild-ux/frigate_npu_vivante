# The detection model — how to obtain / build

The model used in this project (**ed955**) is a **Frigate+** model. The original
`ed955.onnx` and the converted `ed955_int16_0x1000003b.nb` are **NOT included**
here — a Frigate+ model is licensed to your account and is **not for public
redistribution**, and quantizing/compiling it to NBG is a derivative of those
same weights, so the converted `.nb` is not redistributable either.

> Using such a model on **your own** board/Frigate is fine. Publishing it (in
> any form, including the converted NBG) is not. Check the Frigate+ terms.
> (This is not legal advice.)

So this repo ships only the **method**, not the model. Pick one:

## Option A — use your own Frigate+ model
1. In the Frigate+ UI, train/select your model and download the **ONNX** export.
2. Convert it to an NBG with `../CONVERSION.md` (trim to the 6 heads → quantize
   int16 → export for platform `a733` / `VIP9000NANODI_PLUS_PID0X1000003B`).
3. Put the resulting `*.nb` in `/config/models/` on the board and point
   `model.path` at it. Make a matching `ed955_labels.txt` (one class per line,
   in class-index order — see `../files/ed955_labels.txt` for the format).

## Option B — use a public, redistributable model
Train/convert a non-Frigate+ model instead (fully publishable):
- **YOLO-NAS** (Deci/SuperGradients) or **YOLOv8** (Ultralytics) → ONNX.
- Or start from a definition in the VeriSilicon ACUITY model zoo:
  https://github.com/VeriSilicon/acuity-models
- Then follow `../CONVERSION.md`. The plugin auto-detects the head type
  (`v8split` for YOLOv8/v9/YOLO-NAS DFL heads; `reg_max` is auto-detected).

## Reference build (for your own verification only)
The setup this repo documents used:
- `ed955.onnx`  — Frigate+ YOLO-NAS, 320×320, 41 classes
  (sha256 `209e02c591e8a2502e6760515f71960d0b027bbd4f51e9a795a35de5d31fccf2`)
- `ed955_int16_0x1000003b.nb` — int16 NBG for a733
  (sha256 `430757fbfae19a163e39aa6c26f1246aaf1e1147ab8cb07792e1d87fe22fb3a2`)
