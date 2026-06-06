# Converting a model to NBG for the Vivante NPU (ACUITY toolkit)

How `ed955_int16_0x1000003b.nb` was produced from `model_source/ed955.onnx`,
and how to redo it for any YOLO-NAS / YOLOv8-style model.

The on-device runtime cannot train or compile. Conversion happens on an **x86
Linux + Docker** host using Allwinner's ACUITY toolkit Docker image.

---

## 1. Get the toolkit (gated)

Image: **`ubuntu-npu:v1.8.11`** (ACUITY 6.21.16, VivanteIDE 5.8.2).
From the Allwinner netdisk (T527/A733 NPU SDK), file
`docker_images_v1.8.x.zip` → inside `awnpu_cp38_docker-v1.8.11-*.zip` →
`ubuntu-npu_v1.8.11.tar.zip`.

```bash
unzip ...zip ; unzip ubuntu-npu_v1.8.11.tar.zip
sudo docker load -i ubuntu-npu_v1.8.11.tar     # → image ubuntu-npu:v1.8.11
```

Inside the image, `~/.bashrc` already sets:
```
ACUITY_PATH=/root/acuity-toolkit-whl-6.21.16/bin
VIV_SDK=/root/Vivante_IDE/VivanteIDE5.8.2/cmdtools
alias pegasus='python3 /root/acuity-toolkit-whl-6.21.16/bin/pegasus.py'
```
> Call `pegasus` **directly** with explicit paths. The model-zoo wrapper `.sh`
> scripts do `pushd $NAME` and have brittle path logic — avoid them.

Run with your workdir mounted:
```bash
sudo docker run --ipc=host -itd -v $PWD:/workspace --name awnpu ubuntu-npu:v1.8.11 /bin/bash
```

---

## 2. Trim the model to its 6 raw heads

The NPU compiler can't handle NMS/TopK/dynamic shapes, and quantizing the DFL
decode loses accuracy. Cut the graph to the 6 raw conv heads; decode on CPU.

For **ed955** (YOLO-NAS), the full `ed955.onnx` has the preprocessing
(`Cast → Gather[2,1,0] RGB→BGR → Mul 1/255`) and post-processing baked in.
Cut **after** preprocessing so the NPU input is the normalized BGR tensor and
ACUITY adds an `IMAGE_RGB` hardware preproc node:

```python
import onnx
from onnx.utils import extract_model
heads = [
 "/model/heads/head1/reg_pred/Conv_output_0", "/model/heads/head1/cls_pred/Conv_output_0",
 "/model/heads/head2/reg_pred/Conv_output_0", "/model/heads/head2/cls_pred/Conv_output_0",
 "/model/heads/head3/reg_pred/Conv_output_0", "/model/heads/head3/cls_pred/Conv_output_0",
]
extract_model("ed955.onnx", "ed955_6.onnx",
              ["/pre_process/pre_process.2/Mul_output_0"], heads)
```
Head shapes: reg `[1,68,s,s]` (= 4×17, **reg_max 17**), cls `[1,41,s,s]`;
s = 40/20/10 (strides 8/16/32), 2100 anchors total.

(For YOLOv8 the equivalent heads are `/model.22/cv2.{0,1,2}/...Conv_output_0`
(box, 64ch=4×16) and `/model.22/cv3.{0,1,2}/...Conv_output_0` (class, 80ch).)

---

## 3. Import → quantize → export (pegasus)

From the convert dir (containing `ed955_6.onnx` + a `calib/` folder of ~100–160
representative camera JPGs + `calib/dataset.txt` listing **bare filenames**):

```bash
PEG="python3 $ACUITY_PATH/pegasus.py"

# 1) import ONNX
$PEG import onnx --model ed955_6.onnx --output-model ed955_6.json --output-data ed955_6.data
# 2) generate meta files
$PEG generate inputmeta      --model ed955_6.json --separated-database --input-meta-output ed955_6_inputmeta.yml
$PEG generate postprocess-file --model ed955_6.json --postprocess-file-output ed955_6_postprocess_file.yml
# 3) set preprocessing in inputmeta (see config_yml.py below)
python3 config_yml.py ed955_6
# 4) quantize — INT16 (recommended; uint8 loses too much on real scenes)
$PEG quantize --model ed955_6.json --model-data ed955_6.data --device CPU \
     --with-input-meta ed955_6_inputmeta.yml --iterations 100 --rebuild \
     --model-quantize ed955_6_int16.quantize --quantizer dynamic_fixed_point --qtype int16
# 5) export NBG for the A733 chip (optimize ID 0x1000003B)
$PEG export ovxlib --pack-nbg-unify \
     --optimize VIP9000NANODI_PLUS_PID0X1000003B --viv-sdk $VIV_SDK \
     --model ed955_6.json --model-data ed955_6.data --dtype quantized \
     --model-quantize ed955_6_int16.quantize --target-ide-project linux64 \
     --with-input-meta ed955_6_inputmeta.yml --postprocess-file ed955_6_postprocess_file.yml \
     --output-path ./wksp/ed955_6
# NBG lands at:  ./wksp_nbg_unify/network_binary.nb   → rename to *_int16_a733.nb
```

`config_yml.py` preprocessing (ed955, since its backbone wants BGR/255 and we
fed RGB): `MEAN=[0,0,0]`, `SCALE=[0.0039216,…]` (=1/255), `REVERSE_CHANNEL=True`
(RGB→BGR), `ADD_PREPROC_NODE=True`, `PREPROC_TYPE="IMAGE_RGB"`,
`ADD_POSTPROC_NODE=True` (dequantize outputs to float32),
`DATASET='calib/dataset.txt'`.

`--optimize` platform map: `t527/mr527` → `..._PID0X10000016`;
`a733/t536/t736/mr536` → `VIP9000NANODI_PLUS_PID0X1000003B` (this board).

---

## 4. Validate BEFORE trusting it

uint8 vs int16 and the CHW output bug (README §3.1) mean you MUST verify.

- **Quantization accuracy:** run `pegasus inference … --dtype quantized
  --model-quantize ed955_6_int16.quantize` on a *held-out* real frame (via a
  single-frame inputmeta), decode the 6 `.tensor` outputs (reg_max=17, strides
  8/16/32, sigmoid on cls, DFL on reg), compare to the float ONNX. Expect
  near-float scores for int16.
- **On-device sanity:** load the NBG with VIPLite and feed a uniform image; the
  NPU outputs must match `pegasus inference` only when read as **CHW** (see
  README §3.1). This is what proves the runtime path is correct.

Decode reference (matches `files/vivante.py`):
```
per scale s: reg[s*s,68]→reshape(4,17)→softmax→Σ·arange(17)=l,t,r,b (×stride)
             cls[s*s,41]→sigmoid→argmax ; center=(gx+.5,gy+.5)·stride
box = (cx-l, cy-t, cx+r, cy+b)  ; then CPU NMS
```

---

## 5. Deploy

Copy the NBG + labelmap to the board, point `model.path` at it, ensure
`files/vivante.py` (with the CHW fix) and `npu_libs/*.so` are mounted, and
`docker compose up -d --force-recreate`. See `README.md` §5 / `setup_board.sh`.
