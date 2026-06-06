# Frigate on the Vivante (VIP9000) NPU — Radxa Cubie A7A

End-to-end notes + files for running **Frigate** object detection on the
**Allwinner A733 / Vivante VIP9000 NPU** via a custom detector plugin and an
ACUITY-compiled NBG model.

This package documents a *working* setup, including the non-obvious bugs that
cost the most time (NFS kernel module, and the **CHW vs HWC output-layout bug**
that made every model misclassify until fixed).

---

## 1. Hardware / OS / Kernel

| Item            | Value |
|-----------------|-------|
| Board           | Radxa Cubie A7A (`radxa-cubie-a7a`, family `sun60iw2`) |
| SoC             | Allwinner **A733**, 8× aarch64, ~11 GB RAM |
| NPU             | Vivante **VIP9000NANODI_PLUS**, chip/optimize ID **`0x1000003B`** |
| NPU device node | `/dev/vipcore` (major 199) |
| NPU kernel drv  | Allwinner custom `npu` driver, built into the vendor kernel (NOT galcore). Sets NPU clocks pclk/mclk to ~1.008 GHz on use. |
| NPU userspace   | **VIPLite 2.0.3.2-AW-2024-08-30** (`libNBGlinker.so`, `libVIPhal.so`) |
| OS              | **Armbian 26.5.1 trixie** (Debian 13), branch `vendor` |
| Kernel          | **`6.6.98-vendor-sun60iw2`** (SMP PREEMPT, aarch64) |
| Frigate         | `ghcr.io/blakeblackshear/frigate:stable` (0.17.x), Docker |
| SSH             | `radxa@<board-ip>` (default pw `radxa`), sudo pw `radxa` |

> The NPU is an **inference-only** accelerator. You **cannot train on it**.
> Train on a PC/GPU → export ONNX → quantize+compile to NBG → run on the NPU.

---

## 2. How it works (architecture)

```
 RTSP cam ─► Frigate (Docker) ─► detect frame (320×320 uint8 RGB, NHWC)
                                      │
                                      ▼
                       frigate/detectors/plugins/vivante.py   (custom plugin)
                                      │  ctypes → libNBGlinker.so (VIPLite 2.0)
                                      ▼
                             /dev/vipcore  (VIP9000 NPU)
                                      │  runs the NBG (network_binary.nb)
                                      ▼
                       6 raw head tensors (CHW!) ─► DFL decode + NMS on CPU
                                      ▼
                          [class, score, box] back to Frigate
```

- The model is **trimmed to its 6 raw conv heads** (3 scales × {box-DFL, class}).
  The DFL/box decode + NMS run on CPU in the plugin, because 8-bit/16-bit
  quantizing the post-processing (NMS/TopK/argmax) loses accuracy / is
  unsupported by the NPU compiler.
- The model used here is **ed955** — a Frigate+ **YOLO-NAS** model, 320×320,
  RGB, 41 custom classes (person, car, dog, deer, delivery couriers, …).
  reg head = 68ch = 4×17 (**reg_max = 17**, not 16 like YOLOv8), cls head = 41.

---

## 3. ⚠️ The two bugs that will bite you

### 3.1 NPU output is **CHW**, not HWC  (THE critical one)
`vip_query_output` reports each head's dims as `[H, W, C, 1]`, but the NPU
actually writes the buffer in **CHW (channel-major)** memory order. If you read
it as `[H,W,C]`, classes and boxes get scrambled across grid cells → objects are
detected but **mislabeled** (e.g. a car comes out as `person`/`boat` with a
full-frame box, high confidence). This affects *every* model, not just ed955.

**Proof / how it was found:** feed a uniform gray (128) image to both the NPU
and the ACUITY CPU simulation (`pegasus inference`); the outputs only match when
the NPU buffer is reshaped as `[C,H,W]` — cosine **1.0000** (vs 0.54 as HWC).
On a real car frame: NHWC-RGB in + CHW decode → **car 0.96** (= float 0.97).

**Fix** (already applied in `files/vivante.py`, `_to_hwc`):
```python
arr = raw.reshape(ch, s, s)      # CHW memory layout  ← correct
arr = np.moveaxis(arr, 0, -1)    # → (H, W, C) for decoding
# NOT: raw.reshape([H, W, C])    ← wrong, scrambles output
```
Input stays **NHWC uint8 RGB** (that part was always correct).

> The plugin's YOLOv5 (`_decode_level`) and anchor-free (`_decode_anchor_free`)
> paths still assume HWC; they'd need the same CHW fix if ever used. ed955 uses
> the `v8split` path, which is fixed.

### 3.2 NFS recordings (optional) need a kernel module + boot ordering
The vendor kernel `6.6.98-vendor-sun60iw2` ships **without an NFS client**
(`# CONFIG_NFS_FS is not set`). If you store recordings on NFS:
- Build the `nfs/nfsv3/nfsv4` modules out-of-tree against the installed headers
  (`/usr/src/linux-headers-6.6.98-vendor-sun60iw2`) from vanilla 6.6.98 `fs/nfs`
  sources — `make -C $H M=$H/fs/nfs modules` (NOT `make modules_prepare`, which
  loops). Keep the `-vendor-sun60iw2` localversion so `vermagic` matches.
- fstab: `_netdev,nofail,vers=4` (NOT `x-systemd.automount`).
- Docker drop-in `/etc/systemd/system/docker.service.d/wait-nfs.conf` with
  `After=mnt-video.mount` so dockerd starts after the NFS mount.
- After a camera rename, also clear stale segments in `/tmp/frigate_cache`.

This is optional — local-disk recordings work without any of it.

---

## 4. Files in this package

```
frigate_npu_vivante/
├── README.md                       ← this file
├── CONVERSION.md                   ← how to build the NBG from ONNX (ACUITY)
├── PUBLISHING.md                   ← licensing + secrets (read before pushing)
├── LICENSE                         ← MIT (code/docs only)
├── setup_board.sh                  ← installs onto the board
├── files/
│   ├── vivante.py                  ← the detector plugin (with the CHW fix)
│   ├── ed955_labels.txt            ← label-map example (one class per line)
│   ├── npu_libs/OBTAIN.md          ← VIPLite libs are NOT shipped — how to get them
│   ├── config.yml.example          ← Frigate config (secrets redacted)
│   └── docker-compose.yml.example  ← Frigate compose with NPU mounts
└── model_source/
    └── OBTAIN_MODEL.md             ← model is NOT shipped — bring your own / convert
```

**Not included (you provide these):**
- **VIPLite libs** (`libNBGlinker.so`, `libVIPhal.so`) — proprietary
  VeriSilicon/Allwinner; ship with the board's `npu-runtime` pkg at `/usr/lib/`.
  See `files/npu_libs/OBTAIN.md`. The container mounts them from `/usr/lib`.
- **The detection model** (`*.nb` / source ONNX) — the reference model is a
  Frigate+ model and is not redistributable. Bring your own / convert one with
  `CONVERSION.md`. See `model_source/OBTAIN_MODEL.md`.

`int16` NBG is recommended over `uint8`: uint8 drops confidence too far on real
scenes (float car 0.80 → uint8 0.50, below Frigate thresholds), while int16 keeps
float-level accuracy (~0.83) at the cost of ~2× size and inference time.

---

## 5. Setup (quick)

On a machine that can SSH to the board:

```bash
./setup_board.sh <board-ip>        # e.g. ./setup_board.sh 192.168.1.50
```

Prerequisites on the board: the `npu-runtime` package (libs in `/usr/lib`, see
`files/npu_libs/OBTAIN.md`) and your `*.nb` model in `/config/models/` (see
`model_source/OBTAIN_MODEL.md`). Pass the model with `MODEL_NB=...`:

```bash
MODEL_NB=path/to/your_model.nb ./setup_board.sh <board-ip>
```

It copies `vivante.py` + your `.nb` + the label map, sets the detector/model in
`config.yml` (backing up the old one), checks the compose mounts + `/usr/lib`
libs, and recreates Frigate.

### Manual equivalent
```bash
BRD=radxa@<board-ip>
scp files/vivante.py        $BRD:/home/radxa/frigate/vivante.py
scp your_model.nb           $BRD:/home/radxa/frigate/models/
scp files/ed955_labels.txt  $BRD:/home/radxa/frigate/models/   # your label map
# libs are already at /usr/lib on the board (npu-runtime); the compose mounts
# them from there. Edit config.yml + docker-compose.yml per the .example files:
ssh $BRD 'cd /home/radxa/frigate && sudo docker compose up -d --force-recreate'
```

---

## 6. Verify

```bash
# detector loaded?
sudo docker logs frigate 2>&1 | grep "Vivante NPU ready"
#  → Vivante NPU ready (v8split): in=[3,320,320,1] outputs=[[40,40,68,1],...] reg_max=17 box_ch=68 cls_ch=41

# inference speed (should be ~25–60 ms on the NPU):
curl -s http://<board-ip>:5000/api/stats | python3 -c \
  'import sys,json;print(json.load(sys.stdin)["detectors"]["vivante"]["inference_speed"],"ms")'

# correctness: cars must be labeled "car", not "person".
# Check the UI (http://<board-ip>:5000) or recent events:
curl -s "http://<board-ip>:5000/api/events?limit=5"
```

---

## 7. Performance

| Path                         | Inference | Notes |
|------------------------------|-----------|-------|
| NPU, int16 NBG (this setup)  | ~25–60 ms | low CPU; detection on motion |
| CPU, full ed955.onnx (onnx detector, `model_type: yolonas`) | ~350–600 ms | correct but ~5 CPU cores; fallback only |

If you ever fall back to CPU: detector `onnx`, `model.path` = `ed955.onnx`,
`model_type: yolonas`, `input_tensor: nchw`, `input_dtype: int`. Frigate's
yolonas post-process consumes ed955's `flat_predictions [N,7]` output directly.

---

## 8. Troubleshooting

- **Objects detected but mislabeled (car→person, full-frame box):** the CHW
  output bug (§3.1). Make sure `files/vivante.py` is the one in use
  (`grep "CHW memory layout" .../vivante.py`).
- **`failed to prepare mount: No such device` on NFS:** missing NFS kernel
  module (§3.2).
- **Recordings silently land on local disk after reboot:** autofs/docker race —
  use a static `_netdev` mount + docker `After=mnt-video.mount` drop-in, and
  `docker compose up -d --force-recreate` (a plain `docker restart` keeps the
  old bind). Clear stale `/tmp/frigate_cache` segments after renaming cameras.
- **`record.maintainer ERROR: '<camera>'` spam:** leftover cache segments for a
  renamed/removed camera in `/tmp/frigate_cache`; delete them.
- **NPU "runs but wrong" — is it the hardware?** Almost certainly NOT. Verify by
  comparing NPU output to `pegasus inference` on a uniform input (see §3.1). The
  hardware executed correctly in every case here.

---

## 9. References

- ACUITY model zoo (VeriSilicon): https://github.com/VeriSilicon/acuity-models
- Frigate docs (detectors / Frigate+): https://docs.frigate.video
- Allwinner NPU toolkit: `ubuntu-npu:v1.8.11` Docker image (ACUITY 6.21.16),
  from the Allwinner netdisk (see `CONVERSION.md`).
- Radxa model zoo (A733 runtime libs): `https://dl.radxa.com` cubie model-zoo.

## 10. License & publishing

Code and docs are MIT (see `LICENSE`). The bundled VIPLite `.so` libs and the
ed955 (Frigate+) model are third-party and likely **not** redistributable in a
public repo — **read `PUBLISHING.md` before pushing.**

Generated for the Radxa Cubie A7A NPU + Frigate project.
