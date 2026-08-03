"""
Frigate custom detector for Vivante vipcore NPU (Allwinner T527/A733, VIP9000).

Runs YOLOv5 NBG models (compiled by ACUITY toolkit for chip 0x1000003B) on the
NPU via the VIPLite 2.0 driver (libNBGlinker.so / libVIPhal.so).

Measured: ~24 ms / frame @ 640x640 (≈42 FPS) vs ~130 ms on CPU TFLite.

Mount into the Frigate container:
  - /dev/vipcore
  - /usr/lib/libNBGlinker.so, /usr/lib/libVIPhal.so   (A733 build)
  - this file -> /opt/frigate/frigate/detectors/plugins/vivante.py
  - the .nb model -> model.path
"""

import ctypes
import logging
from collections import Counter

import numpy as np
from pydantic import Field
from typing_extensions import Literal

from frigate.detectors.detection_api import DetectionApi
from frigate.detectors.detector_config import BaseDetectorConfig

logger = logging.getLogger(__name__)

DETECTOR_KEY = "vivante"

# ── VIPLite enums (from vip_lite.h) ────────────────────────────────────────────
VIP_SUCCESS = 0
VIP_CREATE_NETWORK_FROM_MEMORY = 2
VIP_BUFFER_PROP_QUANT_FORMAT = 0
VIP_BUFFER_PROP_NUM_OF_DIMENSION = 1
VIP_BUFFER_PROP_SIZES_OF_DIMENSION = 2
VIP_BUFFER_PROP_DATA_FORMAT = 3
VIP_BUFFER_PROP_FIXED_POINT_POS = 4       # DFP shift (from vip_lite.h)
VIP_BUFFER_PROP_TF_SCALE = 5              # affine scale  (vip_float_t)
VIP_BUFFER_PROP_TF_ZERO_POINT = 6         # affine zero-point (vip_uint32_t)

# vip_buffer_format_e (data_format) — the ones we can receive as outputs
VIP_BUFFER_FORMAT_FP32 = 0
VIP_BUFFER_FORMAT_FP16 = 1
VIP_BUFFER_FORMAT_UINT8 = 2
VIP_BUFFER_FORMAT_INT8 = 3
VIP_BUFFER_FORMAT_UINT16 = 4
VIP_BUFFER_FORMAT_INT16 = 5
VIP_BUFFER_FORMAT_INT32 = 8

# vip_buffer_quantize_format_e (quant_format)
VIP_BUFFER_QUANTIZE_NONE = 0
VIP_BUFFER_QUANTIZE_DYNAMIC_FIXED_POINT = 1
VIP_BUFFER_QUANTIZE_TF_ASYMM = 2

# map data_format -> numpy dtype for reading the raw buffer
_FMT_TO_NP = {
    VIP_BUFFER_FORMAT_FP32: np.float32,
    VIP_BUFFER_FORMAT_FP16: np.float16,
    VIP_BUFFER_FORMAT_UINT8: np.uint8,
    VIP_BUFFER_FORMAT_INT8: np.int8,
    VIP_BUFFER_FORMAT_UINT16: np.uint16,
    VIP_BUFFER_FORMAT_INT16: np.int16,
    VIP_BUFFER_FORMAT_INT32: np.int32,
}
VIP_NETWORK_PROP_INPUT_COUNT = 1
VIP_NETWORK_PROP_OUTPUT_COUNT = 2
VIP_BUFFER_OPER_TYPE_FLUSH = 1
VIP_BUFFER_OPER_TYPE_INVALIDATE = 2

# YOLOv5 anchors (pixels) per detection head, strides 8/16/32
YOLOV5_ANCHORS = np.array(
    [
        [[10, 13], [16, 30], [33, 23]],       # stride 8  (80x80)
        [[30, 61], [62, 45], [59, 119]],      # stride 16 (40x40)
        [[116, 90], [156, 198], [373, 326]],  # stride 32 (20x20)
    ],
    dtype=np.float32,
)
YOLOV5_STRIDES = [8, 16, 32]


class _BufferParams(ctypes.Structure):
    _fields_ = [
        ("num_of_dims", ctypes.c_uint32),
        ("sizes", ctypes.c_uint32 * 6),
        ("data_format", ctypes.c_int),
        ("quant_format", ctypes.c_int),
        ("quant_data", ctypes.c_int32 * 2),
        ("memory_type", ctypes.c_uint32),
    ]


class VivanteDetectorConfig(BaseDetectorConfig):
    type: Literal[DETECTOR_KEY]
    device: str = Field(default="/dev/vipcore", title="NPU device")
    library: str = Field(default="/usr/lib/libNBGlinker.so", title="VIPLite library")


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _nms(boxes, scores, iou_thresh=0.45, top_k=20):
    """Plain NMS, returns kept indices."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0 and len(keep) < top_k:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thresh]
    return keep


class VivanteDetector(DetectionApi):
    type_key = DETECTOR_KEY

    def __init__(self, detector_config: VivanteDetectorConfig):
        super().__init__(detector_config)
        self.conf_thresh = 0.4
        self.nms_thresh = 0.45

        self.lib = ctypes.CDLL(detector_config.library)
        self._bind()

        if self.lib.vip_init() != VIP_SUCCESS:
            raise RuntimeError("vip_init() failed")

        with open(detector_config.model.path, "rb") as f:
            nbg = f.read()
        self._nbg_buf = ctypes.create_string_buffer(nbg)

        self.network = ctypes.c_void_p(0)
        r = self.lib.vip_create_network(
            ctypes.cast(self._nbg_buf, ctypes.c_void_p),
            len(nbg),
            VIP_CREATE_NETWORK_FROM_MEMORY,
            ctypes.byref(self.network),
        )
        if r != VIP_SUCCESS or not self.network.value:
            raise RuntimeError(f"vip_create_network failed: {r}")
        if self.lib.vip_prepare_network(self.network) != VIP_SUCCESS:
            raise RuntimeError("vip_prepare_network failed")

        n_in = ctypes.c_uint32(0)
        n_out = ctypes.c_uint32(0)
        self.lib.vip_query_network(self.network, VIP_NETWORK_PROP_INPUT_COUNT, ctypes.byref(n_in))
        self.lib.vip_query_network(self.network, VIP_NETWORK_PROP_OUTPUT_COUNT, ctypes.byref(n_out))
        self.num_outputs = n_out.value

        # input buffer
        self.in_shape, in_fmt, in_q = self._query(self.lib.vip_query_input, 0)
        self.in_buf = self._make_buffer(self.in_shape, in_fmt, in_q)
        self.in_size = int(np.prod(self.in_shape))
        self.lib.vip_set_input(self.network, 0, self.in_buf)

        # output buffers, sorted by grid size so index 0=80x80 ... 2=20x20
        outs = []
        for i in range(self.num_outputs):
            sh, fmt, q = self._query(self.lib.vip_query_output, i)
            buf = self._make_buffer(sh, fmt, q)
            self.lib.vip_set_output(self.network, i, buf)
            grid = sh[0] if sh else 0  # H dimension
            outs.append((grid, i, sh, buf))
        outs.sort(key=lambda t: -t[0])  # largest grid (80) first
        self.outputs = outs

        # Capture the real output dtype + dequant params per output index, read
        # straight from VIPLite (vip_lite.h). NBG outputs here are INT16 with
        # DYNAMIC_FIXED_POINT quant: float = int16 / 2**fixed_point_pos. We read
        # the format and the fixed-point position (or TF scale/zero-point) so the
        # dequant is exact, not assumed.
        self.deq = {}
        for grid, idx, shape, buf in self.outputs:
            self.deq[idx] = self._query_dequant(idx)
        logger.info(
            "Vivante dequant params: "
            + ", ".join(
                f"out[{i}] fmt={d['fmt']} q={d['q']} "
                + (f"fp_pos={d['fp_pos']}" if d["q"] == VIP_BUFFER_QUANTIZE_DYNAMIC_FIXED_POINT
                   else f"scale={d.get('scale')} zp={d.get('zp')}"
                   if d["q"] == VIP_BUFFER_QUANTIZE_TF_ASYMM else "no-quant")
                for i, d in sorted(self.deq.items())
            )
        )

        # Pick decoder by head layout:
        #   3 outputs            -> YOLOv5 anchor-based heads
        #   6 outputs            -> YOLOv8/v9/v11 split head (box-DFL + class), DFL on CPU
        #   1 output [.,84,8400] -> YOLOv8/v9/v11 fused anchor-free head
        self.head = {1: "anchorfree", 3: "yolov5", 6: "v8split"}.get(
            self.num_outputs, "yolov5"
        )
        if self.head == "v8split":
            self._init_v8split()
        logger.info(
            f"Vivante NPU ready ({self.head}): "
            f"in={self.in_shape} outputs={[o[2] for o in self.outputs]}"
            + (f" reg_max={self.reg_max} box_ch={self.reg_ch} "
               f"cls_ch={self.cls_ch}" if self.head == "v8split" else "")
        )

    @staticmethod
    def _head_channel(shape):
        """For a split-head output, return (spatial_size, channel_count).
        Shape is [C, s, s] or [s, s, C] (1-dims dropped); s repeats, C is unique."""
        dims = [d for d in shape if d != 1]
        cnt = Counter(dims)
        s = next(d for d, n in cnt.items() if n >= 2)  # spatial dim (appears twice)
        c = next(d for d in dims if d != s)            # channel dim (appears once)
        return s, c

    def _init_v8split(self):
        # Detect box(DFL) vs class channel counts and reg_max dynamically, so the
        # same plugin serves yolov8/9/11 (box=64=4*16, cls=80) and YOLO-NAS /
        # Frigate+ (box=68=4*17, cls=41), etc. The box(DFL) head has 4*reg_max
        # channels (divisible by 4); the class head has num_classes channels.
        counts = sorted({self._head_channel(o[2])[1] for o in self.outputs})
        div4 = [c for c in counts if c % 4 == 0]
        if len(div4) == 1:
            self.reg_ch = div4[0]
        else:
            # both divisible by 4 (classic v8: 64 vs 80) -> DFL box head is smaller
            self.reg_ch = min(counts)
        self.cls_ch = next(c for c in counts if c != self.reg_ch)
        self.reg_max = self.reg_ch // 4
        self.proj = np.arange(self.reg_max, dtype=np.float32)

    # ── ctypes binding ────────────────────────────────────────────────────────
    def _bind(self):
        L = self.lib
        L.vip_init.restype = ctypes.c_int
        L.vip_init.argtypes = []
        L.vip_destroy.restype = ctypes.c_int
        L.vip_destroy.argtypes = []
        L.vip_create_network.restype = ctypes.c_int
        L.vip_create_network.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
        L.vip_prepare_network.restype = ctypes.c_int
        L.vip_prepare_network.argtypes = [ctypes.c_void_p]
        L.vip_run_network.restype = ctypes.c_int
        L.vip_run_network.argtypes = [ctypes.c_void_p]
        L.vip_query_network.restype = ctypes.c_int
        L.vip_query_network.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        L.vip_query_input.restype = ctypes.c_int
        L.vip_query_input.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p]
        L.vip_query_output.restype = ctypes.c_int
        L.vip_query_output.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p]
        L.vip_create_buffer.restype = ctypes.c_int
        L.vip_create_buffer.argtypes = [ctypes.POINTER(_BufferParams), ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
        L.vip_set_input.restype = ctypes.c_int
        L.vip_set_input.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        L.vip_set_output.restype = ctypes.c_int
        L.vip_set_output.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        L.vip_map_buffer.restype = ctypes.c_void_p
        L.vip_map_buffer.argtypes = [ctypes.c_void_p]
        L.vip_flush_buffer.restype = ctypes.c_int
        L.vip_flush_buffer.argtypes = [ctypes.c_void_p, ctypes.c_int]

    def _query(self, fn, idx):
        ndim = ctypes.c_uint32(0)
        fn(self.network, idx, VIP_BUFFER_PROP_NUM_OF_DIMENSION, ctypes.byref(ndim))
        sizes = (ctypes.c_uint32 * 6)()
        fn(self.network, idx, VIP_BUFFER_PROP_SIZES_OF_DIMENSION, sizes)
        fmt = ctypes.c_int(0)
        fn(self.network, idx, VIP_BUFFER_PROP_DATA_FORMAT, ctypes.byref(fmt))
        q = ctypes.c_int(0)
        fn(self.network, idx, VIP_BUFFER_PROP_QUANT_FORMAT, ctypes.byref(q))
        return list(sizes[: ndim.value]), fmt.value, q.value

    def _query_dequant(self, idx):
        """Read the output's real data format and quantization parameters from
        VIPLite so we can dequantize exactly. Returns a dict with:
          fmt    : vip_buffer_format_e (5 == int16 here)
          q      : vip_buffer_quantize_format_e (1 == dynamic fixed point)
          fp_pos : DFP shift  -> float = int_val / 2**fp_pos      (q==1)
          scale, zp : TF affine -> float = (int_val - zp) * scale (q==2)
        """
        fn = self.lib.vip_query_output
        fmt = ctypes.c_int(0)
        fn(self.network, idx, VIP_BUFFER_PROP_DATA_FORMAT, ctypes.byref(fmt))
        q = ctypes.c_int(0)
        fn(self.network, idx, VIP_BUFFER_PROP_QUANT_FORMAT, ctypes.byref(q))
        d = {"fmt": fmt.value, "q": q.value}
        if q.value == VIP_BUFFER_QUANTIZE_DYNAMIC_FIXED_POINT:
            fp = ctypes.c_int32(0)
            fn(self.network, idx, VIP_BUFFER_PROP_FIXED_POINT_POS, ctypes.byref(fp))
            d["fp_pos"] = int(fp.value)
        elif q.value == VIP_BUFFER_QUANTIZE_TF_ASYMM:
            sc = ctypes.c_float(0.0)
            zp = ctypes.c_uint32(0)
            fn(self.network, idx, VIP_BUFFER_PROP_TF_SCALE, ctypes.byref(sc))
            fn(self.network, idx, VIP_BUFFER_PROP_TF_ZERO_POINT, ctypes.byref(zp))
            d["scale"] = float(sc.value)
            d["zp"] = int(zp.value)
        return d

    def _read_output(self, ptr, shape, idx):
        """Read one NPU output buffer and return it as float32, honoring the
        real dtype + quantization reported by VIPLite. This replaces the old
        unconditional c_float read (which was interpreting int16 bytes as
        float, producing 1e38/NaN garbage)."""
        n = int(np.prod(shape))
        d = self.deq.get(idx, {"fmt": VIP_BUFFER_FORMAT_FP32, "q": VIP_BUFFER_QUANTIZE_NONE})
        np_dtype = _FMT_TO_NP.get(d["fmt"], np.float32)
        ctype = np.ctypeslib.as_ctypes_type(np_dtype)
        raw = np.ctypeslib.as_array((ctype * n).from_address(ptr)).astype(np.float32)
        qf = d["q"]
        if qf == VIP_BUFFER_QUANTIZE_DYNAMIC_FIXED_POINT:
            fp = d.get("fp_pos", 0)
            raw = raw / float(1 << fp) if fp >= 0 else raw * float(1 << (-fp))
        elif qf == VIP_BUFFER_QUANTIZE_TF_ASYMM:
            raw = (raw - d.get("zp", 0)) * d.get("scale", 1.0)
        return raw

    def _make_buffer(self, shape, data_fmt, quant_fmt):
        p = _BufferParams()
        p.num_of_dims = len(shape)
        for i, s in enumerate(shape):
            p.sizes[i] = s
        p.data_format = data_fmt
        p.quant_format = quant_fmt
        p.memory_type = 0
        b = ctypes.c_void_p(0)
        if self.lib.vip_create_buffer(ctypes.byref(p), ctypes.sizeof(p), ctypes.byref(b)) != VIP_SUCCESS:
            raise RuntimeError("vip_create_buffer failed")
        return b

    # ── inference ─────────────────────────────────────────────────────────────
    def detect_raw(self, tensor_input: np.ndarray):
        # tensor_input: (1, H, W, 3) uint8, NHWC
        flat = np.ascontiguousarray(tensor_input, dtype=np.uint8).reshape(-1)
        ptr = self.lib.vip_map_buffer(self.in_buf)
        ctypes.memmove(ptr, flat.ctypes.data, min(flat.nbytes, self.in_size))
        self.lib.vip_flush_buffer(self.in_buf, VIP_BUFFER_OPER_TYPE_FLUSH)

        if self.lib.vip_run_network(self.network) != VIP_SUCCESS:
            return np.zeros((20, 6), np.float32)

        # read every output buffer back to host
        raws = []
        for grid, idx, shape, buf in self.outputs:
            ptr = self.lib.vip_map_buffer(buf)
            self.lib.vip_flush_buffer(buf, VIP_BUFFER_OPER_TYPE_INVALIDATE)
            raw = self._read_output(ptr, shape, idx)
            raws.append((raw, shape))

        boxes, scores, classes = [], [], []
        if self.head == "v8split":
            self._decode_v8_split(raws, boxes, scores, classes)
        elif self.head == "anchorfree":
            self._decode_anchor_free(raws[0][0], raws[0][1], boxes, scores, classes)
        else:
            for level, (raw, shape) in enumerate(raws):
                self._decode_level(raw, shape, level, boxes, scores, classes)

        det = np.zeros((20, 6), np.float32)
        if not boxes:
            return det
        boxes = np.array(boxes, np.float32)
        scores = np.array(scores, np.float32)
        classes = np.array(classes, np.float32)
        keep = _nms(boxes, scores, self.nms_thresh, top_k=20)
        i = 0
        for k in keep:
            x1, y1, x2, y2 = boxes[k]
            # clamp to frame and normalize to [0, 1]
            x1 = min(max(x1 / self.width, 0.0), 1.0)
            y1 = min(max(y1 / self.height, 0.0), 1.0)
            x2 = min(max(x2 / self.width, 0.0), 1.0)
            y2 = min(max(y2 / self.height, 0.0), 1.0)
            # drop degenerate boxes (zero/near-zero w/h) — they make the
            # norfair tracker divide by zero and crash the camera process
            if x2 - x1 < 1e-3 or y2 - y1 < 1e-3:
                continue
            det[i] = [classes[k], scores[k], y1, x1, y2, x2]
            i += 1
            if i == 20:
                break
        return det

    @staticmethod
    def _to_hwc(raw, shape, ch):
        """Normalize a NPU output to (s*s, ch) with row index = gy*s + gx.

        The Vivante NPU writes each head tensor in CHW (channel-major) memory
        order, even though vip_query reports the dims as [H, W, C, 1]. We must
        reshape the flat buffer as [C, H, W] and move the channel axis last;
        reshaping as the reported [H, W, C] scrambles classes/boxes across
        spatial cells (symptom: cars detected as 'person'/'boat', full-frame
        boxes). Verified against the ACUITY CPU simulation (cosine 1.0)."""
        dims = [d for d in shape if d != 1]
        s = next(d for d in dims if d != ch)     # spatial size (H == W)
        arr = raw.reshape(ch, s, s)              # CHW memory layout
        arr = np.moveaxis(arr, 0, -1)            # -> (H, W, C)
        return arr.reshape(s * s, ch), s

    def _decode_v8_split(self, raws, boxes, scores, classes):
        # Split head: per scale a box-DFL output [.,4*reg_max,s,s] and a class
        # output [.,num_classes,s,s]. The DFL + box decode is done here on CPU
        # (it loses too much accuracy when 8-bit quantized, hence the trim).
        # reg_max / channel counts are auto-detected (see _init_v8split): 16 for
        # yolov8/9, 17 for YOLO-NAS / Frigate+ models.
        boxo, clso = {}, {}
        for raw, shape in raws:
            _, c = self._head_channel(shape)
            hwc, s = self._to_hwc(raw, shape, c)
            (boxo if c == self.reg_ch else clso)[s] = hwc

        proj = self.proj
        for s, cls in clso.items():
            if s not in boxo:
                continue
            stride = self.width / s
            csig = 1.0 / (1.0 + np.exp(-cls))
            cls_id = np.argmax(csig, axis=1)
            cls_score = csig[np.arange(csig.shape[0]), cls_id]
            idx = np.where(cls_score > self.conf_thresh)[0]
            if idx.size == 0:
                continue

            box = boxo[s][idx].reshape(-1, 4, self.reg_max)
            box = box - box.max(axis=2, keepdims=True)
            e = np.exp(box)
            dist = ((e / e.sum(axis=2, keepdims=True)) * proj).sum(axis=2)  # l,t,r,b

            gx = (idx % s).astype(np.float32) + 0.5
            gy = (idx // s).astype(np.float32) + 0.5
            l, t, r, b = dist[:, 0], dist[:, 1], dist[:, 2], dist[:, 3]
            x1 = (gx - l) * stride
            y1 = (gy - t) * stride
            x2 = (gx + r) * stride
            y2 = (gy + b) * stride
            cs, ci = cls_score[idx], cls_id[idx]
            for i in range(idx.size):
                boxes.append([x1[i], y1[i], x2[i], y2[i]])
                scores.append(float(cs[i]))
                classes.append(int(ci[i]))

    def _decode_anchor_free(self, raw, shape, boxes, scores, classes):
        # YOLOv8/v9/v11 head: output [1, 84, 8400] (4 box + 80 classes).
        # Boxes are already decoded to input-pixel xywh-center and class
        # scores already sigmoided inside the graph, so no anchors/sigmoid here.
        dims = [d for d in shape if d != 1] or shape
        if dims[0] < dims[1]:           # (84, 8400) -> (8400, 84)
            arr = raw.reshape(dims[0], dims[1]).T
        else:                           # already (8400, 84)
            arr = raw.reshape(dims[0], dims[1])
        cls = arr[:, 4:]
        cls_id = np.argmax(cls, axis=1)
        cls_score = cls[np.arange(cls.shape[0]), cls_id]
        m = cls_score > self.conf_thresh
        if not m.any():
            return
        b = arr[m]
        cx, cy, w, h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        cs, ci = cls_score[m], cls_id[m]
        for i in range(len(cs)):
            boxes.append([x1[i], y1[i], x2[i], y2[i]])
            scores.append(float(cs[i]))
            classes.append(int(ci[i]))

    def _decode_level(self, raw, shape, level, boxes, scores, classes):
        # shape reported as [H, W, 85, A, 1]; drop trailing 1
        dims = [d for d in shape if d != 1] or shape
        H, W, C, A = dims[0], dims[1], dims[2], dims[3]
        arr = raw.reshape(H, W, C, A)            # [H, W, 85, A]
        arr = np.transpose(arr, (0, 1, 3, 2))    # [H, W, A, 85]

        # Pre-filter on objectness logit (sigmoid is monotonic) to avoid
        # running exp() over the whole ~1.6M-element tensor.
        obj_logit_thresh = -np.log(1.0 / self.conf_thresh - 1.0)
        ys, xs, az = np.where(arr[..., 4] > obj_logit_thresh)
        if ys.size == 0:
            return

        cand = arr[ys, xs, az]                   # (N, 85)
        obj = _sigmoid(cand[:, 4])
        cls = _sigmoid(cand[:, 5:])
        cls_id = np.argmax(cls, axis=1)
        cls_score = cls[np.arange(len(cls)), cls_id]
        conf = obj * cls_score

        m = conf > self.conf_thresh
        if not m.any():
            return
        ys, xs, az = ys[m], xs[m], az[m]
        cand, conf, cls_id = cand[m], conf[m], cls_id[m]

        stride = YOLOV5_STRIDES[level]
        anchors = YOLOV5_ANCHORS[level]          # (A, 2)
        txy = _sigmoid(cand[:, 0:2])
        twh = _sigmoid(cand[:, 2:4])
        cx = (txy[:, 0] * 2 - 0.5 + xs) * stride
        cy = (txy[:, 1] * 2 - 0.5 + ys) * stride
        bw = (twh[:, 0] * 2) ** 2 * anchors[az, 0]
        bh = (twh[:, 1] * 2) ** 2 * anchors[az, 1]
        x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2

        for i in range(len(conf)):
            boxes.append([x1[i], y1[i], x2[i], y2[i]])
            scores.append(float(conf[i]))
            classes.append(int(cls_id[i]))