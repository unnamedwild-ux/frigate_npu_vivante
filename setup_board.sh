#!/usr/bin/env bash
#
# setup_board.sh — install the Vivante NPU detector for Frigate onto a board.
#
# Copies the detector plugin + your NBG model + label map, sets the Frigate
# detector/model config, checks the NPU runtime libs + compose mounts, and
# recreates the container.
#
# Usage:
#   MODEL_NB=path/to/your_model.nb ./setup_board.sh <board-ip>
#
# Env:
#   MODEL_NB      (required)  path to your compiled NBG (*.nb)   [see model_source/OBTAIN_MODEL.md]
#   MODEL_LABELS  (default: files/ed955_labels.txt)  label map (one class per line)
#   BOARD_USER    (default: radxa)
#   BOARD_PASS    (default: radxa)        # uses sshpass; or set up SSH keys
#   SUDO_PASS     (default: $BOARD_PASS)
#   FRIGATE_DIR   (default: /home/radxa/frigate)
#
# The VIPLite libs (libNBGlinker.so, libVIPhal.so) are NOT shipped here — they
# come from the board's `npu-runtime` package at /usr/lib (see files/npu_libs/OBTAIN.md);
# the compose mounts them from there.
set -euo pipefail

BOARD_IP="${1:?usage: MODEL_NB=your.nb ./setup_board.sh <board-ip>}"
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL_NB="${MODEL_NB:?set MODEL_NB=path/to/your_model.nb (see model_source/OBTAIN_MODEL.md)}"
MODEL_LABELS="${MODEL_LABELS:-$HERE/files/ed955_labels.txt}"
BOARD_USER="${BOARD_USER:-radxa}"; BOARD_PASS="${BOARD_PASS:-radxa}"
SUDO_PASS="${SUDO_PASS:-$BOARD_PASS}"; FRIGATE_DIR="${FRIGATE_DIR:-/home/radxa/frigate}"
NB_NAME="$(basename "$MODEL_NB")"; LB_NAME="$(basename "$MODEL_LABELS")"

command -v sshpass >/dev/null || { echo "ERROR: sshpass not found (apt install sshpass), or adapt for SSH keys"; exit 1; }
[ -f "$HERE/files/vivante.py" ] || { echo "ERROR: files/vivante.py missing"; exit 1; }
[ -f "$MODEL_NB" ]    || { echo "ERROR: MODEL_NB '$MODEL_NB' not found"; exit 1; }
[ -f "$MODEL_LABELS" ]|| { echo "ERROR: MODEL_LABELS '$MODEL_LABELS' not found"; exit 1; }

SSH(){ sshpass -p "$BOARD_PASS" ssh -o StrictHostKeyChecking=no "$BOARD_USER@$BOARD_IP" "$@"; }
SCP(){ sshpass -p "$BOARD_PASS" scp -o StrictHostKeyChecking=no "$@"; }
RSUDO(){ SSH "echo '$SUDO_PASS' | sudo -S -p '' bash -c \"$1\""; }

echo "==> [1/5] check board, Frigate dir, NPU"
SSH "test -d '$FRIGATE_DIR'" || { echo "ERROR: $FRIGATE_DIR not found on board"; exit 1; }
SSH "ls /dev/vipcore >/dev/null 2>&1" || echo "WARN: /dev/vipcore missing — NPU unavailable"
SSH "test -f /usr/lib/libNBGlinker.so && test -f /usr/lib/libVIPhal.so" \
  || echo "WARN: VIPLite libs not at /usr/lib — install 'npu-runtime' (see files/npu_libs/OBTAIN.md)"

echo "==> [2/5] copy plugin + model ($NB_NAME) + labels"
SSH "mkdir -p '$FRIGATE_DIR/models'"
SCP "$HERE/files/vivante.py" "$BOARD_USER@$BOARD_IP:$FRIGATE_DIR/vivante.py"
SCP "$MODEL_NB"              "$BOARD_USER@$BOARD_IP:$FRIGATE_DIR/models/$NB_NAME"
SCP "$MODEL_LABELS"         "$BOARD_USER@$BOARD_IP:$FRIGATE_DIR/models/$LB_NAME"

echo "==> [3/5] set detector + model in config.yml (backup made)"
SSH "python3 - '$FRIGATE_DIR/config.yml' '$NB_NAME' '$LB_NAME'" <<'PY'
import sys, re, time, shutil
cfg, nb, lb = sys.argv[1:4]
shutil.copy(cfg, cfg + ".bak." + str(int(time.time())))
lines = open(cfg).read().splitlines(keepends=True)
DET = "detectors:\n  vivante:\n    type: vivante\n    device: /dev/vipcore\n"
MODEL = ("model:\n"
         f"  path: /config/models/{nb}\n"
         "  width: 320\n  height: 320\n"
         "  input_tensor: nhwc\n  input_pixel_format: rgb\n"
         f"  labelmap_path: /config/models/{lb}\n")
def repl(lines, key, block):
    out, i, n, done = [], 0, len(lines), False
    while i < n:
        if re.match(rf"^{key}:\s*(\S.*)?$", lines[i]):
            out.append(block); i += 1
            while i < n and (lines[i][:1] in (" ", "\t") or lines[i].strip() == ""): i += 1
            done = True; continue
        out.append(lines[i]); i += 1
    if not done: out.append("\n" + block)
    return out
lines = repl(lines, "detectors", DET); lines = repl(lines, "model", MODEL)
open(cfg, "w").writelines(lines)
print(f"config.yml: detector=vivante, model=/config/models/{nb}")
PY

echo "==> [4/5] check docker-compose NPU mounts"
SSH "grep -q '/dev/vipcore:/dev/vipcore' '$FRIGATE_DIR/docker-compose.yml'" \
  || echo "WARN: add device + vivante.py + /usr/lib lib mounts to docker-compose.yml (see files/docker-compose.yml.example)"
SSH "grep -q 'libNBGlinker.so' '$FRIGATE_DIR/docker-compose.yml'" \
  || echo "WARN: add the /usr/lib/libNBGlinker.so + libVIPhal.so :ro mounts (see files/docker-compose.yml.example)"

echo "==> [5/5] recreate Frigate"
RSUDO "cd '$FRIGATE_DIR' && docker compose up -d --force-recreate"
for i in $(seq 1 30); do
  RSUDO "docker logs --since 2m frigate 2>&1 | grep -q 'Vivante NPU ready'" && break || sleep 4
done
RSUDO "docker logs --since 3m frigate 2>&1 | grep -E 'Vivante NPU ready|reg_max' | tail -1" || true
echo; echo "DONE — verify cars are labeled 'car' (UI or /api/events). NPU inference ~25-60ms."
