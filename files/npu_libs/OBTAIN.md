# VIPLite runtime libraries — how to obtain

The NPU runtime libraries are **NOT included** in this repository — they are
proprietary VeriSilicon/Allwinner binaries and are not redistributable here.

You need these two files on the board:

| File               | Size      | sha256 |
|--------------------|-----------|--------|
| `libNBGlinker.so`  | 174728 B  | `82f049b0ed0065dd4d443e37eeb1edfcbef24457c9c24e36170d64d5b748ca66` |
| `libVIPhal.so`     | 39416 B   | `3ed5357b26bd6c4fb68fbdc0b21d637227dda711d1fe67b9e28accdc48bb11f2` |

(Version: **VIPLite 2.0.3.2-AW-2024-08-30**, for the A733 / chip `0x1000003B`.)

## Where they come from

On the **Radxa Cubie A7A** (Armbian vendor image) they are already present at
`/usr/lib/`, provided by the **`npu-runtime`** Debian package:

```bash
# on the board — they are usually preinstalled; if not:
sudo apt update && sudo apt install npu-runtime
ls -l /usr/lib/libNBGlinker.so /usr/lib/libVIPhal.so
sha256sum /usr/lib/libNBGlinker.so /usr/lib/libVIPhal.so   # must match the table above
```

Alternative source: the Allwinner / Radxa NPU SDK ("model-zoo"), under
`common/npuruntime/lib_linux_aarch64/A733/`.

## How they are used

You do **not** need to copy them anywhere — the Frigate container mounts them
straight from the board's `/usr/lib` (see `docker-compose.yml.example`):

```yaml
- /usr/lib/libNBGlinker.so:/usr/lib/libNBGlinker.so:ro
- /usr/lib/libVIPhal.so:/usr/lib/libVIPhal.so:ro
```

`setup_board.sh` verifies they exist at `/usr/lib/` and warns if they don't.
