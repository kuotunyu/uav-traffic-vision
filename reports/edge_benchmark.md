# Edge deployment benchmark

Weights: `weights/yolo26s_visdrone_640.pt`, imgsz=640, batch=1, 10 warmup + 100 timed runs per backend, single fixed val image. All numbers measured on this desktop (RTX 4090 / host CPU) -- not a Jetson.

| backend | mean (ms) | p50 (ms) | p95 (ms) | FPS |
|---------|-----------|----------|----------|-----|
| PyTorch .pt (4090) | 13.41 | 13.35 | 14.40 | 74.6 |
| ONNX (CPU) | 48.95 | 49.77 | 53.05 | 20.4 |
| TensorRT FP16 (4090) | 11.52 | 11.34 | 14.11 | 86.8 |

## Windows backend parity on three public images

This separate check uses the three JPEGs in `app/examples` in filename order.
It times calls from a preprocessed host tensor to a host output array,
including transfers and synchronization on the GPU path. Image decoding,
resizing and filtering are outside the timer. The table above calls
`YOLO.predict` on an image path. Do not compare the two tables as a speedup.

| Backend | Mean ms | Median ms | P95 ms |
|---|---:|---:|---:|
| ONNX Runtime 1.27.0, CPU, one thread | 175.430 | 172.529 | 196.115 |
| TensorRT 11.1.0.106, RTX 4090 | 3.047 | 2.865 | 4.051 |

Both backends used the same FP16 ONNX export (SHA-256
`0dcab13f9b7166b4c0824114da071bf6d4287926c5f320b44f178e6e87044cdb`).
The earlier serialized engine failed the Windows platform check. This run
used a locally built Windows plan with builder optimization level 0, a
256 MiB workspace and the default CUDA stream. TensorRT warned about possible
extra synchronization. The plan is not bundled. The lockfile describes the
project environment, not the separate measurement harness.

Convert each JPEG to RGB, use Pillow 13 ImageOps.pad with bilinear sampling,
centered on a 640 × 640 canvas filled with RGB (114, 114, 114), then divide
by 255 and transpose to NCHW. Cycle through the images at batch size one,
with 10 warmups followed by 100 timed calls per backend. Repeats of each
image produced identical outputs within each backend.

At score ≥ 0.25, both paths kept 152, 10 and 25 boxes respectively.
Greedy one-to-one matching by decreasing IoU within each class paired all
187 boxes at IoU ≥ 0.5. Minimum matched IoU was 0.923 (rounded) and the largest
absolute score difference was 0.022461 (rounded). This measures agreement on
three examples. No ground-truth accuracy estimate follows from the comparison.

Run `uv run --locked pytest -q tests/test_windows_parity.py` to verify the
image hashes, matching bounds and latency summaries from
[the saved boxes and timings](windows_parity.json) without inference.
The arrays contain [x1, y1, x2, y2, score, class] on the padded canvas.
The check cannot detect omissions below the saved score cutoff.
