# Universal geometry

The v1.0 inference computation is preserved.
[nscale_geometry.py](nscale_geometry.py) specializes the shader once per source/target geometry without changing learned coefficients or rendering operations.

## Host integration

The source size is the **actual luma texture size**, and the target size is
the video destination used as OUTPUT by the renderer (not a window including
letterbox bars). For a viewport crop pass its source-pixel rectangle; for a
physically cropped image pass the actual new texture dimensions and optionally
the original reference size to keep the same model tier. The host continues
to own SAR, viewport mapping, colour conversion, chroma and output metadata.

```python
from nscale_geometry import select, specialize

plan = select("nscale", "HDR10", (1828, 1028), (3840, 2160))
if plan is not None:
    plan.check_limits(max_texture, max_storage_buffer)  # actual adapter limits
    shader_bytes = specialize(plan)
    # Compile/load with the renderer's custom shader API when geometry changes.
```

Use the host's GPU capability query, compile cache and normal resource lifetime
mechanisms. Keep exactly one profile active. Only change the specialization
on source geometry, destination geometry, signal or profile changes; the cache
keys are immutable geometry descriptors. A viewport crop alone does not change
the CNN geometry, unless it changes whether upscaling is needed. No per-frame
CPU shader code generation, texel work or transfers are required. If native
resolution or only downscaled on both axes, select returns None.

For a file-based libplacebo host:

```text
python nscale_geometry.py nscale-fast SDR 1828 1028 3840 2160 custom.glsl
```

For 4K to 8K:

```text
python nscale_geometry.py nscale HDR10 3840 2160 7680 4320 custom.glsl
```

Load the resulting file instead of a fixed v1.0 shader. Old standalone shader
files continue to be exact-resolution reference artifacts; hosts must use
this specialization API (or an equivalent native port) for arbitrary sizes.

## Capability and geometry contract

The integration selects the matching profile and SDR/HDR input domain automatically
from the supplied parameters. For larger inputs, nonstandard ratios, or 8K output,
query the host GPU resource limits and call `plan.check_limits()` before loading
a shader. Native-resolution and downscaling-only requests return no shader.
The host is responsible for the remaining output resampling, where applicable.
Exact reference geometries use the distributed shader directly.

## Validation commands

```text
python -m unittest discover -s tests -v
python tests/gpu_geometry.py --ffmpeg <ffmpeg.exe> --report <report.json>
python tests/gpu_geometry_pixels.py --ffmpeg <ffmpeg.exe> --report <pixels.json>
python tests/gpu_real_crop.py --ffmpeg <ffmpeg.exe> --report <real-crop.json>
python tests/gpu_geometry.py --ffmpeg <ffmpeg.exe> --report <video.json> --frames 24 --cases physical-crop-2.1x 1080p-8k 4k-8k
```

The GPU tests use the RTX 5090 and FFmpeg/libplacebo Vulkan. They execute the
actual shaders, verify the output dimensions and native code checksums against
the ordinary scaler, compare original exact paths, measure landmark positions
against the ordinary renderer, and compare the HDR shared-memory cubic against
an independent untiled implementation. Reports contain hashes, dimensions and
end-to-end wall times, not GPU-only frame times. No persistent raw video is
generated.

## RTX 5090 results

| Check | Passed |
|---|---:|
| Geometry matrix (22 routes × 2 signals × 2 profiles) | 88 / 88 |
| Landmark geometry + HDR independent cubic verification | 24 / 24 |
| 24-frame crop and 8K sequence tests | 12 / 12 |
| 24-frame original/rebuilt parity, all exact paths | 12 / 12 |
| 1917 physical crop versus viewport crop | 2 / 2 |

The 12 original inference computations were verified; all exact shader regenerations match the distributed reference artifacts. The maximum measured
landmark displacement was 0.180 output pixel. The 1917 interior luma
difference was at most one 8-bit code value; P99 was zero. The HDR tiled
cubic checks matched the independent untiled output exactly. In the paired
24-frame exact-route trials, median end-to-end wall-time changes were
-0.08% for NScale and -0.02% for Fast (not GPU-only timings).

See [GPU evidence](benchmarks/universal/) for the actual local runs.

The expanded geometry routes were tested on RTX 5090; GPU/API performance on other hardware is not certified for those routes.
