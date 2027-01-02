![CB1 NScale — faithful neural video upscaling](assets/banner-anthracite.png)

[![Explore the comparison](assets/comparison.svg)](https://croquemr.github.io/CB1-NScale-Comparison/) [![Use CB1 NScale in LibreELEC × CB1](assets/use-nscale.svg)](https://github.com/CroqueMr/libreelec-CB1)

CB1 NScale integration has been validated in an instrumented LibreELEC × CB1 test build. Follow the LibreELEC × CB1 project for the public build that includes it.

CB1 NScale is a neural video upscaler focused on **reconstructing the UHD master as faithfully as possible** — including small defects, grain, subtle imperfections, fine textures and the original edge character. It aims to restore definition rather than beautify or indiscriminately sharpen the original. Reconstructing missing information is inherently ambiguous: similarity to the master is the objective.

## CB1 NScale 1.1 candidates

These four frozen shaders are available on `main` for testing. They are separate from the 1.0 models and the earlier 1.1 beta. Long playback stability and GPU frame times for this set remain unconfirmed.

| Exact input → output | SDR | HDR10 (PQ) |
| --- | --- | --- |
| 1920×1080 → 3840×2160 (2×) | [SDR 2×](models/1.1/x2/sdr.glsl) | [HDR10 2×](models/1.1/x2/hdr10.glsl) |
| 1280×720 → 3840×2160 (3×) | [SDR 3×](models/1.1/x3/sdr.glsl) | [HDR10 3×](models/1.1/x3/hdr10.glsl) |

Use a compute-capable libplacebo renderer with **10-bit limited-range YUV 4:2:0**. Load one matching shader. The host must check signal and pixel format before loading, since the shader checks dimensions only. Preserve chroma location and HDR metadata. The 2× HDR10 shader leaves chroma scaling to the host.

See the [1.1 manifest](models/1.1/manifest.json) for file paths and SHA-256 hashes. The geometry API, Fast profile, examples and benchmark tables below still use **1.0**.

## Models

- **CB1 NScale** — the fidelity-oriented model.
- **CB1 NScale Fast** — a lighter model tuned for real-time rendering on smaller GPUs, retaining as much fine detail as possible.

Both profiles ship six inference variants: 1920×1080, 1280×720 and 854×480 inputs, each with separate SDR and HDR10 models, targeting 3840×2160. The v1.0 shader files are exact-resolution inference artifacts. The [universal geometry API](UNIVERSAL.md) now specializes both profiles for arbitrary source and output dimensions, including fractional ratios and 8K, using the same unmodified learned coefficients. The GLSL shaders implement luma reconstruction; chroma upsampling and HDR output are responsibilities of the host renderer.

### 1917 — 480p to 4K

| 480p input | CB1 NScale output |
| :---: | :---: |
| ![480p input](examples/1917/480p-input.webp) | ![CB1 NScale 4K output](examples/1917/480p-nscale.webp) |

![Aligned detail comparison — 480p to 4K](examples/1917/480p-detail.png)

### 1917 — 720p to 4K

| 720p input | CB1 NScale output |
| :---: | :---: |
| ![720p input](examples/1917/720p-input.webp) | ![CB1 NScale 4K output](examples/1917/720p-nscale.webp) |

![Aligned detail comparison — 720p to 4K](examples/1917/720p-detail.png)

### 1917 — 1080p to 4K vs UHD master

| 1080p input | CB1 NScale output | UHD master |
| :---: | :---: | :---: |
| ![1080p input](examples/1917/1080p-input.webp) | ![CB1 NScale 4K output](examples/1917/1080p-nscale.webp) | ![Original UHD master](examples/1917/uhd-master.webp) |

![Aligned detail comparison — input, upscaled output and UHD master](examples/1917/1080p-detail.png)

The inputs were derived from the same UHD master, with the same frame and display conversion across methods. HDR10 previews are mapped for SDR viewing. Detail panels show the same field of view; the input is enlarged using nearest-neighbour for inspection.



## Performance

Actual Kodi 4K playback using the instrumented GLES test runtime. Values are **GPU mean / CPU mean milliseconds per rendered frame** (CPU includes decoding). Lower is better. The 24 fps and 60 fps frame periods are 41.67 ms and 16.67 ms; they are budgets, not a real-time playback guarantee.

| Input | Signal | N100 — CB1 NScale | N100 — CB1 NScale Fast | 7430U — CB1 NScale | 7430U — CB1 NScale Fast |
| --- | --- | --- | --- | --- | --- |
| 1080p | SDR | 168.60 / 9.38 | 22.56 / 5.31 | 19.71 / 3.37 | 8.28 / 2.61 |
| 1080p | HDR10 | 225.39 / 15.83 | 24.10 / 6.10 | 24.77 / 4.64 | 8.70 / 2.52 |
| 720p | SDR | 137.39 / 8.50 | 21.32 / 4.47 | 18.43 / 3.62 | 7.44 / 2.44 |
| 720p | HDR10 | 138.32 / 8.50 | 22.13 / 4.89 | 17.47 / 3.83 | 7.64 / 2.56 |
| 480p | SDR | 130.67 / 8.10 | 14.17 / 3.47 | 13.03 / 2.61 | 5.81 / 2.42 |
| 480p | HDR10 | 124.29 / 8.64 | 14.56 / 3.97 | 13.02 / 2.76 | 5.98 / 2.64 |

See [playback.csv](benchmarks/playback.csv) for further baselines (FSRCNNX ×2 and FSR 1 EASU). All CB1 NScale figures in this table are from actual 4K playback on the named hardware. The latest AMD run is documented in [per-run measurements](benchmarks/amd-nscale-runs.csv): one run per CB1 NScale route and two runs per CB1 NScale Fast route, aggregated by successful rendered frame count. Performance varies by GPU, driver, runtime and video characteristics.

## Fidelity metrics

Quality validation covers held-out content and multiple spatial/codec conditions. The fidelity-oriented profile was checked over 57 windows representing 18 works, with 39 codec cases; Fast was checked on 19 development windows over 11 works. Values below express fidelity against each model's internal reference output, **not** absolute quality against the UHD source. Lower fine RMSE is better; fine-detail energy ratios closer to 100% indicate better retention of detail strength. The metrics use native code units, so raw SDR and HDR errors should not be compared directly. CB1 NScale and CB1 NScale Fast have different internal references and evaluation cohorts; their RMSE values are not a head-to-head ranking.

| Input | Signal | CB1 NScale fine RMSE | CB1 NScale min. fine energy | CB1 NScale Fast fine RMSE | CB1 NScale Fast fine energy |
| --- | --- | --- | --- | --- | --- |
| 1080p | SDR | 0.386 | 91.5% | 0.528 | 94.9% |
| 1080p | HDR10 | 0.816 | 100.2% | 0.957 | 98.2% |
| 720p | SDR | 0.393 | 91.7% | 0.398 | 98.5% |
| 720p | HDR10 | 1.315 | 88.7% | 0.837 | 99.8% |
| 480p | SDR | 0.404 | 92.2% | 0.346 | 99.0% |
| 480p | HDR10 | 1.008 | 85.1% | 0.706 | 100.0% |

[Quality data](benchmarks/quality.csv). The stills above provide a separate direct visual comparison to the original UHD master. The intention is not to maximize sharpening or invent unsupported detail.

## Integration

The [model manifest](models/manifest.json) lists exact input/output resolutions, signal domains, file locations and SHA-256 hashes. Each route includes a generated libplacebo-compatible inference shader (`.glsl`) containing the frozen learned coefficients. The shader can be integrated in a host renderer with support for the corresponding compute/storage and hook features; select the matching signal and geometry and load exactly one profile. These are not standalone applications. Only inference artifacts and the integration interface are distributed.

The repository includes a [universal geometry specialization API](UNIVERSAL.md) for both profiles. Use it when integrating arbitrary input/output resolutions; use the frozen shader files for the original exact routes.

The initial release does not claim validation on every GPU or API. Technical ports to Intel, AMD, NVIDIA, Apple and other GPUs are welcome when the resulting model computation and rendering are equivalent.

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

## License

Distributed inference shaders, including embedded learned coefficients: **[CC BY-ND 4.0](LICENSE)**, with [additional permission for equivalent technical hardware/API ports](PORTING.md).

Commercial and personal use, distribution of unmodified original models, and private experimentation are permitted under the license. Redistribution of visually or functionally altered models is not permitted by CC BY-ND; equivalent technical ports are permitted as described above. Preserve the attribution and license notice when redistributing. Suggested attribution:

> **CB1 NScale - Developed by CroqueMr**

See [NOTICE.md](NOTICE.md) for scope, including example stills and third-party materials.
