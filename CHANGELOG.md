# Changelog

## Unreleased

- Added four [CB1 NScale 1.1 candidate shaders](models/1.1/manifest.json) for exact 2× and 3× scaling to UHD in SDR and HDR10. The 1.0 models, Fast profile and geometry API are unchanged.

## v1.0

- First frozen release of CB1 NScale and CB1 NScale Fast.
- 480p, 720p and 1080p → 4K, separate SDR and HDR10 versions.
- Inference shaders, fidelity metrics, original master comparisons and real GPU/CPU playback measurements.
- Available for integration with LibreELEC × CB1; both profiles have been validated on an instrumented R1.2.0-based test build. The currently published R1.2.0 image does not yet bundle CB1 NScale.
- CC BY-ND 4.0 with additional permission for equivalent technical GPU/API ports.
- Distribution-only refresh: inference artifacts and universal geometry support; unchanged learned coefficients and rendering operations.
