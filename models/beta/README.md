**2× only · SDR · 1920×1080 → 3840×2160**

This beta brings the new CB1 NScale reconstruction and chroma processing to the standard 1080p-to-UHD path. It targets fine textures, edge fidelity and colour detail.

- Load the included GLSL shader in a compute-capable libplacebo renderer.
- Use only for **10-bit limited-range 4:2:0 SDR** with the exact dimensions above. The host must select the correct signal and format. The shader checks dimensions only.
- For HDR, other resolutions or ratios, and CB1 NScale Fast, keep using **1.0**.
- Tested with Vulkan and software-decoded input. GPU frame-time consistency is still under evaluation.

Developed by CroqueMr · CC BY-ND 4.0 with additional permission for equivalent technical ports.
