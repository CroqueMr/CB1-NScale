import hashlib
import json
import unittest
from pathlib import Path

from nscale_geometry import select, specialize

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "models/manifest.json").read_text())
MODELS = MANIFEST["models"]


class GeometryTests(unittest.TestCase):
    def test_original_artifacts_are_frozen(self):
        for model in MODELS:
            data = (ROOT / model["shader"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), model["shader_sha256"])
            self.assertNotIn("weight", model)
        self.assertFalse(list((ROOT / "models").rglob("*.pt")))

    def test_frozen_11_candidates(self):
        manifest = json.loads((ROOT / "models/1.1/manifest.json").read_text())
        self.assertEqual(len(manifest["models"]), 4)
        for scale in (2, 3):
            w, h = 3840 // scale, 2160 // scale
            for signal in ("SDR", "HDR10"):
                with self.subTest(scale=scale, signal=signal):
                    model, = (m for m in manifest["models"]
                              if m["input"] == [w, h] and m["signal"] == signal)
                    self.assertEqual(model["output"], [3840, 2160])
                    self.assertEqual(model["shader"], f"models/1.1/x{scale}/{signal.lower()}.glsl")
                    data = (ROOT / model["shader"]).read_bytes()
                    self.assertEqual(hashlib.sha256(data).hexdigest(), model["shader_sha256"])
                    hooks = data.decode("ascii").split("//!HOOK ")[1:]
                    self.assertTrue(hooks)
                    for hook in hooks:
                        plane = hook.splitlines()[0]
                        self.assertIn(plane, ("LUMA", "CHROMA"))
                        name, x, y = ("LUMA", w, h) if plane == "LUMA" else ("HOOKED", w // 2, h // 2)
                        self.assertIn(f"//!WHEN {name}.w {x} = {name}.h {y} = * "
                                      "OUTPUT.w 3840 = * OUTPUT.h 2160 = *", hook.splitlines())

    def test_exact_geometry_reuses_original_bytes(self):
        for model in MODELS:
            with self.subTest(model=model["shader"]):
                plan = select(model["profile"], model["signal"], tuple(model["input"]), (3840, 2160))
                self.assertEqual(plan.model, model["shader"])
                self.assertEqual(specialize(plan), (ROOT / model["shader"]).read_bytes())
                # Rebuilding from the same source template must also be byte-identical.
                self.assertEqual(specialize(plan, force=True), specialize(plan))

    def test_geometry_plan(self):
        for profile in ("nscale", "nscale-fast"):
            for signal in ("SDR", "HDR10"):
                for source, target, tier in [
                    ((720, 576), (1920, 1080), "480p"),
                    ((1279, 719), (2559, 1439), "720p"),
                    ((1920, 804), (3840, 1608), "1080p"),
                    ((1828, 1028), (3840, 2160), "1080p"),
                    ((1920, 1080), (2560, 1440), "1080p"),
                    ((1920, 1080), (7680, 4320), "1080p"),
                    ((3840, 2160), (7680, 4320), "1080p"),
                    ((480, 854), (1080, 1920), "480p"),
                ]:
                    with self.subTest(profile=profile, signal=signal, source=source):
                        p = select(profile, signal, source, target)
                        self.assertIn("/"+tier+"/", p.model)
                        s = specialize(p).decode()
                        self.assertIn(f"LUMA.w {source[0]} = LUMA.h {source[1]} = * OUTPUT.w {target[0]} = * OUTPUT.h {target[1]} = *", s)
                        self.assertIn(f"extent=ivec2({source[0]},{source[1]})", s)
                        if source != p.reference:
                            self.assertNotIn(f"extent=ivec2({p.reference[0]},{p.reference[1]})", s)

    def test_identity_downscale_and_crop(self):
        for profile in ("nscale", "nscale-fast"):
            self.assertIsNone(select(profile, "SDR", (1920, 1080), (1920, 1080)))
            self.assertIsNone(select(profile, "SDR", (3840, 2160), (1920, 1080)))
            p = select(profile, "SDR", (3840, 2160), (3840, 2160), crop=(100, 100, 3600, 1960))
            self.assertIsNotNone(p)
            self.assertEqual(p.source, (3840, 2160))

    def test_reference_size_and_limits(self):
        p = select("nscale", "HDR10", (1300, 800), (3840, 2160),
                   reference_size=(1920, 1080))
        self.assertIn("/1080p/", p.model)
        p = select("nscale", "HDR10", (3840, 2160), (7680, 4320))
        p.check_limits(16384, 128 * 1024 * 1024)
        with self.assertRaisesRegex(ValueError, "storage buffer"):
            p.check_limits(16384, 64 * 1024 * 1024)
        with self.assertRaisesRegex(ValueError, "texture dimension"):
            p.check_limits(4096, 128 * 1024 * 1024)

    def test_cubic_uses_ratio_specific_tile_and_native_shortcut(self):
        p = select("nscale", "HDR10", (1279, 719), (2559, 1439))
        s = specialize(p).decode()
        self.assertIn("shared float tile[400]", s)
        self.assertIn("index%20,index/20", s)
        p = select("nscale", "HDR10", (1280, 720), (1920, 1080))
        s = specialize(p).decode()
        self.assertNotIn("CB1_X", s)
        self.assertEqual(s.count("//!HOOK LUMA"), 6)
        self.assertIn("imageStore(out_image,p*2+ivec2(1,1)", s)
        self.assertIn("//!WIDTH 2560", s)

    def test_invalid_geometry(self):
        for w, h in ((0, 1080), (-1, 1080), (1920, 0)):
            with self.assertRaises(ValueError):
                select("nscale", "SDR", (w, h), (3840, 2160))
        with self.assertRaises(ValueError):
            select("nscale", "SDR", (1920, 1080), (3840, 2160), crop=(100, 0, 1920, 1080))

    def test_storage_and_atlas(self):
        normal = select("nscale", "HDR10", (3840, 2160), (7680, 4320))
        text = specialize(normal).decode()
        self.assertIn("//!VAR uvec2 a[16588800]", text)
        self.assertIn("//!VAR uvec2 b[16588800]", text)
        fast = select("nscale-fast", "SDR", (1279, 719), (3840, 2160))
        text = specialize(fast).decode()
        self.assertIn("p.y+2876", text)
        self.assertIn("//!WIDTH 3837", text)
        self.assertIn("//!HEIGHT 2157", text)
        self.assertIn("ivec2(3837,2157)", text)


if __name__ == "__main__":
    unittest.main()
