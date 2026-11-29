"""Geometry-only specialization of the frozen CB1 NScale v1.0 GLSL.

Select once per source/output geometry (or crop activation), then compile and
cache in the renderer. No frame processing or weight modification on the CPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "models/manifest.json").read_text(encoding="utf-8"))
Size = tuple[int, int]


@dataclass(frozen=True)
class Geometry:
    profile: str
    signal: str
    source: Size
    target: Size
    reference: Size
    model: str
    sha256: str
    phase: int

    @property
    def native(self) -> Size:
        return tuple(n * self.phase for n in self.source)

    @property
    def exact(self) -> bool:
        return self.source == self.reference and self.target == (3840, 2160)

    @property
    def cubic(self) -> bool:
        # Preserve the original low-resolution NScale reconstruction kernel.
        # Below native scale use the renderer's anti-aliasing downscaler.
        return (
            self.profile == "nscale"
            and self.reference[1] != 1080
            and all(t >= n for t, n in zip(self.target, self.native))
            and self.target != self.native
        )

    def requirements(self) -> dict:
        """Minimum geometry resources; the renderer also needs its own textures."""
        w, h = self.source
        if self.profile == "nscale":
            groups = {480: 5, 720: 3, 1080: 2}[self.reference[1]]
            buffers = [w * h * groups * 8] * 2
            if self.cubic:
                buffers.append(self.native[0] * self.native[1] * 4)
            textures = [self.source, self.native, self.target]
        else:
            groups = 3 if self.reference[1] == 1080 else 5
            buffers = []
            textures = [self.source, (w, h * groups), self.native, self.target]
        return {"storage_buffers_bytes": buffers, "max_texture_extent": max(max(s) for s in textures)}

    def check_limits(self, max_texture: int, max_storage_buffer: int) -> None:
        limits = self.requirements()
        if limits["max_texture_extent"] > max_texture:
            raise ValueError("CB1 NScale: geometry exceeds the GPU texture dimension limit")
        if any(n > max_storage_buffer for n in limits["storage_buffers_bytes"]):
            raise ValueError("CB1 NScale: geometry exceeds the GPU storage buffer limit")


def _size(value: Size) -> Size:
    if len(value) != 2 or any(type(n) is not int or n <= 0 for n in value):
        raise ValueError("resolution must contain two positive integers")
    return tuple(value)


def select(profile: str, signal: str, source: Size, target: Size, *,
           crop: tuple[int, int, int, int] | None = None,
           reference_size: Size | None = None) -> Geometry | None:
    """Source = actual luma texture. Target = renderer's video output geometry.

    Crop = x/y/w/h in source pixels (viewport only; do not pre-resize).
    Optionally preserve the original model tier across physical crop changes
    by passing the pre-crop reference_size. Return None for native/downscale.
    """
    source, target = _size(source), _size(target)
    signal = signal.upper()
    if profile not in ("nscale", "nscale-fast") or signal not in ("SDR", "HDR10"):
        raise ValueError("unknown CB1 NScale profile or signal domain")
    sw, sh = source
    if crop is not None:
        x, y, cw, ch = crop
        if any(type(n) is not int for n in crop) or min(x, y) < 0 or min(cw, ch) <= 0 or x + cw > sw or y + ch > sh:
            raise ValueError("crop must be contained in the source texture")
        effective = (cw, ch)
    else:
        effective = source
    if all(t <= s for t, s in zip(target, effective)):
        return None
    # Match long-side pixel density as well as height (scope/portrait/DVD).
    # The original tiers always win for their exact input resolution.
    w, h = sorted(_size(reference_size) if reference_size else source, reverse=True)
    density = max(w * 9 / 16, h)
    tier = 480 if density < math.sqrt(480 * 720) else 720 if density < math.sqrt(720 * 1080) else 1080
    entry = next(m for m in MANIFEST["models"] if
                 m["profile"] == profile and m["signal"] == signal and m["input"][1] == tier)
    phase = {480: 4, 720: 3, 1080: 2}[tier] if profile == "nscale-fast" else 2
    plan = Geometry(profile, signal, source, target, tuple(entry["input"]),
                    entry["shader"], entry["shader_sha256"], phase)
    # GLSL uses signed 32-bit indices. Never produce an overflowing declaration.
    requirements = plan.requirements()
    if requirements["max_texture_extent"] >= 2**31 or any(
        n // 4 >= 2**31 for n in requirements["storage_buffers_bytes"]
    ):
        raise ValueError("CB1 NScale: geometry exceeds shader indexing limits")
    return plan


def _replace(text: str, old: str, new: str, count: int | None = None) -> str:
    actual = text.count(old)
    if actual == 0 or (count is not None and actual != count):
        raise ValueError(f"unexpected frozen shader geometry field: {old!r} ({actual})")
    return text.replace(old, new)


def _normal_native_output(text: str, width: int) -> str:
    """Emit the existing four phases directly instead of storage + cubic.

    Applies only to the low-tier model when the target is at/below (or mixed
    relative to) its intrinsic 2x grid. Normalization is taken verbatim from
    that model's cubic pass; phase expressions and weights are not modified.
    """
    final = text.rindex("//!HOOK LUMA")
    body, cubic = text[:final], text[final:]
    match = re.search(r"imageStore\(out_image,p,vec4\((clamp\(y\*[^\n]+?\)),0,0,1\)\);", cubic)
    if not match:
        raise ValueError("missing final code normalization")
    norm = match[1]
    pattern = re.compile(r"xx\[\(p\.y\*2\+([01])\)\*" + str(width) +
                         r"\+p\.x\*2\+([01])\]=(.+?);")
    def store(m: re.Match) -> str:
        value = norm.replace("y*", "(" + m[3] + ")*", 1)
        return f"imageStore(out_image,p*2+ivec2({m[2]},{m[1]}),vec4({value},0,0,1));"
    body, n = pattern.subn(store, body)
    if n != 4:
        raise ValueError("unexpected neural phase count")
    body, n = re.subn(r"//!BUFFER CB1_X\r?\n//!STORAGE\r?\n//!VAR float xx\[\d+\]\r?\n\r?\n", "", body)
    if n != 1:
        raise ValueError("missing intermediate storage")
    newline = "\r\n" if "\r\n" in body else "\n"
    body = _replace(body, "//!BIND CB1_X" + newline, "", 1)
    hook = body.rindex("//!HOOK LUMA")
    body = body[:hook] + _replace(body[hook:], "//!SAVE CB1_DISPATCH" + newline, "", 1)
    return body


@lru_cache(maxsize=32)
def specialize(plan: Geometry, *, force: bool = False) -> bytes:
    """Produce a libplacebo shader for a single geometry from immutable v1.0.

    force=True rebuilds even the six exact routes of each profile, for parity
    verification. No substitution ever touches a learned coefficient.
    """
    data = (ROOT / plan.model).read_bytes()
    if hashlib.sha256(data).hexdigest() != plan.sha256:
        raise ValueError("frozen shader checksum mismatch")
    if plan.exact and not force:
        return data
    text = data.decode("ascii")
    rw, rh = plan.reference
    w, h = plan.source
    ow, oh = plan.target
    k = plan.phase
    nw, nh = plan.native
    old_nw, old_nh = rw * k, rh * k
    n_hooks = text.count("//!HOOK LUMA")
    text = _replace(text,
        f"//!WHEN LUMA.w {rw} = LUMA.h {rh} = * OUTPUT.w 3840 = * OUTPUT.h 2160 = *",
        f"//!WHEN LUMA.w {w} = LUMA.h {h} = * OUTPUT.w {ow} = * OUTPUT.h {oh} = *", n_hooks)
    text = _replace(text, f"const ivec2 extent=ivec2({rw},{rh});",
                    f"const ivec2 extent=ivec2({w},{h});")
    text = _replace(text, f"//!WIDTH {old_nw}", f"//!WIDTH {nw}", 1)
    text = _replace(text, f"//!HEIGHT {old_nh}", f"//!HEIGHT {nh}", 1)

    if plan.profile == "nscale-fast":
        # One vertical atlas slice per packed feature group; tile shape stays
        # fixed. Substitute original offsets simultaneously (no cascading).
        groups = 3 if rh == 1080 else 5
        pattern = re.compile(r"p\.y\+(" + "|".join(str(rh * i) for i in reversed(range(1, groups))) + r")(?=[),])")
        text, n = pattern.subn(lambda m: "p.y+" + str(int(m[1]) // rh * h), text)
        if n != 2 * (groups - 1):
            raise ValueError("unexpected feature atlas layout")
        if k != 2:
            text = _replace(text, f"lessThan(p0,ivec2({old_nw},{old_nh}))", f"lessThan(p0,ivec2({nw},{nh}))", 1)
    else:
        groups = {480: 5, 720: 3, 1080: 2}[rh]
        for name in ("a", "b"):
            text = _replace(text, f"//!VAR uvec2 {name}[{rw * rh * groups}]",
                            f"//!VAR uvec2 {name}[{w * h * groups}]", 1)
        if rh != 1080:
            if not plan.cubic:
                text = _normal_native_output(text, old_nw)
            else:
                text = _replace(text, f"//!VAR float xx[{old_nw * old_nh}]",
                                f"//!VAR float xx[{nw * nh}]", 1)
                text = _replace(text, f")*{old_nw}+p.x*2+", f")*{nw}+p.x*2+", 4)
                text = _replace(text, f"ivec2({old_nw-1},{old_nh-1})", f"ivec2({nw-1},{nh-1})", 1)
                text = _replace(text, f"xx[q.y*{old_nw}+q.x]", f"xx[q.y*{nw}+q.x]", 1)
                text = _replace(text, "greaterThanEqual(p,ivec2(3840,2160))",
                                f"greaterThanEqual(p,ivec2({ow},{oh}))", 1)
                text = _replace(text, f"vec2({old_nw}.0/3840.0,{old_nh}.0/2160.0)",
                                f"vec2({nw}.0/{ow}.0,{nh}.0/{oh}.0)", 2 if plan.signal == "HDR10" else 1)
                if plan.signal == "HDR10" and not plan.exact:
                    # The HDR cubic pass uses a shared-memory tile. Its halo
                    # must cover all 16 output lanes at this geometry, not the
                    # original 4K sampling ratio. One extra texel covers float rounding.
                    old_tile = 11 if rh == 480 else 14
                    tw = (15 * nw + ow - 1) // ow + 5
                    th = (15 * nh + oh - 1) // oh + 5
                    text = _replace(text, f"shared float tile[{old_tile**2}];",
                                    f"shared float tile[{tw*th}];", 1)
                    text = _replace(text, f"index<{old_tile**2};", f"index<{tw*th};", 1)
                    text = _replace(text, f"index%{old_tile},index/{old_tile}",
                                    f"index%{tw},index/{tw}", 1)
                    text = _replace(text, f"(a.y+j)*{old_tile}+a.x",
                                    f"(a.y+j)*{tw}+a.x", 1)
    return text.encode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("nscale", "nscale-fast"))
    parser.add_argument("signal", choices=("SDR", "HDR10"))
    parser.add_argument("source", nargs=2, type=int)
    parser.add_argument("target", nargs=2, type=int)
    parser.add_argument("output", type=Path, help="generated shader path (do not overwrite a frozen shader)")
    parser.add_argument("--crop", nargs=4, type=int)
    parser.add_argument("--reference-size", nargs=2, type=int)
    args = parser.parse_args()
    plan = select(args.profile, args.signal, tuple(args.source), tuple(args.target),
                  crop=tuple(args.crop) if args.crop else None,
                  reference_size=tuple(args.reference_size) if args.reference_size else None)
    if plan is None:
        parser.exit(2, "Native/downscaling: no CB1 NScale shader required.\n")
    if args.output.resolve().is_relative_to((ROOT / "models").resolve()):
        parser.error("output must not overwrite frozen model artifacts")
    args.output.write_bytes(specialize(plan))
    print(json.dumps({"model": plan.model, "native": plan.native, "requirements": plan.requirements()}))


if __name__ == "__main__":
    main()
