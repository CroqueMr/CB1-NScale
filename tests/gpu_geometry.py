"""GPU regression tests (FFmpeg/libplacebo Vulkan); outputs only hashes + summary."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nscale_geometry import ROOT, select, specialize

PROFILES = ("nscale", "nscale-fast")
SIGNALS = ("SDR", "HDR10")
EXACT = [(f"{h}p-4k", (w,h), (3840,2160), None) for w,h in [(854,480),(1280,720),(1920,1080)]]
NEW = [
    ("physical-crop-2.1x", (1828,1028), (3840,2160), None),
    ("1080p-8k", (1920,1080), (7680,4320), None),
    ("4k-8k", (3840,2160), (7680,4320), None),
    ("odd-720p", (1279,719), (2559,1439), None),
    ("odd-480p", (853,479), (3839,2159), None),
    ("odd-1080p", (1919,1079), (3839,2159), None),
    ("scope", (1920,804), (3840,1608), None),
    ("480p-1080p", (854,480), (1920,1080), None),
    ("720p-1080p", (1280,720), (1920,1080), None),
    ("720p-1440p", (1280,720), (2560,1440), None),
    ("1080p-1440p", (1920,1080), (2560,1440), None),
    ("1440p-4k", (2560,1440), (3840,2160), None),
    ("576p-2160p", (720,576), (3840,2160), None),
    ("portrait", (480,854), (1080,1920), None),
    ("mixed-axes", (1024,768), (1920,720), None),
    ("480p-8k", (854,480), (7680,4320), None),
    ("720p-8k", (1280,720), (7680,4320), None),
    ("viewport-crop-2.1x", (1920,1080), (3840,2160), (46,26,1828,1028)),
    ("viewport-4k-crop", (3840,2160), (3840,2160), (400,225,3040,1710)),
]

def run(ffmpeg, cwd, case, signal, shader=None, frames=1, debug=False):
    name, (w,h), (ow,oh), crop = case
    cs, prim, trc = ("bt2020nc", "bt2020", "smpte2084") if signal == "HDR10" else ("bt709", "bt709", "bt709")
    # 4:4:4 input/output for odd dimensions; otherwise native 4:2:0.
    fmt = ("yuv444p" if any(n%2 for n in (w,h,ow,oh)) else "yuv420p") + ("10le" if signal == "HDR10" else "")
    if any(n%2 for n in (w,h)):
        source = f"testsrc=size={w}x{h}:rate=24,format={fmt}"
    else:
        source = f"testsrc2=size={w}x{h}:rate=24,format={fmt}"
    opts = f"w={ow}:h={oh}:format={fmt}:upscaler=bilinear:downscaler=mitchell:dithering=none:apply_dolbyvision=0:colorspace={cs}:color_primaries={prim}:color_trc={trc}:range=tv"
    if crop:
        opts += ":" + ":".join(f"crop_{k}={v}" for k,v in zip(("x","y","w","h"),crop))
    if shader:
        opts += ":custom_shader_path=" + shader
    cmd = [str(ffmpeg), "-hide_banner", "-nostdin", "-loglevel", "debug" if debug else "info",
           "-benchmark", "-init_hw_device", "vulkan=vk:0", "-filter_hw_device", "vk",
           "-filter_threads", "1", "-f", "lavfi", "-i", source,
           "-vf", f"setparams=range=limited:colorspace={cs}:color_primaries={prim}:color_trc={trc},libplacebo={opts}",
           "-frames:v", str(frames), "-pix_fmt", fmt, "-threads", "1", "-f", "framemd5", "-"]
    t = time.perf_counter()
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, timeout=180, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    elapsed = time.perf_counter() - t
    log = p.stderr.decode(errors="replace")
    raw = p.stdout.decode(errors="replace")
    hashes = [line.split(",")[-1].strip() for line in raw.splitlines() if line and not line.startswith("#") and "," in line]
    dims = re.search(r"#dimensions 0: (\d+)x(\d+)",raw)
    errors = [s[:450] for s in log.splitlines() if re.search(r"error:|failed to|\binvalid\b|out of bounds|validation error|device lost|VK_ERROR|out of memory",s,re.I)]
    info = {"returncode":p.returncode, "frames":len(hashes), "hashes":hashes,
            "dimensions":[int(dims[1]),int(dims[2])] if dims else None,
            "wall_ms":round(elapsed*1000,2), "gpu_verified":"NVIDIA GeForce RTX 5090" in log,
            "errors":errors[-12:]}
    if p.returncode or errors or len(hashes)!=frames or info["dimensions"]!=[ow,oh]:
        info["log_tail"]=log[-4000:]
    return info

def passed(r, frames, target):
    return (r["returncode"] == 0 and r["frames"] == frames and not r["errors"]
            and r["gpu_verified"] and r["dimensions"] == list(target))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--ffmpeg",required=True,type=Path)
    ap.add_argument("--report",required=True,type=Path)
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--cases",nargs="*")
    ap.add_argument("--frames",type=int,default=1)
    args=ap.parse_args()
    cases=EXACT+NEW
    if args.smoke:
        cases=[c for c in cases if c[0] in ("1080p-4k","physical-crop-2.1x","4k-8k","odd-720p","720p-1080p","viewport-crop-2.1x")]
    if args.cases:
        cases=[c for c in cases if c[0] in args.cases]
    report={"gpu":"RTX 5090","runtime":"FFmpeg/libplacebo Vulkan","frames_per_trial":args.frames,"cases":[]}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    failures=0
    with tempfile.TemporaryDirectory(prefix="nscale-geometry-") as tmp:
        cwd=Path(tmp)
        for case in cases:
            name,source,target,crop=case
            for signal in SIGNALS:
                baseline=run(args.ffmpeg,cwd,case,signal,frames=args.frames,debug=True)
                for profile in PROFILES:
                    plan=select(profile,signal,source,target,crop=crop)
                    assert plan is not None
                    (cwd/"candidate.glsl").write_bytes(specialize(plan,force=True))
                    result=run(args.ffmpeg,cwd,case,signal,"candidate.glsl",args.frames,debug=True)
                    record={"case":name,"source":source,"target":target,"crop":crop,"signal":signal,
                            "profile":profile,"model":plan.model,"native":plan.native,"requirements":plan.requirements(),
                            "baseline":baseline,"candidate":result}
                    valid=passed(baseline,args.frames,target) and passed(result,args.frames,target) and result["hashes"]!=baseline["hashes"]
                    if plan.exact:
                        (cwd/"original.glsl").write_bytes((ROOT/plan.model).read_bytes())
                        original=run(args.ffmpeg,cwd,case,signal,"original.glsl",args.frames,debug=True)
                        record["original"]=original
                        record["pixel_identical"]=result["hashes"]==original["hashes"]
                        valid=valid and passed(original,args.frames,target) and record["pixel_identical"]
                    record["pass"]=valid
                    failures+=not valid
                    report["cases"].append(record)
                    args.report.write_text(json.dumps(report,indent=2))
                    print(name,signal,profile,"PASS" if valid else "FAIL",
                          "same baseline",result["hashes"]==baseline["hashes"],"ms",result["wall_ms"],
                          "GPU",result["gpu_verified"],"errors",result["errors"][:1],flush=True)
        report["failures"]=failures
        report["count"]=len(report["cases"])
        args.report.write_text(json.dumps(report,indent=2))
    raise SystemExit(1 if failures else 0)
if __name__=="__main__":
    main()
