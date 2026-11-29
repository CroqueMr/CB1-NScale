"""Verify the same actual picture with a viewport crop versus a physical crop."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from gpu_geometry_pixels import render
from nscale_geometry import ROOT, select, specialize


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--ffmpeg",required=True,type=Path)
    parser.add_argument("--report",required=True,type=Path)
    args=parser.parse_args()
    source=ROOT/"examples/1917/1080p-input.webp"
    p=subprocess.run([str(args.ffmpeg),"-v","error","-i",str(source),"-frames:v","1",
                      "-vf","scale=out_color_matrix=bt709:out_range=tv,format=yuv444p",
                      "-f","rawvideo","-"],capture_output=True,check=True)
    assert len(p.stdout)==1920*1080*3
    image=np.frombuffer(p.stdout,dtype=np.uint8).reshape(3,1080,1920)
    crop=(46,26,1828,1028)
    x,y,w,h=crop
    cropped=np.ascontiguousarray(image[:,y:y+h,x:x+w]).tobytes()
    rows=[]
    with tempfile.TemporaryDirectory(prefix="nscale-1917-") as tmp:
        cwd=Path(tmp)
        for profile in ("nscale","nscale-fast"):
            v=select(profile,"SDR",(1920,1080),(3840,2160),crop=crop)
            q=select(profile,"SDR",(w,h),(3840,2160))
            (cwd/"viewport.glsl").write_bytes(specialize(v))
            (cwd/"physical.glsl").write_bytes(specialize(q))
            a=render(args.ffmpeg,cwd,(1920,1080),(3840,2160),crop,"SDR",p.stdout,"viewport.glsl")
            b=render(args.ffmpeg,cwd,(w,h),(3840,2160),None,"SDR",cropped,"physical.glsl")
            # The original image provides more CNN context near a true crop edge.
            # Compare the interior, 64 output pixels from that edge.
            d=a[64:-64,64:-64].astype(np.int16)-b[64:-64,64:-64].astype(np.int16)
            abs_d=np.abs(d)
            row={"profile":profile,"interior_code_rmse":float(np.sqrt(np.mean(d.astype(np.float32)**2))),
                 "mean_abs_code_error":float(np.mean(abs_d)),
                 "p99_abs_code_error":float(np.percentile(abs_d,99)),
                 "max_abs_code_error":int(np.max(abs_d))}
            row["pass"]=row["max_abs_code_error"]<=1
            rows.append(row)
            print(row)
    args.report.write_text(json.dumps({"source":"1917 v1.0 1080p example","crop":crop,"target":[3840,2160],
                                     "measurements":rows,"failures":sum(not r["pass"] for r in rows)},indent=2))
    raise SystemExit(1 if any(not row["pass"] for row in rows) else 0)

if __name__=="__main__":
    main()
