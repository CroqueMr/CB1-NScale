"""Independent geometry/edge checks on RTX 5090; no persistent raw images."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nscale_geometry import select, specialize


def render(ffmpeg, cwd, source, target, crop, signal, payload, shader=None):
    w,h=source; ow,oh=target
    hdr=signal=="HDR10"
    fmt="yuv444p10le" if hdr else "yuv444p"
    cs,prim,trc=("bt2020nc","bt2020","smpte2084") if hdr else ("bt709","bt709","bt709")
    opts=f"w={ow}:h={oh}:format={fmt}:upscaler=bilinear:downscaler=mitchell:dithering=none:apply_dolbyvision=0:colorspace={cs}:color_primaries={prim}:color_trc={trc}:range=tv"
    if crop:
        opts+=":"+":".join(f"crop_{k}={v}" for k,v in zip(("x","y","w","h"),crop))
    if shader:
        opts+=":custom_shader_path="+shader
    cmd=[str(ffmpeg),"-hide_banner","-nostdin","-loglevel","debug","-init_hw_device","vulkan=vk:0","-filter_hw_device","vk",
         "-filter_threads","1","-f","rawvideo","-pixel_format",fmt,"-video_size",f"{w}x{h}","-framerate","24","-i","-",
         "-vf",f"setparams=range=limited:colorspace={cs}:color_primaries={prim}:color_trc={trc},libplacebo={opts}",
         "-frames:v","1","-pix_fmt",fmt,"-threads","1","-f","rawvideo","-"]
    p=subprocess.run(cmd,cwd=cwd,input=payload,capture_output=True,timeout=180,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    log=p.stderr.decode(errors="replace")
    assert p.returncode==0 and "NVIDIA GeForce RTX 5090" in log,log[-3000:]
    dtype=np.dtype("<u2" if hdr else "u1")
    assert len(p.stdout)==ow*oh*3*dtype.itemsize
    return np.frombuffer(p.stdout,dtype=dtype,count=ow*oh).reshape(oh,ow)


def input_pattern(source,crop,signal):
    w,h=source
    hdr=signal=="HDR10"; factor=4 if hdr else 1
    dtype=np.dtype("<u2" if hdr else "u1")
    y=np.full((h,w),32*factor,dtype=dtype)
    x0,y0,cw,ch=crop or (0,0,w,h)
    points=[]
    for qy in (.18,.5,.82):
        for qx in (.18,.5,.82):
            x,yc=round(x0+cw*qx),round(y0+ch*qy)
            radius=max(3,round(min(cw,ch)*.025))
            y[yc-radius:yc+radius+1,x-radius:x+radius+1]=200*factor
            points.append((qx,qy))
    # Inter-marker high frequency content checks that the network is not a no-op.
    x1,x2=x0+cw//4,x0+3*cw//4
    y1,y2=y0+ch//3,y0+ch//3+max(2,ch//50)
    yy,xx=np.indices((y2-y1,x2-x1))
    y[y1:y2,x1:x2]=(80+((xx+yy)%2)*55)*factor
    uv=np.full((h,w),128*factor,dtype=dtype)
    return y.tobytes()+uv.tobytes()*2, points


def centroids(image,points,signal):
    h,w=image.shape; factor=4 if signal=="HDR10" else 1
    result=[]
    for fx,fy in points:
        x,y=round(fx*w),round(fy*h)
        rx,ry=max(8,int(w*.065)),max(8,int(h*.065))
        x0,x1=max(0,x-rx),min(w,x+rx)
        y0,y1=max(0,y-ry),min(h,y+ry)
        patch=image[y0:y1,x0:x1].astype(np.float32)
        weights=np.maximum(patch-120*factor,0)
        assert weights.sum()>0
        result.append((x0+float(np.dot(weights.sum(0),np.arange(x1-x0))/weights.sum()),
                       y0+float(np.dot(weights.sum(1),np.arange(y1-y0))/weights.sum())))
    return np.asarray(result)


def untiled_reference(shader):
    text=shader.decode("ascii")
    off=text.rindex("//!HOOK LUMA")
    head,final=text[:off],text[off:]
    start=final.index("shared float tile[")
    m=re.search(r"vec2 c=\(vec2\(p\).*?vec2 fr=fract\(c\);",final)
    weights=re.search(r"vec4 wx=.*?;vec4 wy=.*?;",final)
    norm=re.search(r"imageStore\(out_image,p,vec4\(clamp\(y\*.*?\);",final)
    bounds=re.search(r"if\(any\(greaterThanEqual\(p,ivec2\(\d+,\d+\)\)\)\)return;",final)
    assert m and weights and norm and bounds
    tail=(
      "void hook(){ivec2 p=ivec2(gl_GlobalInvocationID.xy);"+bounds[0]+"\n"+
      m[0]+"\n"+weights[0]+"\n"+
      "vec4 row;for(int j=0;j<4;j++){ivec2 a=q+ivec2(-1,j-1);"
      "row[j]=dot(vec4(pixel(a),pixel(a+ivec2(1,0)),pixel(a+ivec2(2,0)),pixel(a+ivec2(3,0))),wx);}"
      "float y=dot(row,wy);"+norm[0]+"}\n"
    )
    return (head+final[:start]+tail).encode("ascii")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--ffmpeg",required=True,type=Path)
    ap.add_argument("--report",required=True,type=Path)
    args=ap.parse_args()
    checks=[]
    cases=[
        ("physical-crop-2.1x",(1828,1028),(3840,2160),None),
        ("viewport-crop-2.1x",(1920,1080),(3840,2160),(46,26,1828,1028)),
        ("odd-720p",(1279,719),(2559,1439),None),
        ("portrait",(480,854),(1080,1920),None),
        ("scope",(1920,804),(3840,1608),None),
        ("4k-8k",(3840,2160),(7680,4320),None),
    ]
    with tempfile.TemporaryDirectory(prefix="nscale-pixels-") as tmp:
        cwd=Path(tmp)
        for name,source,target,crop in cases:
            for signal in ("SDR","HDR10"):
                payload,points=input_pattern(source,crop,signal)
                ref=render(args.ffmpeg,cwd,source,target,crop,signal,payload)
                ref_points=centroids(ref,points,signal)
                for profile in ("nscale","nscale-fast"):
                    plan=select(profile,signal,source,target,crop=crop)
                    shader=specialize(plan)
                    (cwd/"candidate.glsl").write_bytes(shader)
                    out=render(args.ffmpeg,cwd,source,target,crop,signal,payload,"candidate.glsl")
                    shift=np.abs(centroids(out,points,signal)-ref_points).max(axis=0)
                    record={"case":name,"signal":signal,"profile":profile,"max_shift_px":shift.tolist(),
                            "network_active":not np.array_equal(out,ref)}
                    record["pass"]=bool(max(shift)<=1.25 and record["network_active"])
                    if signal=="HDR10" and plan.cubic and not plan.exact:
                        (cwd/"untiled.glsl").write_bytes(untiled_reference(shader))
                        independent=render(args.ffmpeg,cwd,source,target,crop,signal,payload,"untiled.glsl")
                        record["untiled_cubic_pixel_identical"]=bool(np.array_equal(out,independent))
                        record["max_cubic_code_error"]=int(np.max(np.abs(out.astype(np.int32)-independent.astype(np.int32))))
                        record["pass"] &= record["max_cubic_code_error"] <= 1
                    checks.append(record)
                    print(record,flush=True)
                    args.report.write_text(json.dumps({"cases":checks},indent=2))
    args.report.write_text(json.dumps({"cases":checks,"count":len(checks),"failures":sum(not c["pass"] for c in checks)},indent=2))
    raise SystemExit(1 if any(not c["pass"] for c in checks) else 0)


if __name__=="__main__":
    main()
