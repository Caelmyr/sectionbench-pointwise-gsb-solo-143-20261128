from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from math import sqrt
import csv
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter, uniform_filter

from .common import flag, key, list_of, need, number, object_of, option, whole
from .context import Export, Reading, View, summary_array
from .geometry import Point, Rect, Transform
from .illumination import covered_filter
from .models import Selection
from .raster import as_rgba, font, gray, heat
from .registration import aligned


@dataclass(frozen=True)
class FocusPlan:
    selected: Selection
    cells: int
    scale: float
    supported: float
    sharpness: float
    method: str

    @classmethod
    def read(cls,args,view):
        cells=whole(args.get("cells",5),"聚焦分格数",2,18)
        return cls(Selection.read(args,view.size,min_side=max(16,cells+2),budget=1_500_000),
                   cells,number(args.get("filter",1.1),"局部滤波尺度",.45,4),
                   number(args.get("minimum_visible",.75),"最少可见份额",.35,1),
                   number(args.get("threshold",.02),"通过锐度限",.001,.3),
                   option(args.get("metric","gradient"),"锐度读法",("gradient","laplace","edge-span")))


def derivatives(values: np.ndarray, visible: np.ndarray, cfg: FocusPlan):
    local,source=covered_filter(values,visible,cfg.scale)
    if cfg.method=="laplace":
        deriv=np.abs(gaussian_filter(local,cfg.scale,order=(0,2))+gaussian_filter(local,cfg.scale,order=(2,0)))
    elif cfg.method=="edge-span":
        extent=2*int(cfg.scale+1)+1
        deriv=maximum_filter(local,size=extent)-minimum_filter(local,size=extent)
    else:
        dx=gaussian_filter(local,cfg.scale,order=(0,1))
        dy=gaussian_filter(local,cfg.scale,order=(1,0))
        deriv=np.hypot(dx,dy)
    density=uniform_filter(visible.astype(np.float32),size=5,mode="nearest")
    sample=visible&(source>.91)&(density>.91)
    return deriv,sample


def _sites(scope: Rect, mask: np.ndarray, response: np.ndarray, cfg: FocusPlan):
    windows=[]
    for row,col,part in scope.partition(cfg.cells,cfg.cells):
        area=np.s_[part.top-scope.top:part.bottom-scope.top,part.left-scope.left:part.right-scope.left]
        found=mask[area]
        intensity=response[area]
        value=int(found.sum())
        fraction=value/part.area
        score=float(np.sqrt(np.mean(intensity[found]**2))) if value else None
        if fraction<cfg.supported:
            status="unreadable"
        elif score<cfg.sharpness:
            status="soft"
        else:
            status="credible"
        windows.append({"name":f"{chr(65+row)}{col+1}","scope":part.serial(),
                        "observed":value,"expected":part.area,"coverage":round(fraction,6),
                        "score":round(score,8) if score is not None else None,"status":status,
                        "distribution":summary_array(intensity[found])})
    return windows


def _focus_overlay(photo,scope,grid):
    out=photo.convert("RGBA")
    layer=Image.new("RGBA",out.size)
    draw=ImageDraw.Draw(layer)
    palette={"credible":(142,201,149),"soft":(230,172,86),"unreadable":(210,80,94)}
    for item in grid:
        rect=Rect(**item["scope"])
        x,y=rect.left-scope.left,rect.top-scope.top
        tint=palette[item["status"]]
        draw.rectangle((x,y,x+rect.width-1,y+rect.height-1),fill=(*tint,22),outline=(*tint,240),width=1)
        draw.text((x+4,y+6),item["name"],font=font(11),fill=tint,stroke_width=1,stroke_fill="#344943")
    return Image.alpha_composite(out,layer)


def focus(view: View,args: dict) -> Reading:
    cfg=FocusPlan.read(args,view)
    tile=view.plane(cfg.selected)
    signal,sample=derivatives(gray(tile.rgb),tile.where,cfg)
    fields=_sites(tile.region,sample,signal,cfg)
    counts={stage:sum(row["status"]==stage for row in fields) for stage in ("unreadable","soft","credible")}
    shifted=heat(signal,sample,0,max(.01,cfg.sharpness*4),
                 ((32,44,65),(67,101,104),(170,181,112),(239,172,113)))
    map=_focus_overlay(as_rgba(tile.raw,tile.raw_support),tile.region,fields)
    return Reading({"scope":tile.region.serial(),"metric":cfg.method,"focus_cells":fields,"status_counts":counts,
                    "limit":cfg.sharpness,"evidence_pixels":int(sample.sum())},
                   {"image":Export.image(map,"focus-field.png","格内聚焦与覆盖"),
                    "detail":Export.image(shifted,"focus-signal.png","原样纹理锐度")})


@dataclass(frozen=True)
class FocusFrame:
    scan: str
    depth: float
    transform: Transform

    @classmethod
    def read(cls,data,peers):
        args=object_of(data,"焦层照片")
        scan=key(args.get("scan"),"焦层照片")
        need(scan in peers,"焦层照片不在当前岩片")
        z=number(args.get("depth"),"焦面高度差 μm",-2000,2000)
        offset=Point.read(args.get("offset",[0,0]),"对照位移")
        return cls(scan,z,Transform(((1,0),(0,1)),offset))


def _center_field(values,visible,scope):
    y0,x0=scope.height//4,scope.width//4
    zone=np.s_[y0:scope.height-y0,x0:scope.width-x0]
    chosen=values[zone][visible[zone]]
    total=int(visible[zone].size)
    return float(np.sqrt(np.mean(chosen**2))) if len(chosen) else None,len(chosen),total


def focus_sweep(view: View, peers: dict[str,View], args: dict) -> Reading:
    cfg=FocusPlan.read(args,view)
    photos=[FocusFrame.read(row,peers) for row in list_of(args.get("frames"),"焦层原照",2,12)]
    need(len({row.scan for row in photos})==len(photos) and len({row.depth for row in photos})==len(photos),"焦层原照或高度重复")
    photos.sort(key=lambda row:row.depth)
    rows=[]
    for profile in photos:
        base,art,support,_,_=aligned(view,peers[profile.scan],cfg.selected,profile.transform)
        source=base.where&support
        response,available=derivatives(gray(art),source,cfg)
        rating,observed,nominal=_center_field(response,available,base.region)
        rows.append({"scan":profile.scan,"depth_um":profile.depth,"rms":rating,
                     "center_pixels":observed,"center_available":nominal,
                     "passed":observed>=nominal*cfg.supported})
    good=[item for item in rows if item["passed"]]
    winner=max(good,key=lambda row:row["rms"]) if good else None
    output=Image.new("RGB",(670,314),(34,45,41))
    draw=ImageDraw.Draw(output)
    draw.rectangle((50,45,643,239),outline="#8ca18a")
    biggest=max([row["rms"] or 0 for row in rows]+[.001])
    start,stop=photos[0].depth,photos[-1].depth
    dots=[]
    for row in rows:
        x=55+580*(row["depth_um"]-start)/(stop-start)
        y=236-178*(row["rms"] or 0)/biggest
        if row["passed"]:
            dots.append((x,y))
        power="#acd391" if row["passed"] else "#e28c73"
        draw.ellipse((x-5,y-5,x+5,y+5),fill=power)
        draw.text((x-12,247),f"{row['depth_um']:g}",fill="#c9d5af",font=font(11))
        if row==winner:
            draw.text((x-12,y-23),"best observed",fill="#e9c78a",font=font(12))
    if len(dots)>1:
        draw.line(dots,fill="#a4bd99",width=1)
    draw.text((49,14),"CENTER FIELD SHARPNESS AT RECORDED FOCUS STEPS",font=font(15),fill="#c8d8c2")
    draw.text((474,282),"relative depth / um",font=font(12),fill="#a4ba9e")
    stream=StringIO(newline="")
    writer=csv.writer(stream)
    writer.writerow(["scan","relative focus um","observed central pixels","nominal pixels","sharpness RMS","accepted"])
    for row in rows:
        writer.writerow([row["scan"],row["depth_um"],row["center_pixels"],row["center_available"],row["rms"],row["passed"]])
    return Reading({"scope":cfg.selected.region.serial(),"frames":rows,"best_observed":winner,
                    "method":cfg.method,"coverage_limit":cfg.supported},
                   {"image":Export.image(output,"focus-sweep.png","焦层中心局部清晰度"),
                    "table":Export(stream.getvalue().encode(),"text/csv","focus-readings.csv","焦层原拍读数")})
