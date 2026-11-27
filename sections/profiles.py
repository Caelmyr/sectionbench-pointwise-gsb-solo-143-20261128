from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from math import ceil
import csv
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

from .common import flag, need, number, option, whole
from .context import Export, Reading, View, summary_array
from .geometry import Path, Point, Rect, project_lengths
from .models import RegionMark, Selection
from .raster import as_rgba, font, gray, read_pixels


@dataclass(frozen=True)
class TracePlan:
    path: Path
    step: float
    width: int
    threshold: float
    cutoff: float
    correction: bool

    @classmethod
    def read(cls, args, view):
        path=Path.read(args.get("points"),view.size,"视野测线")
        third=number(args.get("step",4),"取样间距",.5,600)
        width=whole(args.get("width",1),"平行取样宽",1,41)
        return cls(path,third,width,number(args.get("level",.34),"强度分界",0,1),
                   number(args.get("cutoff",.65),"有效采点份额",.2,1),
                   flag(args.get("corrected",True),"采用照明修正"))

    def padded(self, size: tuple[int,int]) -> Rect:
        route=self.path.bounds()
        slack=ceil(self.width/2)+2
        rect=Rect(max(0,route.left-slack),max(0,route.top-slack),min(size[0],route.right+slack),min(size[1],route.bottom+slack))
        need(rect.area<=4_500_000,"测线所跨的图像范围太大")
        return rect


def _physical_positions(view: View, path: Path, at: np.ndarray) -> np.ndarray | None:
    ruler=view.calibration()
    if not ruler:
        return None
    seen=np.r_[0,np.cumsum(path.lengths())]
    corrected=np.r_[0,np.cumsum(project_lengths(ruler.transform,path))]
    return np.interp(at,seen,corrected)


def _hits(data: list[dict], minimum: float) -> list[dict]:
    pending=[]
    rows=[]
    state=None
    for reading in data:
        pick="unobserved" if reading["luma"] is None else             "low" if reading["luma"]<minimum else "high"
        if pick!=state and pending:
            rows.append(_run(state,pending))
            pending=[]
        pending.append(reading)
        state=pick
    if pending:
        rows.append(_run(state,pending))
    return rows


def _run(state: str, cells: list[dict]) -> dict:
    return {"type":state,"start_px":cells[0]["distance_px"],"end_px":cells[-1]["distance_px"],
            "start_um":cells[0]["distance_um"],"end_um":cells[-1]["distance_um"],
            "sample_count":len(cells),"first":cells[0]["point"],"last":cells[-1]["point"]}


def _line_draw(tile, plan, result) -> Image.Image:
    source=as_rgba(tile.raw,tile.raw_support).convert("RGBA")
    overlay=Image.new("RGBA",source.size)
    pen=ImageDraw.Draw(overlay)
    points=[tile.region.local(p).tuple() for p in plan.path.points]
    pen.line(points,fill=(239,175,78,235),width=2)
    for i,point in enumerate(points,1):
        x,y=point
        pen.ellipse((x-3,y-3,x+3,y+3),fill="#f1dd9b",outline="#39433c",width=1)
        pen.text((x+7,y+1),str(i),font=font(10),fill="#f1dd9b",stroke_width=1,stroke_fill="#39433c")
    for row in result:
        if row["luma"] is not None:
            continue
        q=tile.region.local(Point.read(row["point"]))
        pen.point((q.x,q.y),fill="#fc5757")
    return Image.alpha_composite(source,overlay)


def _chart(data: list[dict], threshold: float) -> Image.Image:
    w,h=800,276
    out=Image.new("RGB",(w,h),(35,49,46))
    draw=ImageDraw.Draw(out)
    f=font(13)
    draw.text((20,12),"LINE PROFILE   /   WHERE ORIGINAL PIXELS SUPPORT THE READ",font=f,fill="#c6dcca")
    end=max(data[-1]["distance_px"],1)
    top,bottom=42,216
    draw.rectangle((45,top,775,bottom),outline="#5e7770")
    marker=bottom-threshold*(bottom-top)
    draw.line((45,marker,775,marker),fill="#765b48",width=1)
    segment=[]
    for row in data:
        if row["luma"] is None:
            if len(segment)>1:
                draw.line(segment,fill="#f2b779",width=2)
            segment=[]
        else:
            segment.append((45+730*row["distance_px"]/end,bottom-row["luma"]*(bottom-top)))
    if len(segment)>1:
        draw.line(segment,fill="#f2b779",width=2)
    draw.text((40,231),"0",font=f,fill="#c4d1b9")
    draw.text((711,231),f"{end:.2f} px",font=f,fill="#c4d1b9")
    physical=data[-1]["distance_um"]
    if physical is not None:
        draw.text((610,252),f"{physical:.2f} um",font=f,fill="#afd8bf")
    return out


def _trace_table(rows: list[dict]) -> Export:
    output=StringIO(newline="")
    writer=csv.writer(output)
    writer.writerow(["source X","source Y","distance px","distance um","luma","red","green","blue","coverage"])
    for row in rows:
        point=row["point"]
        rgb=row["rgb"] if row["rgb"] is not None else (None,None,None)
        writer.writerow([point["x"],point["y"],row["distance_px"],row["distance_um"],row["luma"],*rgb,row["fraction"]])
    return Export(output.getvalue().encode("utf-8"),"text/csv","microscope-trace.csv","测线距离值和原点")


def measure(view: View, args: dict) -> Reading:
    plan=TracePlan.read(args,view)
    scope=plan.padded(view.size)
    tile=view.plane(Selection(scope,(),plan.correction))
    at,xs,ys=plan.path.sample(plan.step)
    xm,ym=xs-tile.region.left,ys-tile.region.top
    vx=np.gradient(xs)
    vy=np.gradient(ys)
    speed=np.maximum(np.hypot(vx,vy),1e-8)
    offsets=np.linspace(-(plan.width-1)/2,(plan.width-1)/2,plan.width)
    columns=xm[None,:]-offsets[:,None]*vy[None,:]/speed
    rows=ym[None,:]+offsets[:,None]*vx[None,:]/speed
    raw,good=read_pixels(tile.rgb,tile.where,columns,rows)
    labels=np.divide((raw*good[...,None]).sum(axis=0),np.maximum(good.sum(axis=0),1)[:,None])
    band_mask=good.mean(axis=0)>=(plan.cutoff-1e-9)
    physical=_physical_positions(view,plan.path,at)
    tone=gray(labels)
    output=[]
    for i,(x,y) in enumerate(zip(xs,ys)):
        rated=bool(band_mask[i])
        output.append({"point":{"x":round(float(x),5),"y":round(float(y),5)},
                       "distance_px":round(float(at[i]),6),"distance_um":round(float(physical[i]),6) if physical is not None else None,
                       "luma":round(float(tone[i]),6) if rated else None,
                       "rgb":[round(float(v),3) for v in labels[i]] if rated else None,
                       "fraction":round(float(good[:,i].mean()),6)})
    measured=summary_array(tone[band_mask])
    limit=_hits(output,plan.threshold)
    report={"measurements":output,"path":plan.path.serial(),"bands":limit,"summary":measured,
            "samples":len(output),"missing":len(output)-int(band_mask.sum()),
            "length_px":output[-1]["distance_px"],"length_um":output[-1]["distance_um"],"width":plan.width}
    return Reading(report,{"image":Export.image(_line_draw(tile,plan,output),"trace.png","原图测线"),
                           "chart":Export.image(_chart(output,plan.threshold),"profile.png","原像强度曲线"),
                           "table":_trace_table(output)})


def _inside_line(mask: np.ndarray, path: Path, bounds: Rect, step: float):
    at,x,y=path.sample(step)
    x=np.clip(np.rint(x-bounds.left).astype(int),0,bounds.width-1)
    y=np.clip(np.rint(y-bounds.top).astype(int),0,bounds.height-1)
    return at,mask[y,x]


def intersections(view: View, args: dict) -> Reading:
    raw=TracePlan.read(args,view)
    regions=view.shape_marks()
    tile=view.plane(Selection(raw.padded(view.size),(),False))
    distances,available=_inside_line(tile.where,raw.path,tile.region,raw.step)
    material=option(args.get("material","mineral"),"交切的标注类",
                    ("mineral","void","rim","opaque","control"))
    labels=[]
    for item,mark in regions:
        if mark.material!=material:
            continue
        distances,membership=_inside_line(mark.mask(tile.region),raw.path,tile.region,raw.step)
        hits=membership&available
        transitions=np.flatnonzero(np.diff(np.r_[False,hits,False]))
        spans=[]
        for lo,hi in zip(transitions[::2],transitions[1::2]):
            spans.append({"from_px":round(float(distances[lo]),6),"to_px":round(float(distances[hi-1]),6),
                          "samples":int(hi-lo)})
        if spans:
            labels.append({"label":item["label"],"id":item["id"],"segments":spans,
                           "sample_integral_px":round(sum(row["to_px"]-row["from_px"] for row in spans),6)})
    shapes=view.image_with_marks().crop(tile.region.tuple())
    draw=ImageDraw.Draw(shapes)
    draw.line(tuple(tile.region.local(p).tuple() for p in raw.path.points),fill="#e6bc5d",width=2)
    scale=view.calibration()
    return Reading({"path":raw.path.serial(),"scope":tile.region.serial(),"intersections":labels,
                    "total_labels":len(labels),"measured_points":int(available.sum()),
                    "unobserved_points":len(available)-int(available.sum()),
                    "physical_length":sum(project_lengths(scale.transform,raw.path)) if scale else None},
                   {"image":Export.image(shapes,"intercepts.png","分区切线地图")})
