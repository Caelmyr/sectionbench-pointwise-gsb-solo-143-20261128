from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from math import cos, pi, sin
import csv
import numpy as np
from PIL import Image, ImageDraw

from .common import key, list_of, need, nonempty_distinct, number, option, whole
from .context import Export, Reading, View, summary_array
from .geometry import Point, Rect, Transform
from .models import Selection
from .raster import as_rgba, font, gray, heat
from .registration import aligned


@dataclass(frozen=True)
class AngleSample:
    scan: str
    angle: float
    offset: Point

    @classmethod
    def read(cls, raw, view):
        from .common import object_of
        item=object_of(raw,"阶段原照")
        return cls(key(item.get("scan"),"阶段原照"),number(item.get("angle",view.record["angle"]),"转台角",0,359.9999),
                   Point.read(item.get("offset",[0,0]),"视野平移"))

    def transform(self):
        return Transform(((1,0),(0,1)),self.offset)


@dataclass(frozen=True)
class Stage:
    points: list[AngleSample]
    scope: Selection
    minimum: float
    maximum_error: float
    probe_radius: int
    target_threshold: float

    @classmethod
    def read(cls, args, view, peers):
        records=list_of(args.get("frames"),"转台原照",4,16)
        frames=[AngleSample.read(saved,peers[key(saved.get("scan"),"阶段照")]) for saved in records]
        nonempty_distinct([p.scan for p in frames],"转台原照")
        need(all(peers[x.scan].record["lighting"]=="xpl" for x in frames),"转台消光需为正交偏光照片")
        directions={round(p.angle%90,5) for p in frames}
        need(len(directions)>=4,"九十度周期内至少有四个不同记录角")
        return cls(frames,Selection.read(args,view.size,budget=360_000),
                   number(args.get("minimum_modulation",.06),"最低消光信号",.005,.8),
                   number(args.get("maximum_residual",.055),"可接受误差",.005,.4),
                   whole(args.get("radius",4),"点读附近半径",0,35),
                   number(args.get("dark_limit",.2),"近暗判断值",.01,.7))


def _wave(angles: np.ndarray, luminance: np.ndarray, included: np.ndarray):
    measured=angles[included]
    values=luminance[included]
    if included.sum()<4:
        return None
    terms=measured*np.pi/45
    design=np.stack((np.ones_like(terms),np.cos(terms),np.sin(terms)),axis=1)
    if np.linalg.matrix_rank(design)!=3:
        return None
    coefficients=np.linalg.lstsq(design,values,rcond=None)[0]
    center=float(coefficients[0])
    swing=float(np.linalg.norm(coefficients[1:3]))
    phi=float(np.degrees(np.arctan2(coefficients[2],coefficients[1])+pi)/4%90)
    errors=design@coefficients-values
    residual=float(np.sqrt(np.mean(errors**2)))
    return center,swing,phi,residual


def _source_means(view, peers, stage, box: Rect):
    offsets=[]
    averages=[]
    observed=[]
    tile=None
    for frame in stage.points:
        base,pixels,support,rx,ry=aligned(view,peers[frame.scan],
                                           Selection(box,stage.scope.omitted,stage.scope.corrected),frame.transform())
        if tile is None:
            tile=base
        support &= base.where
        n=int(support.sum())
        luma=gray(pixels)
        yy,xx=np.nonzero(support)
        offsets.append({"scan":frame.scan,"angle":frame.angle,"support_count":n,
                        "offset":frame.offset.serial(),"tone":summary_array(luma[support]),
                        "center_file":{"x":round(float(rx[yy[len(yy)//2],xx[len(xx)//2]]),5),
                                       "y":round(float(ry[yy[len(yy)//2],xx[len(xx)//2]]),5)} if n else None})
        averages.append(float(np.median(luma[support])) if n else 0)
        observed.append(n)
    return np.array(averages),np.array(observed),offsets,tile


def _curve(report: dict) -> Image.Image:
    pane=Image.new("RGB",(720,324),(29,42,40))
    draw=ImageDraw.Draw(pane)
    draw.text((26,17),"CROSS POLARIZED INTENSITY / OBSERVED STAGE ANGLES",font=font(16),fill="#cadfcb")
    draw.rectangle((51,54,682,268),outline="#5e786f")
    to_x=lambda a:51+631*a/90
    to_y=lambda c:268-214*np.clip(c,0,1)
    fit=report["fit"]
    if fit:
        phase=fit["extinction"]
        coords=[(to_x(a),to_y(fit["center"]-fit["amplitude"]*cos((a-phase)*pi/45))) for a in range(91)]
        draw.line(coords,width=2,fill="#efbb79")
        x=to_x(phase)
        draw.line((x,53,x,267),fill="#76977b",width=1)
        draw.text((x+5,57),f"{phase:.2f} deg",font=font(12),fill="#bed790")
    for source in report["frames"]:
        if source["tone"]["median"] is None:
            continue
        point=(to_x(source["angle"]%90),to_y(source["tone"]["median"]))
        size=4
        draw.ellipse((point[0]-size,point[1]-size,point[0]+size,point[1]+size),fill="#b7d7bd",outline="#121f1b")
    for angle in (0,15,30,45,60,75,90):
        x=to_x(angle)
        draw.text((x-6,276),str(angle),font=font(13),fill="#cadfcb")
    draw.text((523,302),"degrees modulo 90",font=font(12),fill="#86a499")
    return pane


def _source_table(results: list[dict]) -> Export:
    queue=StringIO()
    writer=csv.writer(queue)
    writer.writerow(["scan","degrees","visible pixels","luma median","luma p10","luma p90","source x","source y"])
    for row in results:
        center=row["center_file"] or {"x":"","y":""}
        writer.writerow([row["scan"],row["angle"],row["support_count"],row["tone"]["median"],
                         row["tone"]["p10"],row["tone"]["p90"],center["x"],center["y"]])
    return Export(queue.getvalue().encode(),"text/csv","stage-exposures.csv","实测转台帧亮度与原像")


def extinction(view: View, peers: dict[str,View], args: dict) -> Reading:
    plan=Stage.read(args,view,peers)
    medians,counts,records,tile=_source_means(view,peers,plan,plan.scope.region)
    visible=counts>=max(4,plan.scope.region.area*.5)
    result=_wave(np.array([p.angle for p in plan.points]),medians,visible)
    report={"scope":plan.scope.region.serial(),"source_model":"periodic 90° intensity",
            "view_count":len(records),"observed_views":int(visible.sum()),"frames":records,"fit":None,
            "dark_threshold":plan.target_threshold}
    if result is None:
        report["status"]="insufficient"
    else:
        center,amplitude,phase,residual=result
        status="readable"
        if amplitude<plan.minimum:
            status="weak"
        elif residual>plan.maximum_error:
            status="inconsistent"
        report.update(status=status,fit={"center":center,"amplitude":amplitude,"extinction":phase,
                      "residual":residual,"predicted_minimum":center-amplitude})
    return Reading(report,{"image":Export.image(_curve(report),"extinction.png","九十度消光曲线"),
                           "scope":Export.image(as_rgba(tile.raw,tile.where),"extinction-zone.png","基图原样框"),
                           "table":_source_table(records)})


def extinction_probe(view: View, peers: dict[str,View], args: dict, point: Point) -> dict:
    plan=Stage.read(args,view,peers)
    need(plan.scope.region.contains(point),"消光点不在采用样区内")
    x,y=int(point.x),int(point.y)
    radius=plan.probe_radius
    area=Rect(max(plan.scope.region.left,x-radius),max(plan.scope.region.top,y-radius),
              min(plan.scope.region.right,x+radius+1),min(plan.scope.region.bottom,y+radius+1))
    mid,counts,rows,_=_source_means(view,peers,plan,area)
    valid=counts>=max(1,area.area*.5)
    fit=_wave(np.array([sample.angle for sample in plan.points]),mid,valid)
    dark=[row["scan"] for row in rows if row["tone"]["median"] is not None and row["tone"]["median"]<=plan.target_threshold]
    return {"source_point":point.serial(),"box":area.serial(),"frames":rows,"dark_frames":dark,
            "state":"observed" if fit is not None else "unknown",
            "extinction_model":{"angle":fit[2],"amplitude":fit[1],"residual":fit[3]} if fit is not None else None}


def stage_composite(view: View, peers: dict[str,View], args: dict) -> Reading:
    plan=Stage.read(args,view,peers)
    path=option(args.get("selection","max"),"叠放方式",("max","min","modulation"))
    masks=[]
    col=[]
    for frame in plan.points:
        tile,pixels,evidence,_,_=aligned(view,peers[frame.scan],plan.scope,frame.transform())
        masks.append(evidence & tile.where)
        col.append(gray(pixels))
    allowed=np.stack(masks)
    levels=np.stack(col)
    low=np.min(np.where(allowed,levels,1),axis=0)
    high=np.max(np.where(allowed,levels,0),axis=0)
    visible=allowed.sum(axis=0)>=whole(args.get("min_frames",3),"最少实拍帧",1,len(allowed))
    values={"max":high,"min":low,"modulation":np.maximum(high-low,0)}[path]
    image=heat(values,visible,0,1,((43,36,68),(46,133,119),(226,225,145),(236,154,83)))
    return Reading({"method":path,"scope":plan.scope.region.serial(),"visible":int(visible.sum()),
                    "each_view_coverage":[int(a.sum()) for a in allowed],
                    "stats":summary_array(values[visible])},
                   {"image":Export.image(image,"polar-contrast.png","偏光强度叠图")})
