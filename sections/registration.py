from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from math import ceil
import csv
import numpy as np
from PIL import Image, ImageDraw

from .common import key, list_of, need, number, object_of, option, whole
from .context import Export, Reading, Tile, View, summary_array
from .geometry import Point, Rect, Transform, fit_affine
from .models import Selection
from .raster import as_rgba, color_lab, font, gray, heat, read_pixels


@dataclass(frozen=True)
class Tie:
    first: Point
    second: Point
    label: str

    @classmethod
    def read(cls, raw, first, second, i):
        item=object_of(raw,"对齐点")
        a=Point.read(item.get("reference"),"基准图点")
        b=Point.read(item.get("repeat"),"对照图点")
        need(a.inside(*first) and b.inside(*second),"对齐点不能画出照片外")
        return cls(a,b,str(item.get("name") or f"T{i}")[:32])

    def serial(self) -> dict:
        return {"reference":self.first.serial(),"repeat":self.second.serial(),"name":self.label}


@dataclass(frozen=True)
class Alignment:
    view: str
    selection: Selection
    marks: tuple[Tie,...]
    tone: str
    blend: float
    tolerable: float
    stripes: int

    @classmethod
    def read(cls,args: dict,first: View,second: View) -> Alignment:
        mode=option(args.get("model","translation"),"对齐方式",("translation","similarity","affine"))
        minimum={"translation":1,"similarity":2,"affine":3}[mode]
        source=list_of(args.get("ties"),"参照点对",minimum,36)
        ties=tuple(Tie.read(item,first.size,second.size,pos) for pos,item in enumerate(source,1))
        return cls(mode,Selection.read(args,first.size,budget=1_500_000),ties,
                   option(args.get("output","overlay"),"输出图",("overlay","difference","alternate","support")),
                   number(args.get("blend",.5),"叠加透明度",0,1),
                   number(args.get("tolerance",2.5),"像素误差限",.01,100),
                   whole(args.get("checker",42),"棋盘宽度",4,200))


def _native(view: View, p: Point) -> bool:
    from .context import sample_point
    return sample_point(view,p,1,False)["evidence"]=="observed"


def _tie_estimates(plan: Alignment, main: View, other: View):
    usable=[tie for tie in plan.marks if _native(main,tie.first) and _native(other,tie.second)]
    minimum={"translation":1,"similarity":2,"affine":3}[plan.view]
    need(len(usable)>=minimum,"拍到原图的对应点不足")
    transform,distances=fit_affine([q.first for q in usable],[q.second for q in usable],plan.view)
    if any(v>plan.tolerable for v in distances) and len(usable)>minimum:
        retained=[item for item,diff in zip(usable,distances) if diff<=plan.tolerable]
        if len(retained)>=minimum:
            transform,distances=fit_affine([q.first for q in retained],[q.second for q in retained],plan.view)
    quality=[]
    for item in plan.marks:
        reading=transform.point(item.first)
        worked=item in usable
        error=reading.distance(item.second)
        quality.append({**item.serial(),"predicted":reading.serial(),"visible_in_both":worked,
                        "error_px":round(error,6),
                        "usable":worked and error<=plan.tolerable})
    need(sum(row["usable"] for row in quality)>=minimum,"符合误差限的对应点不足")
    return transform,quality


def _secondary(other: View, xs, ys, selection: Selection):
    region=None
    if np.any((xs>=0)&(ys>=0)&(xs<other.size[0])&(ys<other.size[1])):
        region=Rect(max(0,int(xs.min()//1)-1),max(0,int(ys.min()//1)-1),
                    min(other.size[0],int(ceil(xs.max()))+2),min(other.size[1],int(ceil(ys.max()))+2))
    if not region or region.width<=0 or region.height<=0:
        return np.zeros((*xs.shape,3),dtype=float),np.zeros(xs.shape,dtype=bool)
    need(region.area<=5_000_000,"对照投影超出像素预算")
    tile=other.plane(Selection(region,(),selection.corrected))
    return read_pixels(tile.rgb,tile.where,xs-region.left,ys-region.top)


def aligned(main: View, other: View, scope: Selection, transform: Transform):
    left=main.plane(scope)
    x,y=scope.region.centers()
    rx,ry=transform.apply(x,y)
    second,support=_secondary(other,rx,ry,scope)
    return left,second,support,rx,ry


def _colored_overlay(plan: Alignment, base: Tile, secondary: np.ndarray, covered: np.ndarray,
                     differences: np.ndarray) -> Image.Image:
    overlap=base.where&covered
    one=base.where&~covered
    two=~base.where&covered
    if plan.tone=="difference":
        picture=heat(differences,overlap,0,28,((51,86,78),(148,175,103),(241,165,77),(177,65,67)))
        pixels=np.asarray(picture).copy()
        pixels[one]=(174,139,92,255)
        pixels[two]=(72,155,163,255)
        return Image.fromarray(pixels)
    if plan.tone=="support":
        rgb=np.zeros((*covered.shape,3))
        rgb[overlap]=(126,191,137)
        rgb[one]=(198,143,78)
        rgb[two]=(83,169,192)
        return as_rgba(rgb,base.where|covered)
    show=np.zeros_like(secondary)
    show[base.where]=base.rgb[base.where]
    show[two]=secondary[two]
    if plan.tone=="alternate":
        gx,gy=np.mgrid[:base.region.height,:base.region.width]
        chosen=overlap&((gx//plan.stripes+gy//plan.stripes)%2==1)
        show[chosen]=secondary[chosen]
    else:
        show[overlap]=base.rgb[overlap]*(1-plan.blend)+secondary[overlap]*plan.blend
    return as_rgba(show,base.where|covered)


def _ties_file(quality: list[dict]) -> Export:
    out=StringIO(newline="")
    writer=csv.writer(out)
    writer.writerow(["point","reference x","reference y","observed x","observed y","predicted x",
                     "predicted y","error px","accepted"])
    for p in quality:
        a=p["reference"]
        b=p["repeat"]
        c=p["predicted"]
        writer.writerow([p["name"],a["x"],a["y"],b["x"],b["y"],c["x"],c["y"],p["error_px"],p["usable"]])
    return Export(out.getvalue().encode(),"text/csv","ties.csv","对齐点残差")


def compare(main: View, other: View, args: dict) -> Reading:
    plan=Alignment.read(args,main,other)
    transform,quality=_tie_estimates(plan,main,other)
    tile,b,available,_,_=aligned(main,other,plan.selection,transform)
    common=tile.where&available
    difference=np.zeros(common.shape)
    if common.any():
        diff=color_lab(np.clip(tile.rgb[common],0,255))-color_lab(np.clip(b[common],0,255))
        difference[common]=np.linalg.norm(diff,axis=-1)
    shown=_colored_overlay(plan,tile,b,available,difference)
    for pair in quality:
        p=Point.read(pair["reference"])
        if not tile.region.contains(p):
            continue
        x,y=tile.region.local(p).tuple()
        color="#cce5b6" if pair["usable"] else "#ef98a6"
        draw=ImageDraw.Draw(shown)
        draw.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2)
        draw.text((x+6,y+4),pair["name"],font=font(11),fill=color)
    report={"scope":tile.region.serial(),"repeat":other.identity,"model":plan.view,
            "transform":transform.serial(),"sources":quality,"coverage":
            {"intersection":int(common.sum()),"base_only":int((tile.where&~available).sum()),
             "repeat_only":int((available&~tile.where).sum()),"missing":int((~(tile.where|available)).sum())},
            "delta_e":summary_array(difference[common]),"angle":other.record["angle"],"style":plan.tone}
    return Reading(report,{"image":Export.image(shown,"aligned.png","同场对照图"),"ties":_ties_file(quality)})


def point_check(main: View, other: View, report: dict, raw) -> dict:
    from .context import sample_point
    point=Point.read(raw,"对齐图点")
    rect=Rect.read(report["scope"] if "scope" in report else report["selection"]["region"],main.size)
    need(rect.contains(point),"点在已对齐视野之外")
    tran=Transform.read(report["transform"])
    target=tran.point(point)
    reference=sample_point(main,point,2,True)
    compare=sample_point(other,target,2,True) if target.inside(*other.size) else None
    if not compare or not all(p["color"] is not None for p in (reference,compare)):
        return {"reference":reference,"repeat":compare,"predicted":target.serial(),"state":"unsupported","delta_e":None}
    lab_a=color_lab(np.array(reference["color"]))
    lab_b=color_lab(np.array(compare["color"]))
    return {"reference":reference,"repeat":compare,"predicted":target.serial(),"state":"observed",
            "delta_e":round(float(np.linalg.norm(lab_a-lab_b)),6)}


def direct_compare(main: View, other: View, args: dict) -> Reading:
    depth=number(args.get("tolerance",.12),"亮度差界",0,1)
    area=Selection.read(args,main.size,budget=1_500_000)
    left_shift=number(args.get("dx",0),"横移像素",-500,500)
    top_shift=number(args.get("dy",0),"纵移像素",-500,500)
    tran=Transform(((1,0),(0,1)),Point(left_shift,top_shift))
    block,other_rgb,covered,_,_=aligned(main,other,area,tran)
    overlap=block.where&covered
    a=gray(block.rgb)
    b=gray(other_rgb)
    difference=b-a
    support=np.stack((np.maximum(-difference,0),np.maximum(1-abs(difference),0),np.maximum(difference,0)),axis=-1)
    output=np.array([(234,160,120),(61,105,80),(89,187,218)])
    values=np.clip(support@output,0,255)
    plane=as_rgba(values,overlap)
    changed=(abs(difference)>=depth)&overlap
    report={"repeat":other.identity,"selection":area.serial(),"intersection":int(overlap.sum()),
            "only_base":int((block.where&~covered).sum()),"only_repeat":int((~block.where&covered).sum()),
            "shift":{"dx":left_shift,"dy":top_shift},"threshold":depth,
            "positive":int(((difference>0)&changed).sum()),"negative":int(((difference<0)&changed).sum()),
            "delta":summary_array(difference[overlap]),"transform":tran.serial()}
    return Reading(report,{"image":Export.image(plane,"difference.png","有双实证的亮差")})
