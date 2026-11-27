from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
import csv
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, label, find_objects, uniform_filter

from .common import flag, need, number, option, whole
from .context import Export, Reading, Tile, View, summary_array
from .geometry import Rect
from .models import Selection
from .raster import as_rgba, gray, heat, font, masked_preview


@dataclass(frozen=True)
class Diagnostics:
    selection: Selection
    rows: int
    columns: int
    dark: float
    white: float
    local: float
    detail_radius: float

    @classmethod
    def read(cls, args, view):
        rows=whole(args.get("rows",4),"格行数",2,24)
        columns=whole(args.get("columns",5),"格列数",2,24)
        sample=Selection.read(args,view.size,min_side=max(8,rows,columns),budget=1_500_000)
        dark=number(args.get("dark",.035),"暗端",0,.4)
        white=number(args.get("white",.97),"亮端",.6,1)
        local=number(args.get("minimum_local",.09),"最低纹理对比",0,1)
        detail=number(args.get("detail_radius",2.5),"局部比较半径",.5,18)
        return cls(sample,rows,columns,dark,white,local,detail)


def covered_filter(values: np.ndarray, source: np.ndarray, scale: float) -> tuple[np.ndarray,np.ndarray]:
    support=gaussian_filter(source.astype(np.float32),scale,mode="nearest")
    recorded=gaussian_filter(np.where(source,values,0),scale,mode="nearest")
    return recorded/np.maximum(support,1e-7),support


def _zone_report(box: Rect, plane: Tile, config: Diagnostics, detail: np.ndarray) -> dict:
    x0,y0=box.left-plane.region.left,box.top-plane.region.top
    area=np.s_[y0:y0+box.height,x0:x0+box.width]
    observed=plane.where[area]
    values=gray(plane.rgb[area])[observed]
    info=summary_array(values)
    coverage=len(values)/box.area
    dark_frac,bright_frac,texture=None,None,None
    decisions=[]
    if len(values):
        dark_frac=float((values<config.dark).mean())
        bright_frac=float((values>config.white).mean())
        texture=float(np.median(detail[area][observed]))
        if dark_frac>.15:
            decisions.append("dark-limit")
        if bright_frac>.15:
            decisions.append("bright-limit")
        if info["p90"]-info["p10"]<config.local:
            decisions.append("weak-contrast")
    if coverage<.96:
        decisions.append("uncovered")
    return {"source":box.serial(),"coverage":round(coverage,6),"dark_fraction":dark_frac,
            "bright_fraction":bright_frac,"texture":texture,"tones":info,"warnings":decisions}


def _preview(plane: Tile, cells: list[dict]) -> Image.Image:
    base=masked_preview(as_rgba(plane.raw,plane.raw_support),plane.where)
    overlay=Image.new("RGBA",base.size)
    draw=ImageDraw.Draw(overlay)
    for item in cells:
        box=item["source"]
        origin=(box["left"]-plane.region.left,box["top"]-plane.region.top)
        edge=(box["right"]-plane.region.left-1,box["bottom"]-plane.region.top-1)
        color=(248,163,70) if item["warnings"] else (126,217,183)
        draw.rectangle((origin,edge),outline=color,fill=(*color,30),width=1)
        draw.text((origin[0]+3,origin[1]+3),item["label"],font=font(13),fill=color,stroke_width=1,stroke_fill="#24332f")
    return Image.alpha_composite(base.convert("RGBA"),overlay)


def _table(cells: list[dict]) -> Export:
    stream=StringIO(newline="")
    writer=csv.writer(stream)
    writer.writerow(["cell","left","top","right","bottom","visible_fraction","black_clipped","white_clipped",
                     "texture","median","issues"])
    for cell in cells:
        b=cell["source"]
        writer.writerow([cell["label"],b["left"],b["top"],b["right"],b["bottom"],cell["coverage"],
                         cell["dark_fraction"],cell["bright_fraction"],cell["texture"],cell["tones"]["median"],
                         "|".join(cell["warnings"])])
    return Export(stream.getvalue().encode("utf-8"),"text/csv","illumination-cells.csv","分格量读")


def check(view: View, args: dict) -> Reading:
    config=Diagnostics.read(args,view)
    tile=view.plane(config.selection)
    values=gray(tile.rgb)
    background,support=covered_filter(values,tile.where,config.detail_radius)
    detail=np.where(support>.65,abs(values-background),0)
    cells=[]
    for r,c,rect in tile.region.partition(config.rows,config.columns):
        cell=_zone_report(rect,tile,config,detail)
        cells.append({"label":f"{chr(65+r)}{c+1}",**cell})
    actual=values[tile.where]
    count=np.histogram(actual,bins=40,range=(0,1))[0]
    warnings={kind:sum(kind in row["warnings"] for row in cells)
              for kind in ("uncovered","dark-limit","bright-limit","weak-contrast")}
    report={"scope":tile.region.serial(),"cells":cells,"histogram":count.tolist(),"overall":summary_array(actual),
            "area_pixels":tile.region.area,"visible_pixels":tile.available,"warnings":warnings}
    outputs={"image":Export.image(_preview(tile,cells),"illumination.png","照明与实底地图"),
             "table":_table(cells)}
    return Reading(report,outputs)


@dataclass(frozen=True)
class Corrections:
    scope: Selection
    radius: float
    result: str
    level: float
    contrast: float
    minimum_area: int

    @classmethod
    def read(cls, args, view):
        return cls(Selection.read(args,view.size,min_side=18,budget=1_500_000),
                   number(args.get("background_radius",16),"平场半径",3,80),
                   option(args.get("mode","gain"),"校正策略",("gain","subtract","evidence")),
                   number(args.get("reference_level",.6),"整体参考亮度",.15,.9),
                   number(args.get("min_contrast",.12),"显著不均阈",.02,.6),
                   whole(args.get("min_area",20),"最少异常像素",2,10000))


def _detail_regions(mask: np.ndarray, residue: np.ndarray, tile: Tile, minimum: int) -> list[dict]:
    components,num=label(mask,structure=np.ones((3,3)))
    boxes=find_objects(components)
    data=[]
    for i,box in enumerate(boxes,1):
        if box is None:
            continue
        choose=components[box]==i
        size=int(choose.sum())
        if size<minimum:
            continue
        yy,xx=box
        core=residue[box][choose]
        data.append({"pixels":size,"residual":summary_array(core),"source":
                     Rect(tile.region.left+xx.start,tile.region.top+yy.start,
                          tile.region.left+xx.stop,tile.region.top+yy.stop).serial()})
    return sorted(data,key=lambda row:-row["pixels"])[:70]


def flatten(view: View, args: dict) -> Reading:
    config=Corrections.read(args,view)
    tile=view.plane(config.scope)
    original=gray(tile.rgb)
    local,density=covered_filter(original,tile.where,config.radius)
    available=tile.where&(density>=.48)
    shades=as_rgba(tile.rgb,tile.where)
    residual=original-local
    if config.result=="gain":
        ratio=np.clip(config.level/np.maximum(local,.06),.33,2.8)
        corrected=tile.rgb*ratio[...,None]
        picture=as_rgba(corrected,available)
    elif config.result=="subtract":
        lift=(config.level-local)*255
        corrected=tile.rgb+lift[...,None]
        picture=as_rgba(corrected,available)
    else:
        picture=heat(local,available,0,1,((42,37,72),(51,128,127),(253,228,133)))
    report={"view_mode":config.result,"region":tile.region.serial(),
            "visible":int(tile.where.sum()),"sufficient_reference":int(available.sum()),
            "reference_gray":summary_array(local[available]),
            "before":summary_array(original[available]),
            "unusual":_detail_regions((abs(residual)>=config.contrast)&available,residual,tile,config.minimum_area)}
    if config.result!="evidence":
        report["after"]=summary_array(gray(np.clip(corrected,0,255))[available])
    return Reading(report,{"image":Export.image(picture,"flat-field.png","平场结果"),
                           "original":Export.image(shades,"source-field.png","原样对照")})


def from_patch(view: View, args: dict) -> dict:
    focus=Rect.read(args.get("patch"),view.size,"空白参考区",8,550_000)
    tile=view.plane(Selection(focus,(),False))
    need(tile.fraction()>.8,"参考区实拍覆盖不足")
    valid=tile.rgb[tile.where]
    channel=np.median(valid,axis=0)/255
    target=number(args.get("target",.63),"输出参考亮度",.2,.9)
    need(float(channel.min())>.09,"参考区过暗，不能稳定校光")
    gains=np.clip(target/channel,.1,8)
    return {"source":focus.serial(),"reference_rgb":[float(v) for v in channel],
            "gains":[round(float(v),8) for v in gains],"gamma":[1,1,1],"black":0,"white":1}


def histogram(view: View, args: dict) -> Reading:
    selection=Selection.read(args,view.size,budget=1_500_000)
    tile=view.plane(selection)
    levels=whole(args.get("levels",32),"分箱数",8,128)
    balance=option(args.get("channel","luma"),"通道",("luma","red","green","blue"))
    values=gray(tile.rgb) if balance=="luma" else tile.rgb[...,{"red":0,"green":1,"blue":2}[balance]]/255
    hist,edges=np.histogram(values[tile.where],bins=levels,range=(0,1))
    page=Image.new("RGB",(760,263),(35,47,45))
    pen=ImageDraw.Draw(page)
    pen.text((32,19),f"{balance.upper()} / {tile.available} observed",font=font(16),fill="#c8ddc9")
    tallest=max(1,int(hist.max()))
    for i,count in enumerate(hist):
        first=36+i*688/levels
        last=36+(i+1)*688/levels-1
        top=225-count*165/tallest
        pen.rectangle((first,top,last,225),fill="#e5ae72")
    for rank in (0,.25,.5,.75,1):
        x=36+rank*688
        pen.line((x,227,x,232),fill="#a8c5b2")
        pen.text((x-9,235),str(rank),font=font(12),fill="#a8c5b2")
    areas=[{"from":float(a),"to":float(b),"count":int(n)} for a,b,n in zip(edges,edges[1:],hist)]
    return Reading({"channel":balance,"observed":tile.available,"coverage":round(tile.fraction(),6),
                    "distribution":areas,"range":summary_array(values[tile.where])},
                   {"image":Export.image(page,"levels.png","原图灰阶分布")})
