from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from math import ceil, floor, hypot
import csv
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, label, find_objects

from .common import key, list_of, need, nonempty_distinct, number, object_of, option, string
from .context import Export, Reading, View, summary_array
from .geometry import Point, Rect, Transform
from .models import Selection
from .raster import as_rgba, font, gray, heat, read_pixels


@dataclass(frozen=True)
class Photograph:
    scan: str
    origin: Point
    region: Rect
    name: str

    @classmethod
    def read(cls,value,peers):
        raw=object_of(value,"场图")
        scan=key(raw.get("scan"),"视野")
        need(scan in peers,"场图没有实际视野")
        peer=peers[scan]
        region=Rect.read(raw.get("region"),peer.size,"场图范围",8,1_500_000)
        origin=Point.read(raw.get("offset"),"拼览位置")
        need(max(abs(origin.x),abs(origin.y))<=10_000,"场图位置超出范围")
        return cls(scan,origin,region,string(raw.get("label") or peer.record["title"],"裁图名",45,True))

    def bounds(self) -> Rect:
        return Rect(floor(self.origin.x),floor(self.origin.y),
                    ceil(self.origin.x+self.region.width),ceil(self.origin.y+self.region.height))

    def serial(self) -> dict:
        return {"scan":self.scan,"offset":self.origin.serial(),"region":self.region.serial(),"label":self.name}


@dataclass(frozen=True)
class Layout:
    photos: list[Photograph]
    method: str
    area: Rect
    border: float
    cap: int

    @classmethod
    def read(cls,args,peers):
        photos=[Photograph.read(x,peers) for x in list_of(args.get("photos"),"拼览图",2,10)]
        nonempty_distinct([p.scan for p in photos],"拼览图")
        all_boxes=[p.bounds() for p in photos]
        area=Rect(min(q.left for q in all_boxes),min(q.top for q in all_boxes),
                  max(q.right for q in all_boxes),max(q.bottom for q in all_boxes))
        need(area.area<=4_500_000 and max(area.width,area.height)<=3000,"拼览总图超出像素预算")
        return cls(photos,option(args.get("mode","feather"),"重叠处理",("feather","first","support")),
                   area,number(args.get("edge",18),"软边范围",1,120),
                   int(number(args.get("gap_minimum",25),"报告缺区面积",1,50000)))


def _deposit(layout: Layout, peer: View, item: Photograph, fabric, scores, observed, purity):
    rect=item.bounds()
    region=item.region
    tile=peer.plane(Selection(region,(),True))
    yy,xx=np.mgrid[rect.top:rect.bottom,rect.left:rect.right].astype(float)
    xs=xx-item.origin.x
    ys=yy-item.origin.y
    field,good=read_pixels(tile.rgb,tile.where,xs,ys)
    destinations=np.s_[rect.top-layout.area.top:rect.bottom-layout.area.top,
                       rect.left-layout.area.left:rect.right-layout.area.left]
    entries=observed[destinations]
    options=scores[destinations]
    target=fabric[destinations]
    levels=purity[destinations]
    entries+=good.astype(np.uint8)
    if layout.method=="feather":
        measured=distance_transform_edt(np.pad(tile.where,1))[1:-1,1:-1]
        rx=np.clip(np.rint(xs).astype(int),0,tile.region.width-1)
        ry=np.clip(np.rint(ys).astype(int),0,tile.region.height-1)
        weight=np.minimum(measured[ry,rx],layout.border)*good
    else:
        weight=good&(options<=0)
    target+=field*weight[...,None]
    options+=weight
    levels+=gray(field)*good
    return {"scan":peer.identity,"tile":rect.serial(),"coverage_pixels":int(good.sum())}


def _gaps(missing: np.ndarray, area: Rect, threshold: int) -> list[dict]:
    components,_=label(missing)
    patches=[]
    for i,index in enumerate(find_objects(components),1):
        if index is None:
            continue
        one=components[index]==i
        pixels=int(one.sum())
        if pixels<threshold:
            continue
        y,x=index
        patches.append({"source":Rect(area.left+x.start,area.top+y.start,area.left+x.stop,area.top+y.stop).serial(),
                        "pixels":pixels})
    return sorted(patches,key=lambda q:-q["pixels"])[:90]


def _placements(report: list, area: Rect, out: Image.Image):
    draw=ImageDraw.Draw(out)
    for i,row in enumerate(report,1):
        box=row["tile"]
        location=(box["left"]-area.left+2,box["top"]-area.top+3)
        end=(box["right"]-area.left-1,box["bottom"]-area.top-1)
        draw.rectangle((location,end),outline="#d6b779",width=1)
        draw.text((location[0]+4,location[1]+4),str(i),fill="#e6cc98",font=font(12),
                  stroke_width=1,stroke_fill="#253b32")


def mosaic(view: View, peers: dict[str,View], args: dict) -> Reading:
    cfg=Layout.read(args,peers)
    y,x=cfg.area.height,cfg.area.width
    fabric=np.zeros((y,x,3),dtype=np.float32)
    score=np.zeros((y,x),dtype=np.float32)
    evidence=np.zeros((y,x),dtype=np.uint8)
    comparison=np.zeros((y,x),dtype=np.float32)
    info=[_deposit(cfg,peers[item.scan],item,fabric,score,evidence,comparison) for item in cfg.photos]
    mask=evidence>0
    overlap=evidence>1
    rgb=fabric/np.maximum(score[...,None],.00001)
    average=comparison/np.maximum(evidence,1)
    if cfg.method=="support":
        artwork=heat(evidence.astype(float),mask,1,len(cfg.photos),((103,139,103),(77,188,156),(240,185,102)))
    else:
        artwork=as_rgba(rgb,mask)
    _placements(info,cfg.area,artwork)
    reports={"area":cfg.area.serial(),"source_count":len(info),"source_tiles":[{**row,**part.serial()} for row,part in zip(info,cfg.photos)],
             "covered":int(mask.sum()),"overlapping":int(overlap.sum()),"no_original":int((~mask).sum()),
             "mean_overlap_luma":summary_array(average[overlap]),"layout":cfg.method,
             "gaps":_gaps(~mask,cfg.area,cfg.cap)}
    return Reading(reports,{"image":Export.image(artwork,"field-map.png","全视野原照拼览"),
                            "support":Export.image(heat(evidence.astype(float),mask,1,len(cfg.photos),
                                                      ((72,133,105),(131,216,159),(239,176,89))),
                                                   "field-support.png","拼览实际覆盖层")})


def map_point(report: dict, view_by_id: dict[str,View], point: Point) -> dict:
    from .context import sample_point
    range=Rect(**report["area"])
    need(range.contains(point),"点在拼览范围外")
    responses=[]
    for tile in report["source_tiles"]:
        place=Rect(**tile["tile"])
        if not place.contains(point):
            continue
        native=Point(point.x-tile["offset"]["x"]+tile["region"]["left"],
                     point.y-tile["offset"]["y"]+tile["region"]["top"])
        region=Rect(**tile["region"])
        if not region.contains(native):
            continue
        current=view_by_id[tile["scan"]]
        observed=sample_point(current,native,2,True)
        responses.append({"scan":tile["scan"],"native":native.serial(),"reading":observed})
    return {"point":point.serial(),"candidates":responses,
            "originals":sum(q["reading"]["evidence"]=="observed" for q in responses)}
