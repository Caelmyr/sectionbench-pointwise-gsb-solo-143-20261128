from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from math import atan2, degrees, pi, sqrt
import csv
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, binary_opening, binary_closing, distance_transform_edt, find_objects, label

from .common import need, number, option, flag, whole
from .context import Export, Reading, Tile, View, summary_array
from .geometry import Point, Rect, axial_summary
from .models import Level, Selection
from .raster import as_rgba, font, gray, heat
from .illumination import covered_filter


FOUR=np.array([[0,1,0],[1,1,1],[0,1,0]],dtype=bool)
EIGHT=np.ones((3,3),dtype=bool)


def local_rect(box, origin):
    yy,xx=box
    return Rect(origin.left+xx.start,origin.top+yy.start,
                origin.left+xx.stop,origin.top+yy.stop)


def morphology(selection: np.ndarray, visible: np.ndarray, shape: str, n: int):
    if n<=0:
        return selection
    structure=FOUR if shape=="diamond" else EIGHT
    cleaned=binary_opening(selection,structure=structure,iterations=n)
    return binary_closing(cleaned,structure=structure,iterations=n)&visible


def _metrics(core: np.ndarray) -> dict:
    ys,xs=np.nonzero(core)
    count=len(xs)
    perimeter=float(np.count_nonzero(core)-np.count_nonzero(binary_erosion(core,structure=FOUR)))
    if count<2:
        dims=np.array([0,0])
        direction=0.0
    else:
        covariance=np.cov(np.stack((xs,ys)),ddof=0)
        values,vectors=np.linalg.eigh(covariance)
        dims=4*np.sqrt(np.maximum(values,0))
        axis=vectors[:,1]
        direction=degrees(atan2(axis[1],axis[0]))%180
    return {"pixels":count,"center":{"x":float(xs.mean()),"y":float(ys.mean())},
            "major_px":round(float(dims[1]),6),"minor_px":round(float(dims[0]),6),
            "angle":round(direction,6),"border_pixels":int(perimeter),
            "elongation":round(float(dims[1]/max(1,dims[0])),6),
            "equivalent_diameter_px":round(2*sqrt(count/pi),6)}


@dataclass(frozen=True)
class GrainPlan:
    scope: Selection
    bands: Level
    spacing: int
    background: float
    polarity: str
    minimum: int
    maximum: int
    connect: int

    @classmethod
    def read(cls,args,view):
        scope=Selection.read(args,view.size,min_side=8,budget=1_500_000)
        minimum=whole(args.get("minimum",25),"最小颗粒像素",3,50000)
        maximum=whole(args.get("maximum",min(20000,scope.region.area*2)),"最大颗粒像素",minimum,scope.region.area*2)
        return cls(scope,Level.read(args.get("level"),"保留的灰度",(.26,.73)),
                   whole(args.get("clean",1),"消小点步数",0,5),
                   number(args.get("texture",4.5),"底纹半径",0,30),
                   option(args.get("polarity","zones"),"图像指标",("zones","light","dark")),
                   minimum,maximum,whole(args.get("connect",4),"像素连通",4,8))


def _particle_details(labels, grain, view, config):
    rows=[]
    met=view.calibration()
    for idx,box in enumerate(find_objects(labels),1):
        if box is None:
            continue
        core=labels[box]==idx
        count=int(core.sum())
        if not config.minimum<=count<=config.maximum:
            continue
        record=_metrics(core)
        rect=local_rect(box,grain.region)
        record["center"]["x"]+=rect.left
        record["center"]["y"]+=rect.top
        scale=met.transform if met else None
        if scale:
            direction=np.radians(record["angle"])
            x,y=record["major_px"]*np.cos(direction),record["major_px"]*np.sin(direction)
            linear=np.asarray(scale.matrix)@np.array([x,y])
            record.update(area_um2=round(abs(scale.determinant())*count,6),
                          major_um=round(float(np.linalg.norm(linear)),6),
                          orientation_um=float(np.degrees(np.arctan2(linear[1],linear[0]))%180))
        record.update(id=idx,rect=rect.serial(),
                      native_rgb=[round(float(v),4) for v in grain.rgb[box][core].mean(axis=0)])
        rows.append(record)
    return sorted(rows,key=lambda row:(-row["pixels"],row["id"]))[:300]


def _index_picture(tile: Tile, labels, entries: list[dict]) -> Image.Image:
    masked=as_rgba(tile.raw,tile.raw_support).convert("RGBA")
    parts=Image.new("RGBA",masked.size)
    draw=ImageDraw.Draw(parts)
    choices=((69,165,133),(207,155,83),(100,166,191),(191,130,153),(138,152,205))
    for row in entries:
        rect=Rect(**row["rect"])
        color=choices[(row["id"]-1)%len(choices)]
        h,w=tile.where.shape
        xs=rect.left-tile.region.left
        ys=rect.top-tile.region.top
        part=np.zeros((rect.height,rect.width,4),dtype=np.uint8)
        core=labels[ys:ys+rect.height,xs:xs+rect.width]==row["id"]
        part[core]=(*color,106)
        parts.alpha_composite(Image.fromarray(part),(xs,ys))
        center=Point.read(row["center"]).move(-tile.region.left,-tile.region.top)
        length=max(4,row["major_px"]*.5)
        theta=np.radians(row["angle"])
        dx,dy=length*np.cos(theta),length*np.sin(theta)
        draw.line((center.x-dx,center.y-dy,center.x+dx,center.y+dy),fill=(*color,245),width=2)
        draw.text((center.x+3,center.y+3),str(row["id"]),fill="#fff1c4",font=font(10),
                  stroke_width=1,stroke_fill="#3a4d45")
    return Image.alpha_composite(masked,parts)


def _measure_table(data: list[dict], result_name: str) -> Export:
    choices=StringIO()
    writer=csv.writer(choices)
    writer.writerow(["identifier","x","y","area pixels","major px","minor px","axis degrees","area um2","major um"])
    for row in data:
        writer.writerow([row["id"],row["center"]["x"],row["center"]["y"],row["pixels"],
                         row["major_px"],row["minor_px"],row["angle"],row.get("area_um2"),row.get("major_um")])
    return Export(choices.getvalue().encode(),"text/csv",result_name,"原像颗粒形态表")


def grain(view: View, args: dict) -> Reading:
    cfg=GrainPlan.read(args,view)
    need(cfg.connect in (4,8),"连通只可选择四边或八邻")
    tile=view.plane(cfg.scope)
    luma=gray(tile.rgb)
    indicator=luma
    if cfg.polarity!="zones":
        background,density=covered_filter(luma,tile.where,max(.75,cfg.background))
        indicator=(luma-background) if cfg.polarity=="light" else (background-luma)
        indicator=np.where(density>.65,indicator,-1)
    active=cfg.bands.contains(indicator)&tile.where
    cleaned=morphology(active,tile.where,"diamond",cfg.spacing)
    groups,count=label(cleaned,structure=FOUR if cfg.connect==4 else EIGHT)
    data=_particle_details(groups,tile,view,cfg)
    counts=[row["pixels"] for row in data]
    values=np.asarray([row["angle"] for row in data])
    axial=axial_summary(values,np.sqrt(np.asarray(counts,dtype=float)))
    result={"scope":tile.region.serial(),"detected":int(count),"reported":len(data),"accepted_pixels":sum(counts),
            "active_pixels":tile.available,"area_fraction":sum(counts)/max(tile.available,1),
            "setting":{"polarity":cfg.polarity,"gray_band":cfg.bands.serial(),"minimum_pixels":cfg.minimum},
            "grain_sizes":summary_array(np.asarray(counts)),"fabric":axial,"grains":data}
    return Reading(result,{"image":Export.image(_index_picture(tile,groups,data),"grain-field.png","颗粒轴向与编号"),
                           "table":_measure_table(data,"grain-table.csv")})


@dataclass(frozen=True)
class VoidPlan:
    selection: Selection
    band: Level
    minimum: int
    edge: str
    method: str

    @classmethod
    def read(cls,args,view):
        return cls(Selection.read(args,view.size,min_side=10,budget=1_500_000),
                   Level.read(args.get("level"),"孔隙候选亮度",(0,.22)),
                   whole(args.get("minimum",18),"最小孔隙像素",1,10000),
                   option(args.get("edge","record"),"边缘孔",("record","exclude")),
                   option(args.get("mode","threshold"),"孔隙来源",("threshold","marks")))


def _pore_rim(pore: np.ndarray,support: np.ndarray) -> dict:
    missing=np.pad(~support,1,constant_values=False)
    missing_neighbors=missing[:-2,1:-1]|missing[2:,1:-1]|missing[1:-1,:-2]|missing[1:-1,2:]
    boundary=bool(pore[0].any() or pore[-1].any() or pore[:,0].any() or pore[:,-1].any())
    return {"touches_view":boundary,"touches_missing":bool((pore&missing_neighbors).any())}


def _pore_table(rows: list[dict]) -> Export:
    out=StringIO()
    writer=csv.writer(out)
    writer.writerow(["id","original x","original y","observed area px","void core radius px","crop edge","missing edge",
                     "area um2"])
    for r in rows:
        writer.writerow([r["id"],r["center"]["x"],r["center"]["y"],r["pixels"],r["max_radius_px"],
                         r["touches_view"],r["touches_missing"],r.get("area_um2")])
    return Export(out.getvalue().encode(),"text/csv","pore-inventory.csv","孔隙大小和边缘证据")


def porosity(view: View, args: dict) -> Reading:
    config=VoidPlan.read(args,view)
    tile=view.plane(config.selection)
    shape=np.zeros(tile.where.shape,dtype=bool)
    if config.method=="marks":
        for _,mark in view.shape_marks():
            if mark.material=="void":
                shape|=mark.mask(tile.region)
    else:
        shape=config.band.contains(gray(tile.rgb))
    shape &= tile.where
    groups,num=label(shape,structure=FOUR)
    boundary_rows=[]
    radii=distance_transform_edt(np.pad(shape,pad_width=1))[1:-1,1:-1]
    scale=view.calibration()
    kept=np.zeros(shape.shape,dtype=bool)
    for idx,coords in enumerate(find_objects(groups),1):
        if coords is None:
            continue
        core=groups[coords]==idx
        box=local_rect(coords,tile.region)
        actual=int(core.sum())
        if actual<config.minimum:
            continue
        near=np.zeros(shape.shape,dtype=bool)
        near[coords]=core
        touches=_pore_rim(near,tile.where)
        if config.edge=="exclude" and any(touches.values()):
            continue
        p=_metrics(core)
        p["center"]["x"]+=box.left
        p["center"]["y"]+=box.top
        p.update(id=idx,box=box.serial(),max_radius_px=float(radii[coords][core].max()),**touches)
        if scale:
            p["area_um2"]=round(abs(scale.transform.determinant())*actual,6)
        kept[coords]|=core
        boundary_rows.append(p)
    frame=as_rgba(tile.raw,tile.raw_support).convert("RGBA")
    colors=np.zeros((*kept.shape,4),dtype=np.uint8)
    colors[kept]=(81,192,189,170)
    picture=Image.alpha_composite(frame,Image.fromarray(colors))
    result={"source":config.method,"original_pixels":tile.region.area,"observed_pixels":tile.available,
            "scope":tile.region.serial(),"found":int(num),"reported":len(boundary_rows),
            "void_observed_px":int(kept.sum()),
            "fraction":round(float(kept.sum()/max(1,tile.available)),7),
            "largest":sorted(boundary_rows,key=lambda row:-row["pixels"])[:180]}
    return Reading(result,{"image":Export.image(picture,"pore-map.png","孔隙和原图支持"),
                           "table":_pore_table(boundary_rows)})
