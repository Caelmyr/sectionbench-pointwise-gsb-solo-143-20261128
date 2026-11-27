from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from math import acos, degrees, hypot, pi
import csv
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from .common import key, list_of, need, number, option, whole
from .context import Export, Reading, View, summary_array
from .geometry import Path, Point, Rect, project_lengths
from .models import Selection
from .raster import as_rgba, font, gray, read_pixels


@dataclass(frozen=True)
class RimPlan:
    region: Selection
    target: str
    width: int
    core: int
    low_brightness: float

    @classmethod
    def read(cls,args,view):
        width=whole(args.get("width",8),"环带宽度",1,120)
        core=whole(args.get("core",10),"内核离边距离",1,180)
        select=Selection.read(args,view.size,min_side=10,budget=1_500_000)
        return cls(select,key(args.get("mark"),"原像颗粒标注"),width,core,
                   number(args.get("low_edge",.35),"暗边限",0,1))


def _statistics(view, mask, tile) -> dict:
    samples=tile.rgb[mask]
    light=gray(samples)
    n=len(samples)
    physical=view.calibration()
    return {"pixels":n,"um2":float(abs(physical.transform.determinant())*n) if physical else None,
            "luma":summary_array(light),
            "median_rgb":[round(float(q),4) for q in np.median(samples,axis=0)] if n else None}


def _rim_image(tile, masks) -> Image.Image:
    shades=((86,190,157,132),(238,177,79,134),(106,179,216,134))
    base=as_rgba(tile.raw,tile.raw_support).convert("RGBA")
    cover=np.zeros((*masks[0].shape,4),dtype=np.uint8)
    for selected,tint in zip(masks,shades):
        cover[selected]=tint
    return Image.alpha_composite(base,Image.fromarray(cover))


def rim_survey(view: View,args: dict) -> Reading:
    cfg=RimPlan.read(args,view)
    matches=[mark for raw,mark in view.shape_marks() if raw["id"]==cfg.target]
    need(len(matches)==1,"当前原照没有该有效标注")
    mark=matches[0]
    need(mark.material in ("mineral","rim","opaque"),"边环需选原照上的实体颗粒")
    tile=view.plane(cfg.region)
    inside=mark.mask(tile.region)
    need(bool(inside.any()),"标注不在样窗里")
    distance=distance_transform_edt(np.pad(inside,1))[1:-1,1:-1]
    extension=distance_transform_edt(~inside)
    edge=inside&(distance<=cfg.width)&tile.where
    core=inside&(distance>=cfg.core)&~edge&tile.where
    external=~inside&(extension>=1)&(extension<=cfg.width)&tile.where
    data={name:_statistics(view,selected,tile) for name,selected in
          (("core",core),("inner_rim",edge),("outer",external))}
    dark=(gray(tile.rgb)<=cfg.low_brightness)&edge
    seen=float(edge.sum())
    report={"scope":tile.region.serial(),"target":mark.label,
            "region_px":int(inside.sum()),"zone_profile":data,
            "dark_rim_fraction":round(float(dark.sum()/seen),8) if seen else None,
            "recorded_rim_pixels":int(seen)}
    output=_rim_image(tile,(core,edge,external))
    return Reading(report,{"image":Export.image(output,"rim-and-matrix.png","内核、边环与相邻基体")})


@dataclass(frozen=True)
class Contact:
    points: tuple[Point,Point,Point]
    scope: Selection
    sampling: int
    span: float
    width: int

    @classmethod
    def read(cls,args,view):
        path=Path.read(args.get("points"),view.size,"接触中点及两边点",3,3)
        one,center,two=path.points
        need(min(center.distance(one),center.distance(two))>=4,"两边各需至少 4 像素的标点线长")
        return cls((one,center,two),Selection.read(args,view.size,min_side=9,budget=1_500_000),
                   whole(args.get("samples",41),"每边取点数",8,150),
                   number(args.get("span",20),"局部法向观察宽度",1,140),
                   whole(args.get("width",5),"细看法向取点数",3,41))


def _points(box,one,center,span,sample,width):
    vector=np.array([one.x-center.x,one.y-center.y])
    normal=np.array([-vector[1],vector[0]])/np.linalg.norm(vector)
    x=np.linspace(center.x,one.x,sample)
    y=np.linspace(center.y,one.y,sample)
    d=np.linspace(-span/2,span/2,width)
    px=x[None,:]+d[:,None]*normal[0]-box.left
    py=y[None,:]+d[:,None]*normal[1]-box.top
    return px,py,x,y,d


def _arm(tile,one,center,plan,scale):
    px,py,x,y,d=_points(tile.region,one,center,plan.span,plan.sampling,plan.width)
    values,mask=read_pixels(tile.rgb,tile.where,px,py)
    signal=gray(values)
    middle=len(signal)//2
    first,second=signal[:middle],signal[-middle:]
    good_a,good_b=mask[:middle],mask[-middle:]
    rows=[]
    for i in range(plan.sampling):
        observed_a=first[:,i][good_a[:,i]]
        observed_b=second[:,i][good_b[:,i]]
        source={"x":round(float(x[i]),5),"y":round(float(y[i]),5)}
        native=Point.read(source)
        data={"source":source,"coverage_both":bool(len(observed_a) and len(observed_b)),
              "median_a":float(np.median(observed_a)) if len(observed_a) else None,
              "median_b":float(np.median(observed_b)) if len(observed_b) else None}
        data["contrast"]=(data["median_b"]-data["median_a"]) if data["coverage_both"] else None
        if scale:
            data["distance_um"]=scale.transform.point(native).distance(scale.transform.point(center))
        else:
            data["distance_px"]=native.distance(center)
        rows.append(data)
    shape={"samples":rows,"supported":sum(data["coverage_both"] for data in rows),
           "tonal_contrast":summary_array(np.array([data["contrast"] for data in rows if data["coverage_both"]]))}
    return shape


def _interior(points, physical):
    a,b,c=points
    if physical:
        a,b,c=(physical.transform.point(item) for item in (a,b,c))
    v=np.array((a.x-b.x,a.y-b.y))
    w=np.array((c.x-b.x,c.y-b.y))
    return float(degrees(acos(np.clip(np.dot(v,w)/(np.linalg.norm(v)*np.linalg.norm(w)),-1,1))))


def _contact_output(tile,plan,report):
    page=as_rgba(tile.raw,tile.raw_support).convert("RGBA")
    overlay=Image.new("RGBA",page.size)
    draw=ImageDraw.Draw(overlay)
    a,b,c=(tile.region.local(point).tuple() for point in plan.points)
    draw.line((a,b,c),fill="#e7b76b",width=2)
    for arm,color in zip(report["arms"],("#b5d997","#e5c084")):
        for row in arm["samples"]:
            p=Point.read(row["source"])
            p=tile.region.local(p)
            if row["coverage_both"]:
                draw.ellipse((p.x-1,p.y-1,p.x+1,p.y+1),fill=color)
            else:
                draw.line((p.x-3,p.y-3,p.x+3,p.y+3),fill="#ed875e",width=1)
    draw.text((b[0]+8,b[1]+2),f"{report['interior_angle']:.2f} deg",fill="#afdaa8",
              font=font(),stroke_width=1,stroke_fill="#3b4c41")
    return Image.alpha_composite(page,overlay)


def _contact_table(report):
    stream=StringIO(newline="")
    out=csv.writer(stream)
    out.writerow(["arm","x","y","distance um","distance px","side a median","side b median","difference","both"])
    for arm,var in enumerate(report["arms"],1):
        for row in var["samples"]:
            p=row["source"]
            out.writerow([arm,p["x"],p["y"],row.get("distance_um"),row.get("distance_px"),
                          row["median_a"],row["median_b"],row["contrast"],row["coverage_both"]])
    return Export(stream.getvalue().encode(),"text/csv","grain-contact.csv","真实边界两侧测值")


def contact(view: View,args: dict) -> Reading:
    plan=Contact.read(args,view)
    a,b,c=plan.points
    must=plan.scope.region
    need(all(must.contains(pt) for pt in plan.points),"接触线标点不在观察框内")
    tile=view.plane(plan.scope)
    pm=view.calibration()
    result={"scope":must.serial(),"origin":b.serial(),"points":[p.serial() for p in plan.points],
            "interior_angle":round(_interior(plan.points,pm),7),
            "angle_in":"world" if pm else "original",
            "arms":[_arm(tile,a,b,plan,pm),_arm(tile,c,b,plan,pm)]}
    return Reading(result,{"image":Export.image(_contact_output(tile,plan,result),"grain-contact.png","接触两边实证"),
                           "table":_contact_table(result)})
