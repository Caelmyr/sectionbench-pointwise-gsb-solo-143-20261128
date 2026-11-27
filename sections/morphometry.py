from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from math import ceil, hypot, pi, sqrt
import csv
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, distance_transform_edt, label
from scipy.spatial import ConvexHull, QhullError

from .common import key, list_of, need, number, option, whole
from .context import Export, Reading, View, summary_array
from .geometry import Point, Rect
from .models import Selection
from .raster import as_rgba, font


TARGETS=("mineral","opaque","void","rim")


@dataclass(frozen=True)
class ShapePlan:
    selection: Selection
    kind: str
    sources: tuple[str,...]
    tolerance: float
    minimum: int
    components: str

    @classmethod
    def read(cls,args,view):
        region=Selection.read(args,view.size,min_side=12,budget=1_600_000)
        targets=tuple(key(x,"实体边界标注") for x in list_of(args.get("marks",[]),"实拍实体编号",0,64))
        return cls(region,option(args.get("material","mineral"),"实体类别",TARGETS),targets,
                   number(args.get("minimum_visible",.85),"完整测量的实拍比例",.05,1),
                   whole(args.get("minimum",20),"最小实体面积 px",4,50000),
                   option(args.get("component","keep"),"相离实体处理",("keep","split")))


@dataclass(frozen=True)
class Units:
    matrix: np.ndarray
    pitch: tuple[float,float]
    area: float
    unit: str

    @classmethod
    def of(cls,view):
        calibration=view.calibration()
        if calibration is None:
            return cls(np.eye(2),(1.,1.),1.,"px")
        matrix=np.asarray(calibration.transform.matrix)
        return cls(matrix,tuple(float(x) for x in np.linalg.norm(matrix,axis=0)),
                   float(abs(np.linalg.det(matrix))),"um")

    def edge_length(self, planes: tuple[int,int]):
        return planes[0]*self.pitch[0]+planes[1]*self.pitch[1]


@dataclass
class Shape:
    identity: str
    name: str
    origin: Rect
    planned: np.ndarray
    seen: np.ndarray
    visible: np.ndarray
    truncated: bool

    def count(self) -> dict:
        y,x=np.nonzero(self.seen)
        center=Point(float(x.mean()+self.origin.left),float(y.mean()+self.origin.top)) if len(x) else None
        return {"scope":self.origin.serial(),"center":center.serial() if center else None,
                "planned_pixels":int(self.planned.sum()),"seen_pixels":len(x),
                "visible_fraction":round(float(len(x)/max(self.planned.sum(),1)),7)}


def _local_shape(tile, record, mark):
    visible=tile.region.extent(mark.rect)
    if not visible:
        return None
    region=Rect(max(tile.region.left,visible.left-1),max(tile.region.top,visible.top-1),
                min(tile.region.right,visible.right+1),min(tile.region.bottom,visible.bottom+1))
    span=np.s_[region.top-tile.region.top:region.bottom-tile.region.top,region.left-tile.region.left:region.right-tile.region.left]
    return region,mark.mask(region),tile.where[span],visible!=mark.rect


def _planned_regions(mask,minimum):
    labels,components=label(mask)
    size=np.bincount(labels.ravel(),minlength=components+1)
    indices=np.flatnonzero(size[1:]>=minimum)+1
    yield from ((int(index),labels==index) for index in indices[:240])


def _selected(view,tile,plan):
    limit=set(plan.sources)
    shapes=view.shape_marks(plan.selection.omitted)
    possible={item["id"] for item,mark in shapes if mark.material in TARGETS}
    need(limit<=possible,"待测实体有未登记或已停用的标注")
    output=[]
    budget=0
    for record,mark in shapes:
        if (limit and record["id"] not in limit) or (not limit and mark.material!=plan.kind):
            continue
        local=_local_shape(tile,record,mark)
        if local is None:
            continue
        rect,planned,observed,clipped=local
        if plan.components=="keep":
            pieces=[(None,planned)] if planned.sum()>=plan.minimum else []
        else:
            pieces=_planned_regions(planned,plan.minimum)
        for index,connected in pieces:
            budget+=rect.area
            need(budget<=15_000_000,"实体总读图区域过大，请缩小取样窗或少选标注")
            title=f"{mark.label} [{index}]" if index else mark.label
            identity=f"{record['id']}:{index}" if index else record["id"]
            output.append(Shape(identity,title,rect,connected,connected&observed,observed,clipped))
            need(len(output)<=240,"实体数过多，请缩小取样窗")
    return output


def _edges(shape,unseen):
    # The synthetic buffer is outside the measured crop, so its side length stays in the unknown group.
    specimen=np.pad(shape.seen,1,constant_values=False)
    usable=np.pad(shape.visible,1,constant_values=False)
    masks=[]
    axes=((specimen[:-1,:],specimen[1:,:],usable[:-1,:],usable[1:,:]),
          (specimen[:,:-1],specimen[:,1:],usable[:,:-1],usable[:,1:]))
    for a,b,known_a,known_b in axes:
        allowed=(a&~b&known_b)|(b&~a&known_a)
        away=(a^b)&~allowed
        masks.append(int((away if unseen else allowed).sum()))
    return tuple(masks)


def _hull(shape,units):
    local=np.column_stack(np.nonzero(shape.seen&~binary_erosion(shape.seen)))[:,::-1]
    if len(local)<2:
        return None
    corners=np.concatenate([local+offset for offset in ((-.5,-.5),(-.5,.5),(.5,-.5),(.5,.5))])
    raw=np.unique(corners,axis=0)
    points=raw@units.matrix.T
    try:
        envelope=ConvexHull(points)
    except QhullError:
        return None
    bound=points[envelope.vertices]
    if len(bound)>1_000:
        return None
    vertices=(raw[envelope.vertices]+np.array([shape.origin.left,shape.origin.top])).tolist()
    return float(envelope.volume),float(envelope.area),bound,vertices


def _feret(hull):
    if hull is None:
        return None
    _,_,ring,_=hull
    tangents=ring-np.roll(ring,1,axis=0)
    length=np.linalg.norm(tangents,axis=1)
    normals=np.column_stack((tangents[:,1],-tangents[:,0]))/length[:,None]
    projections=ring@normals.T
    half=np.max(projections,axis=0)-np.min(projections,axis=0)
    narrow=int(np.argmin(half))
    square=np.sum((ring[None,:,:]-ring[:,None,:])**2,axis=2)
    j,i=np.unravel_index(int(np.argmax(square)),square.shape)
    long=ring[j]-ring[i]
    return {"min_width":round(float(half[narrow]),7),"max_span":round(sqrt(float(square[j,i])),7),
            "span_axis_deg":round(float(np.degrees(np.arctan2(long[1],long[0]))%180),6)}


def _texture(topology):
    body=topology.seen
    pockets=~body
    identifiers,_=label(pockets)
    exits=np.unique(np.r_[identifiers[0],identifiers[-1],identifiers[:,0],identifiers[:,-1],identifiers[~topology.visible]])
    interior=(identifiers>0)&(~np.isin(identifiers,exits))&topology.visible
    radius=distance_transform_edt(np.pad(body,1),sampling=(1.,1.))[1:-1,1:-1]
    return int(interior.sum()),len(np.unique(identifiers[interior])),float(radius.max())


def _reading(shape,units,minimum):
    limits=shape.count()
    observed=limits["seen_pixels"]
    area=observed*units.area
    visible=units.edge_length(_edges(shape,False))
    unknown=units.edge_length(_edges(shape,True))
    permitted=limits["visible_fraction"]>=minimum and not shape.truncated and unknown<1e-10
    envelope=_hull(shape,units) if permitted else None
    length=_feret(envelope)
    holes,components,radius=_texture(shape) if observed else (0,0,0.)
    return {"id":shape.identity,"label":shape.name,**limits,"qualified":bool(permitted),"cropped":shape.truncated,
            "known_perimeter":round(visible,6),"unknown_perimeter":round(unknown,6),"observed_area":round(area,6),
            "equivalent_diameter":round(2*sqrt(area/pi),6) if permitted else None,
            "circularity":round(4*pi*area/(visible**2),6) if permitted and visible else None,
            "feret":length,"hull_area":round(envelope[0],6) if envelope else None,
            "hull_perimeter":round(envelope[1],6) if envelope else None,
            "convex_fraction":round(area/envelope[0],6) if envelope else None,"hull_original":envelope[3] if envelope else None,
            "holes":components,"hole_pixels":holes,"observed_inradius_px":round(radius,6)}


def _shape_picture(tile,shapes,rows):
    frame=as_rgba(tile.raw,tile.raw_support).convert("RGBA")
    brush=ImageDraw.Draw(frame)
    for shape,data in zip(shapes,rows):
        if not data["center"]:
            continue
        left=shape.origin.left-tile.region.left
        top=shape.origin.top-tile.region.top
        color="#a7dcad" if data["qualified"] else "#ecb088"
        alpha=np.zeros((*shape.seen.shape,4),dtype=np.uint8)
        alpha[shape.seen&~binary_erosion(shape.seen)]=((146,224,160,244) if data["qualified"] else (230,159,105,223))
        frame.alpha_composite(Image.fromarray(alpha),(left,top))
        if data["hull_original"]:
            points=[(x-tile.region.left,y-tile.region.top) for x,y in data["hull_original"]]
            brush.line(points+[points[0]],fill="#c1d1b3",width=1)
        center=data["center"]
        brush.text((center["x"]-tile.region.left+4,center["y"]-tile.region.top),shape.name[:24],font=font(11),
                   fill=color,stroke_width=1,stroke_fill="#25382d")
    return frame


def _shape_table(rows,units):
    buffer=StringIO(newline="")
    writer=csv.writer(buffer)
    u=units.unit
    writer.writerow(["observation", "source x", "source y", "observed", "seen pixels",f"area {u}2",f"perimeter {u}",
                     f"unknown side {u}",f"equivalent diameter {u}",f"feret max {u}",f"feret min {u}","circularity","solid fraction"])
    for row in rows:
        center=row["center"] or {}; feret=row["feret"] or {}
        writer.writerow([row["label"],center.get("x"),center.get("y"),row["qualified"],row["seen_pixels"],row["observed_area"],
                         row["known_perimeter"],row["unknown_perimeter"],row["equivalent_diameter"],feret.get("max_span"),
                         feret.get("min_width"),row["circularity"],row["convex_fraction"]])
    return Export(buffer.getvalue().encode(),"text/csv","grain-shapes.csv","实体形状、原始像点与有效性")


def morphometry(view: View,args: dict) -> Reading:
    cfg=ShapePlan.read(args,view)
    tile=view.plane(cfg.selection)
    units=Units.of(view)
    shapes=_selected(view,tile,cfg)
    rows=[_reading(shape,units,cfg.tolerance) for shape in shapes]
    complete=[shape for shape in rows if shape["qualified"]]
    values={key:summary_array(np.array([value[key] for value in complete if value[key] is not None]))
            for key in ("equivalent_diameter","circularity","convex_fraction","observed_area")}
    report={"scope":tile.region.serial(),"calibration_unit":units.unit,"minimum_visible":cfg.tolerance,
            "specimens":rows,"complete_shapes":len(complete),"measured":len(shapes),"distribution":values}
    return Reading(report,{"image":Export.image(_shape_picture(tile,shapes,rows),"grain-shapes.png","原照实体外边与凸包"),
                           "table":_shape_table(rows,units)})


def _class_grid(values,n,method):
    least,greatest=min(values),max(values)
    if least==greatest:
        a=least*.9; b=greatest*1.1
    else:
        a,b=least,greatest
    if method=="geometric":
        return np.geomspace(a,b,n+1)
    return np.linspace(a,b,n+1)


def _histogram_art(values,groups,unit,weighted):
    image=Image.new("RGB",(720,410),"#2b3b31")
    ink=ImageDraw.Draw(image)
    max_count=max(q[weighted] for q in groups)
    extent=636/len(groups)
    height=237
    base=334
    for i,item in enumerate(groups):
        x=44+extent*i
        top=base-height*item[weighted]/max(max_count,1e-8)
        ink.rectangle((x,top,x+extent-2,base),fill="#9dbc91")
        if i%max(1,len(groups)//7)==0:
            ink.text((x+1,base+6),f"{item['lower']:.3g}",font=font(11),fill="#e6eac4")
    ink.line((43,base,680,base),fill="#dce1be",width=1)
    ink.text((39,23),"ROUND-EQUIVALENT SIZE / COMPLETE GRAINS",font=font(15),fill="#dceaca")
    ink.text((39,46),f"Observed grain centers: {len(values)}  ·  {weighted} by diameter ({unit})",font=font(13),fill="#bdcca7")
    return image


def size_classes(view: View,args: dict) -> Reading:
    cfg=ShapePlan.read(args,view)
    bins=whole(args.get("bins",10),"尺寸分段数量",3,50)
    step=option(args.get("scale","geometric"),"尺寸轴",("geometric","linear"))
    weighting=option(args.get("weight","count"),"结果代权",("count","area"))
    tile=view.plane(cfg.selection)
    units=Units.of(view)
    shapes=_selected(view,tile,cfg)
    rows=[_reading(shape,units,cfg.tolerance) for shape in shapes]
    complete=[shape for shape in rows if shape["qualified"] and shape["equivalent_diameter"]>0]
    need(bool(complete),"当前取样窗没有实拍完整颗粒")
    diameters=np.asarray([shape["equivalent_diameter"] for shape in complete])
    area=np.asarray([shape["observed_area"] for shape in complete])
    edges=_class_grid(diameters,bins,step)
    numbers,_=np.histogram(diameters,edges)
    areas,_=np.histogram(diameters,edges,weights=area)
    ranks=np.argsort(diameters,kind="stable")
    cumulatives=np.cumsum(area[ranks])/sum(area)
    median=diameters[ranks[int(np.searchsorted(cumulatives,.5))]]
    courses=[]
    for i,(start,end) in enumerate(zip(edges,edges[1:])):
        courses.append({"index":i+1,"lower":round(float(start),6),"upper":round(float(end),6),
                        "count":int(numbers[i]),"area":round(float(areas[i]),6),"count_share":round(float(numbers[i]/len(complete)),6),
                        "area_share":round(float(areas[i]/sum(area)),6)})
    picture=_histogram_art(complete,courses,units.unit,weighting)
    report={"scope":tile.region.serial(),"unit":units.unit,"scale":step,"weight":weighting,"assigned":len(complete),
            "unavailable":len(rows)-len(complete),"classes":courses,"by_count":summary_array(diameters),
            "median_weighted_by_area":round(float(median),6),"regions":[{"id":row["id"],"center":row["center"],
                                                                       "diameter":row["equivalent_diameter"]} for row in complete]}
    return Reading(report,{"image":Export.image(picture,"grain-size-distribution.png","完整颗粒的尺寸级配"),
                           "table":_shape_table(rows,units)})


@dataclass(frozen=True)
class IntervalPlan:
    selection: Selection
    adopted: tuple[str,...]
    edges: tuple[float,...]

    @classmethod
    def read(cls,args,view):
        selection=Selection.read(args,view.size,min_side=12,budget=1_600_000)
        payload=args.get("consensus")
        need(isinstance(payload,dict),"需提供已保存的重叠轮廓去重成果")
        raw_marks=payload.get("adopted_marks")
        need(isinstance(raw_marks,list) and bool(raw_marks),"去重成果里没有采用轮廓")
        adopted=tuple(key(item,"采用轮廓编号") for item in raw_marks)
        need(len(adopted)==len(set(adopted)),"采用轮廓编号重复")
        raw_edges=list_of(args.get("edges"),"尺寸分档边界",2,51)
        edges=tuple(number(value,"尺寸分档边界",0,10**9) for value in raw_edges)
        need(all(hi>lo for lo,hi in zip(edges,edges[1:])),"尺寸分档边界须严格递增")
        return cls(selection,adopted,edges)


def _equiv_diameter(pixels: float, units: Units) -> float:
    return 2*sqrt(max(pixels,0)*units.area/pi)


def _bin_span(lower_d: float, upper_d: float, edges: tuple[float,...]) -> tuple[int | None,bool]:
    # 左闭右开；下界落到某档且上界未越过该档上沿才计入，否则进待复核。
    if upper_d<edges[0] or lower_d>edges[-1]:
        return None,True
    # 零宽度区间恰好压在内部分档边上，归入以该边为下沿的档（右开约定）。
    if lower_d==upper_d and lower_d in edges:
        idx=int(np.searchsorted(edges,lower_d,side="left"))
        return (idx,False) if idx<len(edges)-1 else (None,True)
    lo_idx=int(np.searchsorted(edges,lower_d,side="right")-1)
    hi_idx=int(np.searchsorted(edges,upper_d,side="left")-1)
    if 0<=lo_idx<len(edges)-1 and lo_idx==hi_idx and upper_d<edges[lo_idx+1]:
        return lo_idx,False
    return None,True


def _interval_rows(view,tile,plan,units):
    lookup={record["id"]:(record,mark) for record,mark in view.shape_marks(plan.selection.omitted)}
    missing=[identity for identity in plan.adopted if identity not in lookup]
    need(not missing,"采用轮廓中有未登记或已停用的标注")
    rows=[]
    for identity in plan.adopted:
        record,mark=lookup[identity]
        region=tile.region.extent(mark.rect)
        need(region is not None,"采用轮廓不在取样窗内")
        span=np.s_[region.top-tile.region.top:region.bottom-tile.region.top,
                   region.left-tile.region.left:region.right-tile.region.left]
        planned=mark.mask(region)
        observed=planned&tile.where[span]
        seen_px=int(observed.sum())
        planned_px=int(planned.sum())
        need(seen_px>0,f"轮廓 {record['label']} 在取样窗内没有实拍像点")
        lower_d=_equiv_diameter(seen_px,units)
        upper_d=_equiv_diameter(planned_px,units)
        index,review=_bin_span(lower_d,upper_d,plan.edges)
        ys,xs=np.nonzero(observed)
        center={"x":round(float(xs.mean()+region.left),3),"y":round(float(ys.mean()+region.top),3)} if len(xs) else None
        rows.append({"id":identity,"label":record["label"],"material":mark.material,"center":center,
                     "observed_px":seen_px,"planned_px":planned_px,
                     "missing_px":planned_px-seen_px,
                     "observed_fraction":round(seen_px/max(planned_px,1),7),
                     "observed_area":round(seen_px*units.area,6),
                     "planned_area":round(planned_px*units.area,6),
                     "diameter_lower":round(lower_d,6),"diameter_upper":round(upper_d,6),
                     "bin_index":None if review else index+1,
                     "bin_lower":None if review else round(plan.edges[index],6),
                     "bin_upper":None if review else round(plan.edges[index+1],6),
                     "in_review":review})
    return rows


def _interval_table(rows,units):
    buffer=StringIO(newline="")
    writer=csv.writer(buffer)
    writer.writerow(["mark id","label","material","observed px","planned px","missing px","coverage",
                     f"observed area {units.unit}2",f"full area {units.unit}2",
                     f"diameter lower {units.unit}",f"diameter upper {units.unit}",
                     "bin index","bin lower","bin upper","review"])
    for row in rows:
        writer.writerow([row["id"],row["label"],row["material"],row["observed_px"],row["planned_px"],
                         row["missing_px"],row["observed_fraction"],row["observed_area"],row["planned_area"],
                         row["diameter_lower"],row["diameter_upper"],row["bin_index"],
                         row["bin_lower"],row["bin_upper"],"review" if row["in_review"] else ""])
    return Export(buffer.getvalue().encode(),"text/csv","interval-grain-grading.csv","轮廓等效直径上下界与分档归属")


def _interval_art(view,tile,rows,edges,plan):
    frame=as_rgba(tile.raw,tile.raw_support).convert("RGBA")
    overlay=Image.new("RGBA",frame.size)
    sheet=np.zeros((*tile.shape,4),dtype=np.uint8)
    # 待复核轮廓用暖色，已入档轮廓用绿色；缺照区用深蓝提示。
    sheet[~tile.where]=(72,84,104,120)
    lookup={record["id"]:mark for record,mark in view.shape_marks(plan.selection.omitted)}
    palette=((110,196,143),(213,164,88),(139,161,212),(203,121,108),(190,150,190),
             (153,174,115),(98,166,187),(214,191,121),(119,180,158),(176,141,245))
    for row in rows:
        mark=lookup.get(row["id"])
        if mark is None:
            continue
        region=tile.region.extent(mark.rect)
        if region is None:
            continue
        span=np.s_[region.top-tile.region.top:region.bottom-tile.region.top,
                   region.left-tile.region.left:region.right-tile.region.left]
        tint=(214,124,107) if row["in_review"] else palette[(row["bin_index"]-1)%len(palette)]
        sheet[span][mark.mask(region)]=(*tint,104)
    overlay=Image.alpha_composite(overlay,Image.fromarray(sheet))
    diagram=Image.alpha_composite(frame,overlay)
    pen=ImageDraw.Draw(diagram)
    for row in rows:
        color="#e08a76" if row["in_review"] else "#6fd09c"
        center=row["center"]
        if center is None:
            continue
        pen.text((center["x"]-tile.region.left+3,center["y"]-tile.region.top),
                 (f"{row['label'][:14]} · 复核" if row["in_review"] else f"{row['label'][:14]} · {row['bin_index']}档"),
                 font=font(11),fill=color,stroke_width=1,stroke_fill=(30,40,34,235))
    pen.text((8,8),f"轮廓 {len(rows)} 条 · 入档 {sum(not r['in_review'] for r in rows)} 条 · "
                   f"待复核 {sum(r['in_review'] for r in rows)} 条 · {len(edges)-1} 档",
             font=font(13),fill="#f3e6c2",stroke_width=1,stroke_fill=(30,40,34,235))
    return diagram


def interval_grading(view: View,args: dict) -> Reading:
    plan=IntervalPlan.read(args,view)
    tile=view.plane(plan.selection)
    units=Units.of(view)
    rows=_interval_rows(view,tile,plan,units)
    classes=[]
    for i,(lo,hi) in enumerate(zip(plan.edges,plan.edges[1:])):
        members=[row for row in rows if row["bin_index"]==i+1]
        classes.append({"index":i+1,"lower":round(float(lo),6),"upper":round(float(hi),6),
                        "count":len(members),
                        "observed_area":round(sum(row["observed_area"] for row in members),6),
                        "planned_area":round(sum(row["planned_area"] for row in members),6)})
    review=[row for row in rows if row["in_review"]]
    picture=_interval_art(view,tile,rows,plan.edges,plan)
    # 名称只进图件与 CSV；JSON 只保留存档稳定的标注编号与几何量，保证重算一致。
    stable_keys=("id","material","center","observed_px","planned_px","missing_px","observed_fraction",
                 "observed_area","planned_area","diameter_lower","diameter_upper",
                 "bin_index","bin_lower","bin_upper","in_review")
    report={"scope":tile.region.serial(),"unit":units.unit,"mode":"interval",
            "edges":[round(float(edge),6) for edge in plan.edges],
            "adopted_marks":list(plan.adopted),"grains":len(rows),
            "graded":len(rows)-len(review),"in_review":len(review),
            "classes":classes,
            "review_rows":[{"id":r["id"],"diameter_lower":r["diameter_lower"],
                            "diameter_upper":r["diameter_upper"]} for r in review],
            "regions":[{key:row[key] for key in stable_keys} for row in rows]}
    return Reading(report,{"image":Export.image(picture,"interval-grain-grading.png","轮廓等效直径上下界分档"),
                           "table":_interval_table(rows,units)})
