from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from itertools import combinations
import csv
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label

from .common import key, list_of, need, number, object_of, option, string, whole
from .context import Export, Reading, View
from .geometry import Rect
from .models import Selection
from .raster import as_rgba, field_color, font


COLORS=("#77b49e","#d5a458","#8ba1d4","#cb796c","#be96be","#99ae73","#62a6bb","#d6bf79")
GROUPS=("mineral","void","rim","opaque","control")


@dataclass(frozen=True)
class Constituent:
    name: str
    ids: tuple[str,...]
    kinds: tuple[str,...]
    color: str

    @classmethod
    def read(cls, raw, ordinal):
        values=object_of(raw,"组分")
        name=string(values.get("name"),"组分名称",45,True)
        ids=tuple(key(item,"底图标注") for item in list_of(values.get("marks",[]),"区域标注",0,50))
        kinds=tuple(option(v,"标注类别",GROUPS) for v in list_of(values.get("kinds",[]),"按标注类型",0,len(GROUPS)))
        need(bool(ids or kinds),"每个组分至少需要原像标注或类型")
        tint=string(values.get("color",COLORS[ordinal]),"组分显示色",7,True)
        field_color(tint)
        return cls(name,ids,kinds,tint)


@dataclass(frozen=True)
class ModalPlan:
    selection: Selection
    classes: list[Constituent]
    grid: int
    required: float
    scheme: str
    island_limit: int

    @classmethod
    def read(cls, args, view):
        defaults=[{"name":kind,"kinds":[kind]} for kind in GROUPS[:-1]]
        classes=[Constituent.read(q,i) for i,q in enumerate(list_of(args.get("classes",defaults),"岩相组分",1,len(COLORS)))]
        need(len({p.name.casefold() for p in classes})==len(classes),"组分名称重复")
        select=Selection.read(args,view.size,min_side=15,budget=1_100_000)
        return cls(select,classes,whole(args.get("grid",4),"清点方格数",1,min(15,select.region.height,select.region.width)),
                   number(args.get("minimum_coverage",.75),"最低观察比例",.05,1),
                   option(args.get("conflict","flag"),"重叠判断",("flag","first")),
                   whole(args.get("minimum_patch",25),"最小未录区域",1,10000))


def rasters(plan,view,tile):
    lookup=view.shape_marks(plan.selection.omitted)
    known={raw["id"] for raw,_ in lookup}
    classes=[]
    used=[]
    for group in plan.classes:
        need(set(group.ids)<=known,"组分表存在不在当前可用原图上的标注")
        picked=np.zeros(tile.shape,dtype=bool)
        sources=[]
        for record,mark in lookup:
            if record["id"] in group.ids or mark.material in group.kinds:
                geometry=mark.mask(tile.region)
                if geometry.any():
                    picked|=geometry
                    sources.append({"label":mark.label,"id":record["id"],"visible":int((geometry&tile.where).sum()),
                                    "source":mark.rect.serial()})
        classes.append(picked)
        used.append(sources)
    stack=np.stack(classes)
    mark_count=stack.sum(axis=0)
    classification=np.argmax(stack,axis=0).astype(np.int8)
    classification[mark_count==0]=-1
    if plan.scheme=="flag":
        classification[mark_count>1]=-2
    classification[~tile.where]=-3
    return stack,mark_count,classification,used


def _areas(table, visible, area_unit, names):
    examined=int(visible.sum())
    pixels=visible.size
    determined=int((table>=0).sum())
    def one(value):
        got=int((table==value).sum())
        return {"pixels":got,"pct_observed":round(got*100/examined,6) if examined else None,
                "pct_labeled":round(got*100/determined,6) if determined and value>=0 else None,
                "area_um2":round(got*area_unit,6) if area_unit is not None else None}
    return {"observed_px":examined,"missing_px":pixels-examined,"observed_fraction":round(examined/pixels,6),
            "assigned_px":determined,"unmapped":one(-1),"conflict":one(-2),
            "constituents":[{"name":kind,**one(index)} for index,kind in enumerate(names)]}


def _patches(source,table,threshold):
    index,amount=label(table==-1)
    size=np.bincount(index.ravel())
    accepted=np.where(size[1:]>=threshold)[0]+1
    candidates=sorted(accepted,key=lambda value:(-size[value],value))[:30]
    records=[]
    for candidate in candidates:
        y,x=np.nonzero(index==candidate)
        scope=Rect(source.left+int(x.min()),source.top+int(y.min()),source.left+int(x.max())+1,source.top+int(y.max())+1)
        records.append({"pixels":int(size[candidate]),"source":scope.serial(),
                        "centroid":{"x":round(float(x.mean()+source.left),3),"y":round(float(y.mean()+source.top),3)}})
    return {"islands":int(amount),"large_islands":len(accepted),"windows":records}


def _physical_length(transform, vertical):
    if transform is None:
        return 1.
    matrix=np.asarray(transform.matrix)
    return float(np.linalg.norm(matrix[:,1 if vertical else 0]))


def _topology(table, scale, names):
    sides=((table[:,1:],table[:,:-1],True),(table[1:,:],table[:-1,:],False))
    connections=[]
    for a,b in combinations(range(len(names)),2):
        found=[]
        length=0.
        for lhs,rhs,vertical in sides:
            # Count every observed shared edge once, regardless of its traversal order.
            total=int((((lhs==a)&(rhs==b))|((lhs==b)&(rhs==a))).sum())
            found.append(total)
            length+=total*_physical_length(scale,vertical)
        if sum(found):
            connections.append({"one":names[a],"two":names[b],"horizontal_px":found[1],"vertical_px":found[0],
                                "total_edges":sum(found),"length":round(length,7),"unit":"um" if scale else "px"})
    return connections


def _table(rows,names):
    output=StringIO(newline="")
    writer=csv.writer(output)
    writer.writerow(["cell","original left","original top","original right","original bottom","observed pixels",
                     "missing pixels","observed fraction","unmapped pixels","conflict pixels",*names])
    for row in rows:
        source=row["source"]
        writer.writerow([row["cell"],source["left"],source["top"],source["right"],source["bottom"],row["observed_px"],
                         row["missing_px"],row["observed_fraction"],row["unmapped"]["pixels"],row["conflict"]["pixels"],
                         *[value["pixels"] for value in row["constituents"]]])
    return Export(output.getvalue().encode(),"text/csv","modal-areas.csv","各格原照组分证据")


def _paint(tile,table,classes,rows):
    source=as_rgba(tile.raw,tile.raw_support).convert("RGBA")
    overlay=np.zeros((*tile.shape,4),dtype=np.uint8)
    for idx,constituent in enumerate(classes):
        overlay[table==idx]=(*field_color(constituent.color),150)
    overlay[table==-2]=(216,105,89,215)
    overlay[table==-3]=(61,63,85,212)
    overlay[table==-1]=(218,211,169,48)
    diagram=Image.alpha_composite(source,Image.fromarray(overlay))
    ink=ImageDraw.Draw(diagram)
    for row in rows:
        scope=row["source"]
        x0,y0=scope["left"]-tile.region.left,scope["top"]-tile.region.top
        x1,y1=scope["right"]-tile.region.left-1,scope["bottom"]-tile.region.top-1
        ink.rectangle((x0,y0,x1,y1),outline="#303f35",width=1)
        if x1-x0>28 and y1-y0>19:
            txt=row["cell"]+(" !" if not row["ready"] else "")
            ink.text((x0+3,y0+3),txt,font=font(12),fill="#fbf4db",stroke_width=1,stroke_fill="#252f27")
    return diagram


def modal(view: View,args: dict) -> Reading:
    plan=ModalPlan.read(args,view)
    tile=view.plane(plan.selection)
    stack,mark_count,table,used=rasters(plan,view,tile)
    calibration=view.calibration()
    scale=calibration.transform if calibration else None
    area=abs(scale.determinant()) if scale else None
    names=[group.name for group in plan.classes]
    rows=[]
    for row,col,scope in tile.region.partition(plan.grid,plan.grid):
        local=np.s_[scope.top-tile.region.top:scope.bottom-tile.region.top,scope.left-tile.region.left:scope.right-tile.region.left]
        measured=_areas(table[local],tile.where[local],area,names)
        measured.update(row=row+1,col=col+1,cell=f"{chr(65+row)}{col+1}",source=scope.serial(),
                        ready=measured["observed_fraction"]>=plan.required)
        rows.append(measured)
    overlap=[]
    for i,j in combinations(range(len(names)),2):
        together=int((stack[i]&stack[j]&tile.where).sum())
        if together:
            overlap.append({"one":names[i],"two":names[j],"covered_pixels":together})
    total=_areas(table,tile.where,area,names)
    report={"source":tile.region.serial(),"mode":plan.scheme,"minimum_coverage":plan.required,"totals":total,
            "overlap_pixels":int(((mark_count>1)&tile.where).sum()),"overlap":overlap,"grid":rows,
            "assigned_classes":[{"name":name,"marks":ref} for name,ref in zip(names,used)],
            "contact_edges":_topology(table,scale,names),"unmapped_regions":_patches(tile.region,table,plan.island_limit)}
    return Reading(report,{"image":Export.image(_paint(tile,table,plan.classes,rows),"modal-grid.png","岩相组分及观测覆盖"),
                           "table":_table(rows,names)})


@dataclass(frozen=True)
class TransectPlan:
    local: ModalPlan
    columns: int
    along: str
    threshold: float

    @classmethod
    def read(cls,args,view):
        selection=ModalPlan.read(args,view)
        along=option(args.get("axis","horizontal"),"样带方向",("horizontal","vertical"))
        length=selection.selection.region.width if along=="horizontal" else selection.selection.region.height
        return cls(selection,whole(args.get("bands",12),"样带分段数",2,min(80,length)),along,
                   number(args.get("composition_shift",.25),"相邻段组分变化限",0,1))


def _transition(a,b,names):
    arrays=[]
    for piece in (a,b):
        counts=np.array([value["pixels"] for value in piece["constituents"]],dtype=float)
        arrays.append(counts/counts.sum() if counts.sum() else None)
    if any(x is None for x in arrays):
        return {"shift":None,"class_shift":None,"leading":None}
    delta=arrays[1]-arrays[0]
    return {"shift":round(float(abs(delta).sum()/2),6),"class_shift":[round(float(x),7) for x in delta],
            "leading":names[int(np.argmax(abs(delta)))]}


def _strip_sheet(rows, names, colors, transitions):
    paper=Image.new("RGB",(762,390),"#25372e")
    pen=ImageDraw.Draw(paper)
    pen.text((32,20),"COMPOSITION TRANSECT / ORIGINAL INTERVALS",font=font(15),fill="#d4e7c5")
    step=682/len(rows)
    for i,row in enumerate(rows):
        start=291.
        left=40+i*step
        for item,color in zip(row["constituents"],colors):
            upper=start-(item["pct_observed"] or 0)*2.04
            if upper<start:
                pen.rectangle((left,upper,left+max(step-1,1),start),fill=color)
            start=upper
        if i%max(1,len(rows)//12)==0:
            pen.text((left,301),str(i+1),font=font(11),fill="#c0d3b7")
    for entry in transitions:
        if entry["flagged"]:
            x=40+(entry["to"]-1)*step
            pen.line((x,71,x,292),fill="#f4e4a9",width=2)
    for i,(name,color) in enumerate(zip(names,colors)):
        x=41+(i%4)*169
        y=338+i//4*20
        pen.rectangle((x,y,x+11,y+11),fill=color)
        pen.text((x+16,y),name[:20],font=font(10),fill="#ecf0d8")
    return paper


def transect(view: View,args: dict) -> Reading:
    cnf=TransectPlan.read(args,view)
    tile=view.plane(cnf.local.selection)
    _,_,classified,_=rasters(cnf.local,view,tile)
    names=[p.name for p in cnf.local.classes]
    ruler=view.calibration()
    area=abs(ruler.transform.determinant()) if ruler else None
    vertical=cnf.along=="vertical"
    shard=tile.region.partition(cnf.columns if vertical else 1,1 if vertical else cnf.columns)
    parts=[]
    for i,(_,_,rect) in enumerate(shard,1):
        section=np.s_[rect.top-tile.region.top:rect.bottom-tile.region.top,rect.left-tile.region.left:rect.right-tile.region.left]
        row=_areas(classified[section],tile.where[section],area,names)
        row.update(cell=i,source=rect.serial(),ready=row["observed_fraction"]>=cnf.local.required)
        parts.append(row)
    reports=[]
    for index,one in enumerate(parts[:-1]):
        two=parts[index+1]
        value=_transition(one,two,names)
        approved=one["ready"] and two["ready"] and value["shift"] is not None
        reports.append({"from":index+1,"to":index+2,"covered":approved,
                        "flagged":approved and value["shift"]>=cnf.threshold,**value})
    chart=_strip_sheet(parts,names,[group.color for group in cnf.local.classes],reports)
    packet={"scope":tile.region.serial(),"axis":cnf.along,"bands":parts,"transitions":reports}
    return Reading(packet,{"image":Export.image(chart,"modal-transect.png","岩相横截带与图变"),"table":_table(parts,names)})
