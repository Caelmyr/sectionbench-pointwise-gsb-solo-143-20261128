from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from io import StringIO
from math import ceil, cos, radians, sin, sqrt
from random import Random
import csv
import numpy as np
from PIL import Image, ImageDraw

from .common import Problem, flag, key, list_of, need, number, object_of, option, string, whole
from .context import Export, Reading, View
from .geometry import Point, Rect, checked_points, unit_vector
from .models import RegionMark, Selection
from .raster import as_rgba, font, read_pixels


@dataclass(frozen=True)
class Grid:
    scope: Selection
    step: float
    rotation: float
    seed: int
    style: str
    wobble: float

    @classmethod
    def read(cls,args,view):
        return cls(Selection.read(args,view.size,min_side=10,budget=3_000_000),
                   number(args.get("step",35),"点计数格距",4,2000),
                   number(args.get("rotation",0),"取样格角",-180,180),
                   whole(args.get("seed",17),"起点种子",0,2147483647),
                   option(args.get("mode","systematic"),"取样方式",("systematic","stratified")),
                   number(args.get("wobble",.35),"格内偏移份额",0,.45))

    def grid(self) -> list[Point]:
        scope=self.scope.region
        x0=(scope.left+scope.right-1)/2
        y0=(scope.top+scope.bottom-1)/2
        need(scope.area/(self.step*self.step)<=4000,"计数点过密，增大格距或收窄样框")
        extent=ceil(sqrt(scope.width**2+scope.height**2)/self.step/2)+2
        need(extent<=130,"窄视野方向上的格数超出预算")
        local=Random(self.seed)
        dx,dy=(local.uniform(-.49,.49)*self.step for i in range(2))
        cos_theta,sin_theta=unit_vector(self.rotation)
        bucket=[]
        for y in range(-extent,extent+1):
            for x in range(-extent,extent+1):
                ix=x*self.step+dx
                iy=y*self.step+dy
                if self.style=="stratified":
                    ix+=local.uniform(-self.wobble,self.wobble)*self.step
                    iy+=local.uniform(-self.wobble,self.wobble)*self.step
                q=Point(x0+ix*cos_theta-iy*sin_theta,y0+ix*sin_theta+iy*cos_theta)
                if scope.contains(q):
                    bucket.append(q)
        need(0<len(bucket)<=4800,"无可计数采点或配置超过上限")
        return bucket


def _draw(tile, points) -> Image.Image:
    map=as_rgba(tile.raw,tile.raw_support)
    pen=ImageDraw.Draw(map)
    for i,p in enumerate(points,1):
        x,y=p["x"]-tile.region.left,p["y"]-tile.region.top
        value="#edcf8c" if p["visible"] else "#e4796f"
        pen.line((x-4,y,x+4,y),fill=value,width=1)
        pen.line((x,y-4,x,y+4),fill=value,width=1)
        if len(points)<=240:
            pen.text((x+5,y+2),str(i),fill=value,font=font(10),stroke_width=1,stroke_fill="#394639")
    return map


def grid(view: View,args: dict) -> Reading:
    plan=Grid.read(args,view)
    tile=view.plane(plan.scope)
    positions=plan.grid()
    x=np.array([q.x-tile.region.left for q in positions])
    y=np.array([q.y-tile.region.top for q in positions])
    colors,evidence=read_pixels(tile.rgb,tile.where,x,y)
    physical=view.calibration()
    points=[]
    for i,(point,seen) in enumerate(zip(positions,evidence),1):
        color=[round(float(t),5) for t in colors[i-1]] if seen else None
        points.append({**point.serial(),"visible":bool(seen),"sample":i,"rgb":color,
                       "world":physical.world(point) if physical else None})
    report={"scope":tile.region.serial(),"scheduled":len(points),"visible":int(evidence.sum()),
            "missing":len(evidence)-int(evidence.sum()),"sampling":{"step_px":plan.step,
            "rotation":plan.rotation,"seed":plan.seed,"method":plan.style,"scatter":plan.wobble}}
    return Reading(report,{"image":Export.image(_draw(tile,points),"modal-count.png","取样点格预览"),
                           "sampling":Export.json(points,"modal-points.json","计划原像点及原值")},sample_points=points)


def confidence(k: int,n: int):
    if n==0:
        return None
    z=1.959963984540054
    p=k/n
    norm=1+z*z/n
    center=(p+z*z/(2*n))/norm
    span=z*sqrt((p*(1-p)+z*z/(4*n))/n)/norm
    return [round(max(0,center-span),6),round(min(1,center+span),6)]


def summarize(occurrences: list[dict]) -> dict:
    decisions=Counter(r["decision"] for r in occurrences)
    families=Counter(r["material"] for r in occurrences if r["decision"]=="counted")
    total=sum(families.values())
    rows=[{"category":name,"decided":qty,"fraction":round(qty/total,6),"interval_95":confidence(qty,total)}
          for name,qty in families.most_common()]
    return {"total":len(occurrences),"decisions":dict(decisions),"classified":total,"material_modes":rows}


def report_table(points: list[dict], plan: dict | None = None) -> Export:
    out=StringIO(newline="")
    writer=csv.writer(out)
    if plan is None:
        summary=summarize(points)
        writer.writerow(["ordinal","actual x","actual y","original supported","decision","material","note"])
        for p in points:
            writer.writerow([p["ordinal"],p["x"],p["y"],p["visible"],p["decision"],p["material"],p["note"]])
        writer.writerow([])
        writer.writerow(["material","classified count","share","Wilson low","Wilson high"])
        for item in summary["material_modes"]:
            writer.writerow([item["category"],item["decided"],item["fraction"],*item["interval_95"]])
        return Export(out.getvalue().encode("utf-8"),"text/csv","modal-count.csv","带复查状态的点计数")
    summary=zone_summary(points,plan)
    writer.writerow(["ordinal","zone","actual x","actual y","original supported","decision","material","note"])
    for p in points:
        writer.writerow([p["ordinal"],p.get("zone",""),p["x"],p["y"],p["visible"],p["decision"],p["material"],p["note"]])
    writer.writerow([])
    writer.writerow(["zone","specimen share","minimum points","kept points","classified points"])
    for row in summary["zones"]:
        writer.writerow([row["zone"],row["share"],row["minimum"],row["total"],row["classified"]])
    writer.writerow([])
    writer.writerow(["zone","material","classified count","share in zone","Wilson low","Wilson high"])
    for row in summary["zones"]:
        for item in row["material_modes"]:
            writer.writerow([row["zone"],item["category"],item["decided"],item["fraction"],*item["interval_95"]])
    writer.writerow([])
    specimen=summary["specimen"]
    if specimen["status"]=="pending":
        writer.writerow(["specimen composition","待判","、".join(specimen["pending_zones"])+" 还没有已归类的点"])
    else:
        writer.writerow(["specimen composition","material","share of specimen"])
        for item in specimen["composition"]:
            writer.writerow(["",item["category"],item["fraction"]])
    return Export(out.getvalue().encode("utf-8"),"text/csv","zoned-count.csv","分带点计数及标本组成")


ZONE_COLORS=("#77b49e","#d5a458","#8ba1d4","#cb796c","#be96be","#99ae73","#62a6bb","#d6bf79")
ZONE_POINT_LIMIT=4800
LATTICE_LIMIT=12000


@dataclass(frozen=True)
class ZoneBand:
    name: str
    mark: str
    minimum: int
    share: float


@dataclass(frozen=True)
class ZonedPlan:
    zones: tuple[ZoneBand,...]
    step: float
    origins: tuple[Point,...]
    preference: str
    corrected: bool

    @classmethod
    def read(cls,args,view):
        available={raw["id"] for raw,_ in view.shape_marks()}
        bands=[]
        for entry in list_of(args.get("zones"),"矿相带",2,len(ZONE_COLORS)):
            item=object_of(entry,"矿相带")
            mark_id=key(item.get("mark"),"矿相带标注")
            need(mark_id in available,"矿相带标注不在当前视野的可用标注中")
            bands.append(ZoneBand(string(item.get("name"),"矿相带名称",45,True),mark_id,
                                  whole(item.get("minimum",30),"带的最低点数",1,ZONE_POINT_LIMIT),
                                  number(item.get("share"),"带的面积份额",0.0001,1)))
        need(len({band.mark for band in bands})==len(bands),"矿相带标注不能重复")
        need(len({band.name.casefold() for band in bands})==len(bands),"矿相带名称重复")
        need(abs(sum(band.share for band in bands)-1)<=.005,"各带面积份额之和应为 1")
        return cls(tuple(bands),number(args.get("step",35),"点计数格距",4,2000),
                   tuple(checked_points(args.get("origins"),"候选格网起点",view.size,1,12)),
                   option(args.get("preference","balance"),"格网取舍",("coverage","balance")),
                   flag(args.get("corrected",True),"采用照明修正"))


def _lattice(origin: Point, step: float, width: int, height: int):
    xs=origin.x+np.arange(-ceil(origin.x/step),int((width-origin.x)/step)+1)*step
    ys=origin.y+np.arange(-ceil(origin.y/step),int((height-origin.y)/step)+1)*step
    xs=xs[(xs>=0)&(xs<width)]
    ys=ys[(ys>=0)&(ys<height)]
    grid_x,grid_y=np.meshgrid(xs,ys)
    return grid_x.ravel(),grid_y.ravel()


def _membership(mark: RegionMark, xs, ys) -> np.ndarray:
    xi=np.floor(xs).astype(int)
    yi=np.floor(ys).astype(int)
    box=mark.rect
    picked=(xi>=box.left)&(xi<box.right)&(yi>=box.top)&(yi<box.bottom)
    if mark.path is None:
        return picked
    inside=np.zeros(xs.shape,dtype=bool)
    mask=mark.path.mask(box)
    inside[picked]=mask[yi[picked]-box.top,xi[picked]-box.left]
    return inside


def _draw_zoned(tile, marks, zones, points, dropped) -> Image.Image:
    map=as_rgba(tile.raw,tile.raw_support)
    pen=ImageDraw.Draw(map)
    tones={}
    for mark,zone,color in zip(marks,zones,ZONE_COLORS):
        tones[zone.name]=color
        if mark.path is not None:
            pen.polygon([p.tuple() for p in mark.path.points],outline=color,width=2)
        else:
            box=mark.rect
            pen.rectangle((box.left,box.top,box.right-1,box.bottom-1),outline=color,width=2)
        pen.text((mark.rect.left+4,mark.rect.top+4),zone.name,fill=color,font=font(13),
                 stroke_width=1,stroke_fill="#394639")
    for x,y in dropped:
        pen.line((x-2,y,x+2,y),fill="#9a9a92",width=1)
        pen.line((x,y-2,x,y+2),fill="#9a9a92",width=1)
    for i,p in enumerate(points,1):
        x,y=p["x"],p["y"]
        value=tones[p["zone"]]
        pen.line((x-4,y,x+4,y),fill=value,width=1)
        pen.line((x,y-4,x,y+4),fill=value,width=1)
        if len(points)<=240:
            pen.text((x+5,y+2),str(i),fill=value,font=font(10),stroke_width=1,stroke_fill="#394639")
    return map


def zoned_grid(view: View,args: dict) -> Reading:
    plan=ZonedPlan.read(args,view)
    lookup={raw["id"]:mark for raw,mark in view.shape_marks()}
    marks=[lookup[band.mark] for band in plan.zones]
    tile=view.full_plane(plan.corrected)
    width,height=tile.region.width,tile.region.height
    candidates=[]
    evaluations=[]
    for origin in plan.origins:
        xs,ys=_lattice(origin,plan.step,width,height)
        need(len(xs)<=LATTICE_LIMIT,"格点过密，增大格距")
        hits=np.stack([_membership(mark,xs,ys) for mark in marks])
        colors,support=read_pixels(tile.rgb,tile.where,xs,ys)
        keep=support&hits.any(axis=0)
        counts=[0]*len(plan.zones)
        assign=np.full(len(xs),-1,dtype=np.int64)
        for i in np.nonzero(keep)[0]:
            covering=np.nonzero(hits[:,i])[0]
            target=int(min(covering,key=lambda z:(counts[z],z)))
            assign[i]=target
            counts[target]+=1
        kept=int(keep.sum())
        shortfall={band.name:band.minimum-got for band,got in zip(plan.zones,counts) if got<band.minimum}
        candidates.append({"origin":origin.serial(),"lattice":int(len(xs)),"kept":kept,
                           "counts":{band.name:got for band,got in zip(plan.zones,counts)},
                           "over_limit":kept>ZONE_POINT_LIMIT,"meets":not shortfall,"shortfall":shortfall})
        evaluations.append((xs,ys,colors,support,hits,keep,assign))
    usable=[i for i,candidate in enumerate(candidates) if candidate["meets"] and not candidate["over_limit"]]
    if not usable:
        parts=[]
        for candidate in candidates:
            origin=candidate["origin"]
            head=f"起点({origin['x']:g},{origin['y']:g})"
            if candidate["over_limit"]:
                parts.append(f"{head}留点 {candidate['kept']} 超过上限 {ZONE_POINT_LIMIT}")
            else:
                parts.append(head+"："+"、".join(f"{name} 差 {gap}" for name,gap in candidate["shortfall"].items()))
        raise Problem("各候选格网起点都没能让每条带达到最低点数；"+"；".join(parts)+
                      "。请补充候选起点、调整格距或各带最低点数",422,"shortfall")
    def spread(index):
        values=list(candidates[index]["counts"].values())
        return max(values)-min(values)
    if plan.preference=="coverage":
        chosen=min(usable,key=lambda i:(-candidates[i]["kept"],spread(i),i))
    else:
        chosen=min(usable,key=lambda i:(spread(i),-candidates[i]["kept"],i))
    xs,ys,colors,support,hits,keep,assign=evaluations[chosen]
    physical=view.calibration()
    points=[]
    assignment=[]
    for ordinal,i in enumerate(np.nonzero(keep)[0],1):
        zone=int(assign[i])
        assignment.append(zone)
        point=Point(float(xs[i]),float(ys[i]))
        points.append({**point.serial(),"visible":True,"sample":ordinal,"zone":plan.zones[zone].name,
                       "rgb":[round(float(t),5) for t in colors[i]],
                       "world":physical.world(point) if physical else None})
    dropped=np.nonzero(hits.any(axis=0)&~support)[0]
    overlap=int((hits.sum(axis=0)[keep]>1).sum())
    zones_record=[{"name":band.name,"mark":band.mark,"minimum":band.minimum,"share":band.share} for band in plan.zones]
    plan_record={"step":plan.step,"origin":plan.origins[chosen].serial(),"preference":plan.preference,
                 "zones":zones_record,"assignment":assignment}
    report={"scope":tile.region.serial(),"step":plan.step,"preference":plan.preference,"zones":zones_record,
            "candidates":candidates,"chosen":chosen,"kept":len(points),
            "unobservable_in_zone":int(len(dropped)),"overlap_points":overlap,
            "assignment_rule":"重叠点归当前已分点数最少的带，并列时按带的顺序",
            "plan":plan_record}
    image=_draw_zoned(tile,marks,plan.zones,points,[(float(xs[i]),float(ys[i])) for i in dropped[:4000]])
    return Reading(report,{"image":Export.image(image,"zoned-count.png","分带取样点格预览"),
                           "sampling":Export.json(points,"zoned-points.json","分带计划原像点及原值")},
                   sample_points=points)


def attach_zones(points: list[dict], plan: dict) -> list[dict]:
    zones=plan["zones"]
    assignment=plan["assignment"]
    return [{**row,"zone":zones[assignment[row["ordinal"]-1]]["name"]} for row in points]


def zone_summary(occurrences: list[dict], plan: dict) -> dict:
    zones=plan["zones"]
    assignment=plan["assignment"]
    grouped=[[] for _ in zones]
    for row in occurrences:
        grouped[assignment[row["ordinal"]-1]].append(row)
    zone_rows=[{"zone":zone["name"],"share":zone["share"],"minimum":zone["minimum"],**summarize(rows)}
               for zone,rows in zip(zones,grouped)]
    pending=[row["zone"] for row in zone_rows if row["classified"]==0]
    if pending:
        specimen={"status":"pending","label":"待判","pending_zones":pending,"composition":[]}
    else:
        pooled={}
        for row in zone_rows:
            for item in row["material_modes"]:
                pooled[item["category"]]=pooled.get(item["category"],0)+row["share"]*item["fraction"]
        composition=[{"category":name,"fraction":round(value,6)}
                     for name,value in sorted(pooled.items(),key=lambda pair:-pair[1])]
        specimen={"status":"ready","label":"已汇总","pending_zones":[],"composition":composition}
    decisions=Counter(row["decision"] for row in occurrences)
    return {"total":len(occurrences),"decisions":dict(decisions),
            "classified":sum(row["classified"] for row in zone_rows),
            "zones":zone_rows,"specimen":specimen}
