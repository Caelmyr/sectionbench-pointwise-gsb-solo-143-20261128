from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from io import StringIO
from math import ceil, cos, radians, sin, sqrt
from random import Random
import csv
import numpy as np
from PIL import Image, ImageDraw

from .common import need, number, option, whole
from .context import Export, Reading, View
from .geometry import Point, Rect, unit_vector
from .models import Selection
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


def report_table(points: list[dict]) -> Export:
    summary=summarize(points)
    out=StringIO(newline="")
    writer=csv.writer(out)
    writer.writerow(["ordinal","actual x","actual y","original supported","decision","material","note"])
    for p in points:
        writer.writerow([p["ordinal"],p["x"],p["y"],p["visible"],p["decision"],p["material"],p["note"]])
    writer.writerow([])
    writer.writerow(["material","classified count","share","Wilson low","Wilson high"])
    for item in summary["material_modes"]:
        writer.writerow([item["category"],item["decided"],item["fraction"],*item["interval_95"]])
    return Export(out.getvalue().encode("utf-8"),"text/csv","modal-count.csv","带复查状态的点计数")
