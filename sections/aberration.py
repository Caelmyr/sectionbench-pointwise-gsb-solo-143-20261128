from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from math import hypot
import csv
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from .common import need, number, option, whole
from .context import Export, Reading, View
from .geometry import Point
from .illumination import covered_filter
from .models import Selection
from .raster import as_rgba, font


CHANNELS={"red":0,"green":1,"blue":2}


@dataclass(frozen=True)
class FringePlan:
    scope: Selection
    rows: int
    columns: int
    shift: int
    confidence: float
    availability: float
    reference: str

    @classmethod
    def read(cls,args,view):
        scope=Selection.read(args,view.size,min_side=28,budget=1_000_000)
        rows=whole(args.get("rows",min(4,scope.region.height//14)),"取样行数",1,min(12,scope.region.height//14))
        cols=whole(args.get("columns",min(5,scope.region.width//14)),"取样列数",1,min(12,scope.region.width//14))
        width=min(scope.region.height//rows,scope.region.width//cols)
        radius=whole(args.get("radius",min(5,width//3)),"寻找色边半径",1,min(20,width//3))
        need(scope.region.area*(radius*2+1)**2<=170_000_000,"色边搜索跨度过大，请降低半径或缩小读图区")
        return cls(scope,rows,cols,radius,
                   number(args.get("confidence",.25),"最小通道相关性",.05,1),number(args.get("availability",.8),"原图覆盖",.5,1),
                   option(args.get("reference","green"),"基准通道",tuple(CHANNELS)))


def _edge_weights(source, mask):
    blurred,covered=covered_filter(source/255,mask,1.1)
    sample=(covered>=.89)&mask
    dx=gaussian_filter(blurred,1.2,order=(0,1))
    dy=gaussian_filter(blurred,1.2,order=(1,0))
    return np.hypot(dx,dy),sample


def _match(reference, channel, reference_coverage, channel_coverage, plan):
    if reference_coverage.mean()<plan.availability or channel_coverage.mean()<plan.availability:
        return {"status":"coverage","available":round(float(reference_coverage.mean()),6)}
    if np.std(reference[reference_coverage])<.005:
        return {"status":"weak"}
    border=plan.shift
    a=reference[border:-border,border:-border]
    a_valid=reference_coverage[border:-border,border:-border]
    likelihood=[]
    for x in range(-border,border+1):
        for y in range(-border,border+1):
            q=np.s_[border+y:reference.shape[0]-border+y,border+x:reference.shape[1]-border+x]
            common=channel_coverage[q]&a_valid
            if common.mean()<plan.availability:
                continue
            observed=a[common]; moved=channel[q][common]
            a1=observed-observed.mean(); b1=moved-moved.mean()
            products=float(np.linalg.norm(a1)*np.linalg.norm(b1))
            if products<=1e-6:
                continue
            corr=float(np.dot(a1,b1)/products)
            likelihood.append((corr,x,y,int(common.sum())))
    if not likelihood:
        return {"status":"weak"}
    likelihood.sort(key=lambda value:(-value[0],abs(value[1])+abs(value[2]),value[1],value[2]))
    value,x,y,count=likelihood[0]
    return {"status":"measured" if value>=plan.confidence else "weak","shift":{"x":x,"y":y},"score":round(value,7),
            "common_px":count,"at_limit":max(abs(x),abs(y))==plan.shift}


def _vector_map(tile,rows,references,unit):
    picture=as_rgba(tile.raw,tile.raw_support).convert("RGBA")
    ink=ImageDraw.Draw(picture)
    colors={"red":"#f3ab99","green":"#b1dfb7","blue":"#96b9e5"}
    for row in rows:
        ctr=tile.region.local(Point.read(row["center"]))
        ink.ellipse((ctr.x-2,ctr.y-2,ctr.x+2,ctr.y+2),fill="#f8e1a9")
        for channel in references:
            result=row["channels"][channel]
            if result["status"]!="measured":
                continue
            offset=result["shift"]
            step=5
            x=ctr.x+offset["x"]*step; y=ctr.y+offset["y"]*step
            ink.line((ctr.x,ctr.y,x,y),fill=colors[channel],width=2)
            ink.ellipse((x-2,y-2,x+2,y+2),outline=colors[channel],width=1)
    ink.text((11,10),f"CHANNEL FRINGE / 5x ARROWS ({unit})",font=font(12),fill="#e7efcf",stroke_width=1,stroke_fill="#29392f")
    return picture


def _fringe_csv(rows):
    buffer=StringIO(newline="")
    writer=csv.writer(buffer)
    writer.writerow(["cell","source x","source y","channel","status","horizontal displacement px","vertical displacement px",
                     "correlation","common pixel samples","at search limit"])
    for cell in rows:
        cx,cy=cell["center"]["x"],cell["center"]["y"]
        for channel,result in cell["channels"].items():
            correction=result.get("shift",{})
            writer.writerow([cell["cell"],cx,cy,channel,result["status"],correction.get("x"),correction.get("y"),result.get("score"),
                             result.get("common_px"),result.get("at_limit")])
    return Export(buffer.getvalue().encode(),"text/csv","channel-fringe.csv","色边网格原图偏移")


def fringe(view: View,args: dict) -> Reading:
    cfg=FringePlan.read(args,view)
    tile=view.plane(cfg.scope)
    required=[channel for channel in CHANNELS if channel!=cfg.reference]
    rows=[]
    for i,j,box in tile.region.partition(cfg.rows,cfg.columns):
        index=np.s_[box.top-tile.region.top:box.bottom-tile.region.top,box.left-tile.region.left:box.right-tile.region.left]
        original=tile.rgb[index]; mask=tile.where[index]
        filtered,support=_edge_weights(original[...,CHANNELS[cfg.reference]],mask)
        center=Point((box.left+box.right-1)/2,(box.top+box.bottom-1)/2)
        found={}
        for channel in required:
            values,present=_edge_weights(original[...,CHANNELS[channel]],mask)
            found[channel]=_match(filtered,values,support,present,cfg)
        rows.append({"cell":f"{chr(65+i)}{j+1}","center":center.serial(),"scope":box.serial(),"channels":found})
    totals={}
    for channel in required:
        used=[row["channels"][channel] for row in rows if row["channels"][channel]["status"]=="measured"]
        radius=[hypot(value["shift"]["x"],value["shift"]["y"]) for value in used]
        totals[channel]={"measured_cells":len(used),"edge_limit":sum(row["at_limit"] for row in used),
                         "median_shift_px":round(float(np.median(radius)),6) if used else None}
    result={"scope":tile.region.serial(),"coverage":round(tile.fraction(),7),"reference":cfg.reference,
            "cells":rows,"channel_statistics":totals,"unit":"px","confidence":cfg.confidence}
    return Reading(result,{"image":Export.image(_vector_map(tile,rows,required,"px"),"channel-fringe.png","原照上估计的色边方向"),
                           "table":_fringe_csv(rows)})
