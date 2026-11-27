from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from math import ceil, cos, pi, sin
import csv
import numpy as np
from PIL import Image, ImageDraw

from .common import need, number, option, whole
from .context import Export, Reading, View, summary_array
from .geometry import Point, Rect
from .models import Selection
from .raster import as_rgba, font, gray, read_pixels


@dataclass(frozen=True)
class Spokes:
    center: Point
    selection: Selection
    skip: float
    end: float
    step: float
    start_angle: float
    rays: int
    window: int
    measure: str
    threshold: float

    @classmethod
    def read(cls,args,view):
        scope=Selection.read(args,view.size,min_side=14,budget=1_700_000)
        initial=[(scope.region.left+scope.region.right-1)/2,(scope.region.top+scope.region.bottom-1)/2]
        center=Point.read(args.get("center",initial),"辐射中心原像点")
        need(scope.region.contains(center),"辐射中心要在读图框内")
        inside=min(scope.region.width,scope.region.height)
        end=number(args.get("outer",min(65,inside*.42)),"读到外半径 px",3,max(view.size)*1.42)
        skip=number(args.get("inner",0),"起始半径 px",0,end-.5)
        step=number(args.get("step",2),"半径步长 px",.5,70)
        need((end-skip)/step<=850,"半径取点数量过多")
        return cls(center,scope,skip,end,step,number(args.get("bearing",0),"首条读线角度",-360,360),
                   whole(args.get("rays",24),"角向读线数量",4,90),whole(args.get("width",3),"各辐射法向宽",1,19),
                   option(args.get("channel","luma"),"分析通道",("luma","red","green","blue")),
                   number(args.get("transition",.22),"明显的暗亮变化",.01,.95))


def _distances(cfg):
    count=max(2,int(ceil((cfg.end-cfg.skip)/cfg.step))+1)
    return np.linspace(cfg.skip,cfg.end,count)


def _raw_spokes(cfg,tile,radii):
    angles=np.radians(cfg.start_angle+np.arange(cfg.rays)*360./cfg.rays)
    h=np.linspace(-(cfg.window-1)/2,(cfg.window-1)/2,cfg.window)
    cp=np.cos(angles)[:,None,None]; sp=np.sin(angles)[:,None,None]
    x=cfg.center.x-tile.region.left+cp*radii[None,:,None]-sp*h[None,None,:]
    y=cfg.center.y-tile.region.top+sp*radii[None,:,None]+cp*h[None,None,:]
    picked,valid=read_pixels(tile.rgb,tile.where,x,y)
    signal=gray(picked) if cfg.measure=="luma" else picked[..., ("red","green","blue").index(cfg.measure)]/255.
    count=valid.sum(axis=2)
    value=(signal*valid).sum(axis=2)/np.maximum(count,1)
    return angles,value,count


def _edge(values, seen, radii, threshold):
    if len(values)<2:
        return None
    accepted=seen[:-1]&seen[1:]
    delta=np.diff(values)
    candidates=np.flatnonzero(accepted&(abs(delta)>=threshold))
    if not len(candidates):
        return None
    index=int(candidates[np.argmax(abs(delta[candidates]))])
    return {"radius_px":round(float((radii[index]+radii[index+1])/2),5),"change":round(float(delta[index]),6),
            "previous":int(index),"following":index+1}


def _direction(view,angle):
    scale=view.calibration()
    if not scale:
        return None
    matrix=np.array(scale.transform.matrix)
    direction=matrix@np.array([cos(angle),sin(angle)])
    return {"um_per_px":float(np.linalg.norm(direction)),"bearing":float(np.degrees(np.arctan2(direction[1],direction[0]))%360)}


def _point(off, bearing, r):
    return Point(off.x+cos(bearing)*r,off.y+sin(bearing)*r)


def _spoke_table(entries):
    stream=StringIO(newline="")
    writer=csv.writer(stream)
    writer.writerow(["ray","original degrees","radius px","radius um","original x","original y","valid neighbors","value"])
    for ray in entries:
        for sample in ray["samples"]:
            point=sample["original"]
            writer.writerow([ray["ray"],ray["image_bearing"],sample["radius_px"],sample["radius_um"],point["x"],point["y"],
                             sample["support"],sample["value"]])
    return Export(stream.getvalue().encode(),"text/csv","radial-observations.csv","各原图半径取样点")


def _ring_observations(cfg,view,radii,theta,values,counts):
    rows=[]
    required=(cfg.window+1)//2
    for i,ang in enumerate(theta):
        ruler=_direction(view,ang)
        samples=[]
        valid=counts[i]>=required
        for j,radius in enumerate(radii):
            center=_point(cfg.center,ang,radius)
            samples.append({"radius_px":round(float(radius),5),"original":center.serial(),
                            "radius_um":round(float(radius)*ruler["um_per_px"],5) if ruler else None,
                            "support":int(counts[i,j]),"value":round(float(values[i,j]),6) if valid[j] else None})
        winner=_edge(values[i],valid,radii,cfg.threshold)
        if winner:
            winner["original"]=_point(cfg.center,ang,winner["radius_px"]).serial()
            winner["radius_um"]=round(winner["radius_px"]*ruler["um_per_px"],5) if ruler else None
        rows.append({"ray":i+1,"image_bearing":round(float(np.degrees(ang)%360),6),
                     "physical_bearing":round(ruler["bearing"],6) if ruler else None,"accepted":int(valid.sum()),
                     "samples":samples,"strongest_transition":winner})
    return rows


def _source_picture(cfg,tile,rows):
    sheet=as_rgba(tile.raw,tile.raw_support).convert("RGBA")
    brush=ImageDraw.Draw(sheet)
    center=tile.region.local(cfg.center)
    for row in rows:
        angle=np.radians(row["image_bearing"])
        p1=_point(center,angle,cfg.skip); p2=_point(center,angle,cfg.end)
        brush.line((*p1.tuple(),*p2.tuple()),fill="#98bdab",width=1)
        selected=row["strongest_transition"]
        if selected:
            observed=tile.region.local(Point.read(selected["original"]))
            size=3
            brush.rectangle((observed.x-size,observed.y-size,observed.x+size,observed.y+size),fill="#eab17c")
    brush.ellipse((center.x-4,center.y-4,center.x+4,center.y+4),fill="#f5edbc",outline="#314638")
    return sheet


def _ring_chart(cfg,radii,values,counts):
    valid=counts>=(cfg.window+1)//2
    color=np.empty((*valid.shape,3),dtype=np.uint8)
    # Pale yellow represents strong intensity and slate represents a missing read.
    low=(49,66,58); high=(240,215,138)
    for n in range(3):
        color[...,n]=np.where(valid,np.rint(low[n]+values*(high[n]-low[n])),(67,60,77)[n]).astype(np.uint8)
    strip=Image.fromarray(color).resize((720,350),Image.Resampling.NEAREST)
    frame=Image.new("RGB",(800,435),"#29392f")
    frame.paste(strip,(52,45))
    ink=ImageDraw.Draw(frame)
    ink.text((54,10),"RADIAL INTENSITY / OBSERVED STRIPS",fill="#b5d1b2",font=font(15))
    for ratio in (0,.25,.5,.75,1):
        x=52+round(ratio*720)
        value=(radii[-1]-radii[0])*ratio+radii[0]
        ink.text((x-9,407),f"{value:g}",font=font(10),fill="#f3e9c6")
        y=45+round(ratio*350)
        deg=(cfg.start_angle+ratio*360)%360
        ink.text((13,y-4),f"{deg:g}°",font=font(10),fill="#b9d1ba")
        ink.line((x,396,x,402),fill="#b2c5a3",width=1)
    return frame


def radial(view: View,args: dict) -> Reading:
    cfg=Spokes.read(args,view)
    tile=view.plane(cfg.selection)
    radii=_distances(cfg)
    angles,values,counts=_raw_spokes(cfg,tile,radii)
    rows=_ring_observations(cfg,view,radii,angles,values,counts)
    rings=[]
    accepted=counts>=(cfg.window+1)//2
    for j,radius in enumerate(radii):
        visible=accepted[:,j]
        rings.append({"radius_px":round(float(radius),6),"valid_rays":int(visible.sum()),"value":summary_array(values[:,j][visible])})
    transitions=[q["strongest_transition"]["radius_px"] for q in rows if q["strongest_transition"]]
    report={"scope":tile.region.serial(),"origin":cfg.center.serial(),"channel":cfg.measure,"ray_count":cfg.rays,
            "threshold":cfg.threshold,"rays":rows,"rings":rings,"transition_radii_px":summary_array(np.array(transitions)),
            "missing_samples":int((~accepted).sum()),"valid_samples":int(accepted.sum())}
    return Reading(report,{"image":Export.image(_source_picture(cfg,tile,rows),"radial-overlay.png","原照辐射观测与边变点"),
                           "bands":Export.image(_ring_chart(cfg,radii,values,counts),"radial-bands.png","角度、距离与实照读值"),
                           "table":_spoke_table(rows)})
