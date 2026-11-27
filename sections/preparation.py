from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from math import acos, ceil, degrees, floor, hypot, log10
import csv
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, maximum_filter

from .common import flag, list_of, need, number, object_of, option, string, whole
from .context import Export, Reading, View, summary_array
from .geometry import Point, Rect, Transform, fit_affine
from .models import Selection
from .raster import as_rgba, font, gray, read_pixels


@dataclass(frozen=True)
class CropPlan:
    scope: Selection
    background: str
    pixels: int
    ruler: bool
    trace: bool
    coordinates: bool

    @classmethod
    def read(cls,args,view):
        return cls(Selection.read(args,view.size,min_side=8,budget=1_000_000),
                   option(args.get("background","transparent"),"空白底",("transparent","black","white","slate")),
                   whole(args.get("magnification",1),"裁片放大",1,6),
                   flag(args.get("ruler",True),"添加量尺"),flag(args.get("marks",False),"显示标注"),
                   flag(args.get("coordinates",True),"原像坐标边框"))


def _nice_length(value):
    exponent=floor(log10(value))
    root=10**exponent
    return max(q*root for q in (1,2,5) if q*root<=value)


def _ruler(view,box,zoom):
    scale=view.calibration()
    if scale is None:
        return None
    physical=np.asarray(scale.transform.matrix)
    per_px=float(np.linalg.norm(physical[:,0]))
    length=_nice_length(box.width*per_px*.28)
    return {"length_um":round(length,8),"native_pixels":round(length/per_px,7),
            "printed_pixels":round(length/per_px*zoom,7),"style":"horizontal"}


def _frame_area(frame,padding):
    x,y=frame.size
    return (padding,padding,padding+x,padding+y)


def _crop_frame(output,box,zoom,border):
    margin=24 if border else 0
    canvas=Image.new("RGBA",(output.width+2*margin,output.height+2*margin),(42,53,49,255) if border else (0,0,0,0))
    body=_frame_area(output,margin)
    canvas.alpha_composite(output,(margin,margin))
    if border:
        draw=ImageDraw.Draw(canvas)
        step_view=max(10,ceil(max(box.width,box.height)/8/10)*10)
        for position in range((box.left//step_view+1)*step_view,box.right,step_view):
            x=margin+(position-box.left)*zoom
            draw.line((x,margin-3,x,margin), fill="#cedac4",width=1)
            draw.text((x-5,margin-15),str(position),font=font(9),fill="#cedac4")
        for position in range((box.top//step_view+1)*step_view,box.bottom,step_view):
            y=margin+(position-box.top)*zoom
            draw.line((margin-3,y,margin,y),fill="#cedac4",width=1)
            draw.text((2,y-4),str(position),font=font(9),fill="#cedac4")
    return canvas,body


def _draw_ruler(picture,body,reading):
    pen=ImageDraw.Draw(picture)
    left,top,right,bottom=body
    origin_x=left+max(4,int((right-left)*.043))
    origin_y=bottom-max(5,int((bottom-top)*.076))
    extent=max(1,round(reading["printed_pixels"]))
    title=f"{reading['length_um']:g} um"
    ink="#f0e8b7"
    if right-left>75 and bottom-top>35:
        width=max(36,extent+8)
        pen.rectangle((origin_x-4,origin_y-17,origin_x+width,origin_y+4),fill="#27342d")
        pen.text((origin_x,origin_y-15),title,fill=ink,font=font(10))
    pen.line((origin_x,origin_y,origin_x+extent,origin_y),fill=ink,width=2)
    for x in (origin_x,origin_x+extent):
        pen.line((x,origin_y-3,x,origin_y+2),fill=ink,width=1)
    reading["image_start"]={"x":origin_x,"y":origin_y}
    reading["image_end"]={"x":origin_x+extent,"y":origin_y}


def crop(view: View,args: dict) -> Reading:
    plan=CropPlan.read(args,view)
    tile=view.plane(plan.scope)
    width,height=tile.region.width*plan.pixels,tile.region.height*plan.pixels
    need(width*height<=5_000_000 and max(width,height)<=3200,"裁片显示大于像素预算")
    selected=as_rgba(tile.rgb,tile.where)
    if plan.trace:
        overlay=view.image_with_marks().crop(tile.region.tuple()).convert("RGBA")
        alpha=np.asarray(overlay)[...,3].copy()
        alpha[~tile.where]=0
        overlay.putalpha(Image.fromarray(alpha))
        selected=Image.blend(selected,overlay,.55)
    picture=selected.resize((width,height),Image.Resampling.NEAREST)
    if plan.background!="transparent":
        backgrounds={"white":"#f4f3e5","black":"#171c19","slate":"#5d685e"}
        under=Image.new("RGBA",picture.size,backgrounds[plan.background])
        picture=Image.alpha_composite(under,picture)
    output,body=_crop_frame(picture,tile.region,plan.pixels,plan.coordinates)
    ruler=_ruler(view,tile.region,plan.pixels) if plan.ruler else None
    if ruler:
        _draw_ruler(output,body,ruler)
    data={"original_scope":tile.region.serial(),"screen":{"left":body[0],"top":body[1],"right":body[2],"bottom":body[3]},
          "magnification":plan.pixels,"observed_pixels":tile.available,"observed_fraction":round(tile.fraction(),7),
          "background":plan.background,"ruler":ruler,"dimensions":[output.width,output.height],
          "with_marks":plan.trace,"returned_coordinates":"original pixel centers"}
    return Reading(data,{"image":Export.image(output,"microscope-crop.png","原像裁片及实尺"),
                         "record":Export.json(data,"microscope-crop.json","裁片的原图坐标记录")})


def crop_return(view: View,payload: dict,point: Point) -> dict:
    from .context import sample_point
    screen=payload["screen"]
    if not (screen["left"]<=point.x<screen["right"] and screen["top"]<=point.y<screen["bottom"]):
        return {"evidence":"outside_crop","source":None}
    box=payload["original_scope"]
    x=floor((point.x-screen["left"])/payload["magnification"])+box["left"]
    y=floor((point.y-screen["top"])/payload["magnification"])+box["top"]
    return {"source":{"x":x,"y":y},"output":point.serial(),"observed":sample_point(view,Point(x,y),2,False)}


@dataclass(frozen=True)
class Target:
    name: str
    expected: Point
    start: Point

    @classmethod
    def read(cls,data,size,index):
        item=object_of(data,"刻珠标记")
        expected=Point.read(item.get("world"),"标准片刻珠 μm")
        start=Point.read(item.get("approximate"),"实拍近似像点")
        need(start.inside(*size),"网板近似像点越出原照")
        return cls(string(item.get("name") or f"M{index}","刻珠序号",20,True),expected,start)


@dataclass(frozen=True)
class ReticlePlan:
    crop: Selection
    targets: list[Target]
    radius: int
    peak: str
    coverage: float
    tolerance: float

    @classmethod
    def read(cls,args,view):
        select=Selection.read(args,view.size,min_side=12,budget=1_500_000)
        samples=[Target.read(item,view.size,i) for i,item in enumerate(list_of(args.get("targets"),"标准片可识别刻珠",4,80),1)]
        need(len({p.name for p in samples})==len(samples),"刻珠序号重复")
        need(all(select.region.contains(item.start) for item in samples),"近似刻珠像点应在实拍窗内")
        return cls(select,samples,whole(args.get("radius",7),"从近似点查找半径",2,50),
                   option(args.get("polarity","dark"),"刻珠亮暗",("dark","bright")),
                   number(args.get("coverage",.9),"刻珠观察覆盖",.5,1),
                   number(args.get("tolerance",2),"标定残差容许 μm",.01,100))


def _find_target(tile, target, plan):
    source=tile.region
    x=int(target.start.x)
    y=int(target.start.y)
    rect=source.extent(Rect(x-plan.radius,y-plan.radius,x+plan.radius+1,y+plan.radius+1))
    local=np.s_[rect.top-source.top:rect.bottom-source.top,rect.left-source.left:rect.right-source.left]
    visible=tile.where[local]
    ratio=float(visible.mean())
    if ratio<plan.coverage or min(visible.shape)<3:
        return None,"coverage",ratio
    image=gray(tile.rgb[local]); polarity=-1 if plan.peak=="dark" else 1
    contrast=(image-float(np.median(image[visible])))*polarity
    scores=gaussian_filter(contrast*visible,1.1,mode="nearest")
    weights=gaussian_filter(visible.astype(float),1.1,mode="nearest")
    scores=np.where((weights>=.94)&visible,scores/np.maximum(weights,.01),-1.)
    peaks=maximum_filter(scores,3)==scores
    iy,ix=np.nonzero(peaks&(scores>=.018))
    if not len(ix):
        return None,"weak",ratio
    native_x,native_y=ix+rect.left,iy+rect.top
    distance=np.hypot(native_x-target.start.x,native_y-target.start.y)
    ranking=scores[iy,ix]/(1+.12*distance)
    idx=int(np.argmax(ranking))
    bx,by=ix[idx],iy[idx]
    sy,sx=np.mgrid[max(0,by-1):min(scores.shape[0],by+2),max(0,bx-1):min(scores.shape[1],bx+2)]
    weight=np.maximum(scores[sy,sx]-.005,0)
    px=rect.left+float(np.average(sx,weights=weight))
    py=rect.top+float(np.average(sy,weights=weight))
    return Point(px,py),"measured",ratio


def _reticle_table(rows):
    buffer=StringIO(newline="")
    writer=csv.writer(buffer)
    writer.writerow(["mark","status","coverage","native x","native y","standard x um","standard y um","error x um","error y um"])
    for row in rows:
        pixel=row.get("original") or {}; expected=row["standard_um"]; error=row.get("error") or {}
        writer.writerow([row["name"],row["status"],row["coverage"],pixel.get("x"),pixel.get("y"),expected["x"],
                         expected["y"],error.get("x"),error.get("y")])
    return Export(buffer.getvalue().encode(),"text/csv","reticle-errors.csv","点位与靶片形变残差")


def _reticle_picture(tile,rows,recovery,tolerance):
    img=as_rgba(tile.raw,tile.raw_support).convert("RGBA")
    draw=ImageDraw.Draw(img)
    for item in rows:
        reference=Point.read(item["initial"])
        origin=tile.region.local(reference)
        old=item.get("original")
        if not old:
            r=5
            draw.line((origin.x-r,origin.y-r,origin.x+r,origin.y+r),fill="#ef8979",width=2)
            draw.line((origin.x+r,origin.y-r,origin.x-r,origin.y+r),fill="#ef8979",width=2)
            continue
        actual=Point.read(old)
        local=tile.region.local(actual)
        tint="#a2e0ad" if item["distance_um"]<=tolerance else "#f0a679"
        draw.ellipse((local.x-4,local.y-4,local.x+4,local.y+4),outline=tint,width=2)
        if recovery:
            relative=tile.region.local(recovery.point(Point.read(item["standard_um"])))
            draw.line((local.x,local.y,local.x+6*(relative.x-local.x),local.y+6*(relative.y-local.y)),fill=tint,width=2)
        draw.text((local.x+5,local.y+4),item["name"],font=font(11),fill=tint,stroke_width=1,stroke_fill="#263b31")
    return img


def reticle(view: View,args: dict) -> Reading:
    plan=ReticlePlan.read(args,view)
    tile=view.plane(plan.crop)
    observations=[(*_find_target(tile,target,plan),target) for target in plan.targets]
    detected=[(match,point) for match,status,coverage,point in observations if match]
    need(len(detected)>=4,"可读的刻珠不足四个")
    original=[q[0] for q in detected]; world=[q[1].expected for q in detected]
    transform,distances=fit_affine(original,world,"affine")
    inverse=transform.invert()
    matrices=np.asarray(transform.matrix)
    axes=np.linalg.norm(matrices,axis=0)
    angle=degrees(acos(np.clip(np.dot(matrices[:,0],matrices[:,1])/np.prod(axes),-1,1)))
    rows=[]
    for found,status,coverage,target in observations:
        report={"name":target.name,"status":status,"coverage":round(coverage,6),
                "standard_um":target.expected.serial(),"initial":target.start.serial(),"original":found.serial() if found else None}
        if found:
            measured=transform.point(found)
            report.update(error={"x":round(measured.x-target.expected.x,7),"y":round(measured.y-target.expected.y,7)},
                          distance_um=round(measured.distance(target.expected),7))
        rows.append(report)
    values=np.asarray(distances)
    result={"scope":tile.region.serial(),"detected":len(detected),"targets":rows,"mapping":transform.serial(),
            "pitch":{"horizontal_um_px":float(axes[0]),"vertical_um_px":float(axes[1]),"axes_angle":angle},
            "residual_um":summary_array(values),"in_tolerance":int((values<=plan.tolerance).sum()),"tolerance_um":plan.tolerance}
    return Reading(result,{"image":Export.image(_reticle_picture(tile,rows,inverse,plan.tolerance),"reticle-residuals.png","刻珠与校准偏移格"),
                           "table":_reticle_table(rows)})
