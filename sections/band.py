from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
import csv
import numpy as np
from PIL import Image, ImageDraw

from .common import key, list_of, need, nonempty_distinct, number, whole
from .context import Export, Reading, View, summary_array
from .geometry import Point, Rect, arc_distance
from .models import Selection
from .polar import AngleSample
from .raster import as_rgba, gray
from .registration import aligned


@dataclass(frozen=True)
class BandPlan:
    points: list[AngleSample]
    scope: Selection
    min_thickness: int
    dark_limit: float
    bright_gap: float
    probe_radius: int

    @classmethod
    def read(cls, args: dict, view: View, peers: dict[str, View]) -> "BandPlan":
        records=list_of(args.get("frames"),"转台原照",2,16)
        frames=[AngleSample.read(saved,peers[key(saved.get("scan"),"阶段照")]) for saved in records]
        nonempty_distinct([p.scan for p in frames],"转台原照")
        need(all(peers[p.scan].record["lighting"]=="xpl" for p in frames),"暗亮原照对需为正交偏光照片")
        angles={round(p.angle,5) for p in frames}
        need(len(angles)>=2,"至少需要两个不同转台角的原照")
        return cls(frames,Selection.read(args,view.size,min_side=2,budget=360_000),
                   whole(args.get("min_thickness",3),"带最低厚度 px",1,200),
                   number(args.get("dark_limit",.2),"暗照亮度上限",.01,.95),
                   number(args.get("bright_gap",.15),"同像点最小亮差",.001,1),
                   whole(args.get("radius",2),"点读半径",0,35))

    def peer(self, ident: str) -> AngleSample:
        return next(item for item in self.points if item.scan==ident)


def _frame_tiles(view: View, peers: dict[str, View], plan: BandPlan):
    """Return per-frame aligned luma, common-camera support and native source coords."""
    base=None
    luma=[]
    support=[]
    native_x=[]
    native_y=[]
    for frame in plan.points:
        tile,pixels,covered,rx,ry=aligned(view,peers[frame.scan],plan.scope,frame.transform())
        if base is None:
            base=tile
        support.append(tile.where & covered)
        luma.append(gray(pixels))
        native_x.append(rx)
        native_y.append(ry)
    return base,np.stack(luma),np.stack(support),np.stack(native_x),np.stack(native_y)


def _solid_tops(eligible: np.ndarray, thickness: int) -> np.ndarray:
    """Boolean matrix of legal top edges: every fixed-thickness vertical run fully eligible."""
    height,width=eligible.shape
    if thickness>height:
        return np.zeros((0,width),dtype=bool)
    windows=np.lib.stride_tricks.sliding_window_view(eligible.astype(np.uint8),thickness,axis=0)
    return windows.all(axis=2)


def _trace_band(solid: np.ndarray) -> np.ndarray | None:
    """DP over legal top edges; adjacent columns may move at most one pixel. Full width or None."""
    tops,width=solid.shape
    if tops==0 or width==0:
        return None
    reachable=solid.copy()
    parents=np.full((tops,width),-1,dtype=np.int32)
    for col in range(1,width):
        prev=reachable[:,col-1]
        if not prev.any():
            reachable[:,col]=False
            continue
        neighbor=np.zeros(tops,dtype=bool)
        neighbor[:-1] |= prev[1:]   # previous top edge one row below (delta -1)
        neighbor |= prev            # same row (delta 0)
        neighbor[1:] |= prev[:-1]   # previous top edge one row above (delta +1)
        allowed=solid[:,col] & neighbor
        reachable[:,col]=allowed
        chosen=parents[:,col]
        for delta in (-1,0,1):
            target=np.clip(np.arange(tops)+delta,0,tops-1)
            hit=allowed & (chosen<0) & prev[target]
            chosen[hit]=target[hit]
    ends=np.flatnonzero(reachable[:,width-1])
    if ends.size==0:
        return None
    top=np.empty(width,dtype=np.int32)
    cursor=int(ends[0])
    for col in range(width-1,-1,-1):
        top[col]=cursor
        cursor=parents[cursor,col] if col>0 else cursor
    return top


def _thickness_scan(eligible: np.ndarray, minimum: int) -> tuple[int, np.ndarray | None]:
    """Largest fixed thickness with a full-width one-pixel-slope band; feasibility is monotone."""
    height=eligible.shape[0]
    best_top=None
    best=0
    low,high=minimum,height
    while low<=high:
        mid=(low+high)//2
        trace=_trace_band(_solid_tops(eligible,mid))
        if trace is None:
            high=mid-1
        else:
            best,best_top=mid,trace
            low=mid+1
    return best,best_top


def _band_mask(shape: tuple[int,int], top: np.ndarray, thickness: int) -> np.ndarray:
    mask=np.zeros(shape,dtype=bool)
    for col,row in enumerate(top):
        mask[row:row+thickness,col]=True
    return mask


def _evaluate_pairs(plan: BandPlan, luma: np.ndarray, support: np.ndarray):
    height,width=luma.shape[1:]
    candidates=[]
    count=len(plan.points)
    for i in range(count):
        for j in range(i+1,count):
            a,b=plan.points[i],plan.points[j]
            common=support[i] & support[j]
            dark=np.where(common,luma[i],np.inf)
            bright=np.where(common,luma[j],-np.inf)
            gap=bright-dark
            forward=(dark<=plan.dark_limit) & (gap>=plan.bright_gap)
            thickness_f,top_f=_thickness_scan(forward,plan.min_thickness)
            reverse=(luma[j]<=plan.dark_limit) & ((luma[i]-luma[j])>=plan.bright_gap) & common
            thickness_r,top_r=_thickness_scan(reverse,plan.min_thickness)
            angle=arc_distance(a.angle,b.angle,90.0)
            if top_f is not None:
                candidates.append({"dark":a.scan,"bright":b.scan,"angle":round(float(angle),6),
                                   "thickness":thickness_f,"top":top_f,
                                   "dark_index":i,"bright_index":j})
            if top_r is not None:
                candidates.append({"dark":b.scan,"bright":a.scan,"angle":round(float(angle),6),
                                   "thickness":thickness_r,"top":top_r,
                                   "dark_index":j,"bright_index":i})
    candidates.sort(key=lambda item:(-item["thickness"],item["angle"],item["dark"],item["bright"]))
    return candidates,height,width


def _overlay(tile, top: np.ndarray, thickness: int) -> Image.Image:
    picture=as_rgba(tile.rgb,tile.where).convert("RGBA")
    layer=Image.new("RGBA",picture.size)
    band_pixels=np.zeros(picture.size[::-1],dtype=bool)
    for col,row in enumerate(top):
        band_pixels[int(row):int(row)+thickness,col]=True
    tint=np.zeros((*band_pixels.shape,4),dtype=np.uint8)
    tint[band_pixels]=(120,205,214,110)
    layer=Image.alpha_composite(layer,Image.fromarray(tint,"RGBA"))
    pen=ImageDraw.Draw(layer)
    pen.line([(col,int(row)) for col,row in enumerate(top)],fill=(247,201,92,255),width=1)
    pen.line([(col,int(row)+thickness-1) for col,row in enumerate(top)],fill=(247,201,92,255),width=1)
    return Image.alpha_composite(picture,layer)


def _pair_csv(plan: BandPlan, chosen: dict, luma: np.ndarray,
              native_x: np.ndarray, native_y: np.ndarray, region: Rect) -> Export:
    di,bi=chosen["dark_index"],chosen["bright_index"]
    top=chosen["top"]
    thickness=chosen["thickness"]
    queue=StringIO(newline="")
    writer=csv.writer(queue)
    writer.writerow(["work_x","work_y","dark_scan","dark_luma","dark_source_x","dark_source_y",
                     "bright_scan","bright_luma","bright_source_x","bright_source_y"])
    for col,row in enumerate(top):
        for step in range(thickness):
            yy,xx=int(row)+step,col
            writer.writerow([region.left+xx,region.top+yy,plan.points[di].scan,
                             round(float(luma[di,yy,xx]),6),
                             round(float(native_x[di,yy,xx]),5),round(float(native_y[di,yy,xx]),5),
                             plan.points[bi].scan,round(float(luma[bi,yy,xx]),6),
                             round(float(native_x[bi,yy,xx]),5),round(float(native_y[bi,yy,xx]),5)])
    return Export(queue.getvalue().encode("utf-8"),"text/csv","extinction-pair-band.csv",
                  "采用暗亮原照对的贯通拍带逐点亮度与原像位置")


def band_pair(view: View, peers: dict[str, View], args: dict) -> Reading:
    plan=BandPlan.read(args,view,peers)
    tile,luma,support,native_x,native_y=_frame_tiles(view,peers,plan)
    candidates,height,width=_evaluate_pairs(plan,luma,support)
    region=plan.scope.region
    report={"scope":region.serial(),"frame_count":len(plan.points),
            "min_thickness":plan.min_thickness,"dark_limit":plan.dark_limit,
            "bright_gap":plan.bright_gap,"angle_rule":"90 度周期取短边",
            "frames":[{"scan":p.scan,"angle":p.angle,"offset":p.offset.serial()} for p in plan.points],
            "candidates":[{"dark_scan":item["dark"],"bright_scan":item["bright"],
                           "angle_gap":item["angle"],"band_thickness_px":item["thickness"]}
                          for item in candidates],"status":None,"selected":None}
    if not candidates:
        report["status"]="no_pair"
        report["message"]="没有可用角对：找不到从框左到右贯通的等厚实拍带"
        blank=as_rgba(tile.rgb,tile.where)
        return Reading(report,{"image":Export.image(blank,"extinction-pair-zone.png","测量框原样（无可用角对）")})
    chosen=candidates[0]
    di,bi=chosen["dark_index"],chosen["bright_index"]
    band_mask=_band_mask((height,width),chosen["top"],chosen["thickness"])
    selected={"dark_scan":chosen["dark"],"bright_scan":chosen["bright"],
              "angle_gap":chosen["angle"],"band_thickness_px":chosen["thickness"],
              "band_pixels":int(band_mask.sum()),"top_edge_local":[int(v) for v in chosen["top"]],
              "dark_luma":summary_array(luma[di][band_mask]),"bright_luma":summary_array(luma[bi][band_mask]),
              "luma_gap":summary_array((luma[bi]-luma[di])[band_mask])}
    report["status"]="selected"
    report["selected"]=selected
    image=_overlay(tile,chosen["top"],chosen["thickness"])
    return Reading(report,{"image":Export.image(image,"extinction-pair-band.png","暗亮原照对与等厚贯通拍带"),
                           "table":_pair_csv(plan,chosen,luma,native_x,native_y,region)})


def band_probe(view: View, peers: dict[str, View], settings: dict, payload: dict, point: Point) -> dict:
    plan=BandPlan.read(settings,view,peers)
    need(payload.get("status")=="selected" and payload.get("selected"),"该成果没有采用的暗亮原照对，无法回查")
    need(plan.scope.region.contains(point),"回查像点不在采用测量框内")
    chosen=payload["selected"]
    dark=plan.peer(chosen["dark_scan"])
    bright=plan.peer(chosen["bright_scan"])
    x,y=int(point.x),int(point.y)
    radius=plan.probe_radius
    area=Rect(max(plan.scope.region.left,x-radius),max(plan.scope.region.top,y-radius),
              min(plan.scope.region.right,x+radius+1),min(plan.scope.region.bottom,y+radius+1))
    window=Selection(area,plan.scope.omitted,plan.scope.corrected)
    dark_tile,dark_rgb,dark_support,dx,dy=aligned(view,peers[dark.scan],window,dark.transform())
    bright_tile,bright_rgb,bright_support,bx,by=aligned(view,peers[bright.scan],window,bright.transform())
    common=dark_tile.where & dark_support & bright_tile.where & bright_support
    total=area.area
    observed=int(common.sum())
    answer={"point":point.serial(),"window":area.serial(),"radius":radius,"window_pixels":total,
            "common_observed_pixels":observed,
            "dark_scan":dark.scan,"bright_scan":bright.scan,"state":"observed","pixels":[]}
    if observed*2<total:
        answer["state"]="insufficient_evidence"
        answer["message"]="缺证：两照共同实拍像点少于邻窗一半"
        return answer
    dark_gray=gray(dark_rgb)
    bright_gray=gray(bright_rgb)
    yy,xx=np.nonzero(common)
    for row,col in zip(yy,xx):
        answer["pixels"].append(
            {"work_point":{"x":area.left+int(col),"y":area.top+int(row)},
             "dark":{"luma":round(float(dark_gray[row,col]),6),
                     "rgb":[round(float(v),4) for v in dark_rgb[row,col]],
                     "source_point":{"x":round(float(dx[row,col]),5),"y":round(float(dy[row,col]),5)}},
             "bright":{"luma":round(float(bright_gray[row,col]),6),
                       "rgb":[round(float(v),4) for v in bright_rgb[row,col]],
                       "source_point":{"x":round(float(bx[row,col]),5),"y":round(float(by[row,col]),5)}},
             "luma_gap":round(float(bright_gray[row,col]-dark_gray[row,col]),6)})
    return answer
