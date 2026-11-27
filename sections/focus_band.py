from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
import csv
import numpy as np
from PIL import Image, ImageDraw

from .common import list_of, need, number, object_of, option, whole
from .context import Export, Reading, View, sample_point
from .geometry import Point, Rect
from .models import Selection
from .raster import as_rgba, font, gray
from .registration import aligned
from .resolution import FocusFrame, derivatives


SWITCH_COST=10_000.0
GAP_COST=20_000.0
LUMA_EPSILON=1e-4


@dataclass(frozen=True)
class BandPlan:
    selection: Selection
    panes: int
    sharpness: float
    supported: float
    max_step: float
    objective: str
    scale: float
    method: str
    corrected: bool

    @classmethod
    def read(cls, args, view):
        method=option(args.get("metric","gradient"),"锐度读法",("gradient","laplace","edge-span"))
        selection=Selection.read(args,view.size,min_side=8,budget=1_500_000)
        panes=whole(args.get("panes",4),"横向窗口数",2,24)
        return cls(selection,panes,
                   number(args.get("threshold",.02),"最低焦面锐度",.0001,.5),
                   number(args.get("minimum_visible",.75),"最少可见份额",.35,1),
                   number(args.get("max_depth_step",8),"相邻窗允许焦高差 μm",0,4000),
                   option(args.get("objective","sharpness"),"选片目标",("sharpness","steady")),
                   number(args.get("filter",1.1),"局部滤波尺度",.45,4),method,selection.corrected)


@dataclass(frozen=True)
class Pane:
    index: int
    region: Rect

    @property
    def name(self) -> str:
        return f"W{self.index+1}"


def _panes(plan: BandPlan) -> list[Pane]:
    scope=plan.selection.region
    cuts=np.linspace(scope.left,scope.right,plan.panes+1).round().astype(int)
    out=[]
    for i in range(plan.panes):
        rect=Rect(int(cuts[i]),scope.top,int(cuts[i+1]),scope.bottom)
        need(rect.width>=2 and rect.height>=2,"横向窗口过窄，无法形成连续一排")
        out.append(Pane(i,rect))
    return out


def _read_frames(args, peers) -> list[FocusFrame]:
    frames=[FocusFrame.read(row,peers) for row in list_of(args.get("frames"),"焦层原照",2,12)]
    need(len({f.scan for f in frames})==len(frames),"焦层原照重复")
    need(len({f.depth for f in frames})==len(frames),"焦高数值重复，无法判断相邻焦高差")
    return sorted(frames,key=lambda f:f.depth)


def _window_sharpness(region: Rect, pane: Pane, response, sample) -> dict:
    top,left=pane.region.top-region.top,pane.region.left-region.left
    area=np.s_[top:top+pane.region.height,left:left+pane.region.width]
    found=sample[area]
    values=response[area]
    observed=int(found.sum())
    nominal=pane.region.area
    fraction=observed/nominal
    score=float(np.sqrt(np.mean(values[found]**2))) if observed else None
    return {"observed":observed,"nominal":nominal,"coverage":fraction,"rms":score}


def _evaluate(view, peers, frames: list[FocusFrame], plan: BandPlan, panes: list[Pane]):
    matrix=[]          # rows: frame, cols: pane
    aligned_rgb={}
    aligned_support={}
    for frame in frames:
        base,art,support,_,_=aligned(view,peers[frame.scan],plan.selection,frame.transform)
        source=base.where&support
        response,available=derivatives(gray(art),source,plan)
        aligned_rgb[frame.scan]=art
        aligned_support[frame.scan]=support
        row=[]
        for pane in panes:
            stat=_window_sharpness(base.region,pane,response,available)
            eligible=(stat["coverage"]>=plan.supported and stat["rms"] is not None
                      and stat["rms"]>=plan.sharpness)
            row.append({**stat,"eligible":bool(eligible)})
        matrix.append(row)
    return matrix,aligned_rgb,aligned_support


def _depth_gap(first: FocusFrame, second: FocusFrame, plan: BandPlan) -> tuple[float,bool]:
    gap=abs(second.depth-first.depth)
    return gap,gap<=plan.max_step+1e-9


def _choose(frames, matrix, plan: BandPlan):
    n=len(frames)
    m=plan.panes
    big=1e18
    # reachable[frame,pane]
    reachable=np.zeros((n,m),dtype=bool)
    for i in range(n):
        reachable[i,0]=matrix[i][0]["eligible"]
    choice=np.full((n,m),-1,dtype=int)
    if plan.objective=="sharpness":
        cost=np.full((n,m),big)
        for i in range(n):
            if reachable[i,0]:
                cost[i,0]=-(matrix[i][0]["rms"] or 0.0)
        for j in range(1,m):
            for i in range(n):
                if not matrix[i][j]["eligible"]:
                    continue
                best,best_prev=big,None
                for k in range(n):
                    if cost[k,j-1]>=big:
                        continue
                    reachable[i,j]=True
                    _,within=_depth_gap(frames[k],frames[i],plan)
                    step=0.0 if within else GAP_COST
                    candidate=cost[k,j-1]+step-(matrix[i][j]["rms"] or 0.0)
                    if candidate<best:
                        best,best_prev=candidate,k
                if best_prev is not None:
                    cost[i,j],choice[i,j]=best,best_prev
    else:
        cost=np.full((n,m),big)
        for i in range(n):
            if reachable[i,0]:
                cost[i,0]=0.0
        for j in range(1,m):
            for i in range(n):
                if not matrix[i][j]["eligible"]:
                    continue
                best,best_prev=big,None
                for k in range(n):
                    if cost[k,j-1]>=big:
                        continue
                    reachable[i,j]=True
                    _,within=_depth_gap(frames[k],frames[i],plan)
                    switch=0.0 if k==i else SWITCH_COST
                    step=0.0 if within else GAP_COST
                    candidate=cost[k,j-1]+switch+step
                    if candidate<best:
                        best,best_prev=candidate,k
                if best_prev is not None:
                    cost[i,j],choice[i,j]=best,best_prev
    reachable_cols=[bool(reachable[:,j].any()) for j in range(m)]
    if not all(reachable_cols):
        return None,reachable_cols
    last=int(np.argmin(cost[:,m-1]))
    order=[0]*m
    order[m-1]=last
    for j in range(m-1,0,-1):
        order[j-1]=int(choice[order[j],j])
        need(order[j-1]>=0,"选片链中断，拼不出连续一排")
    return order,reachable_cols


def _band_image(frames, order, panes, plan, rgb_by_scan, support_by_scan, base_region: Rect):
    total_w=sum(p.region.width for p in panes)
    height=panes[0].region.height
    canvas=np.zeros((height,total_w,3),dtype=np.float32)
    alpha=np.zeros((height,total_w),dtype=bool)
    cursor=0
    seams=[]
    chosen=[]
    for pane,frame_idx in zip(panes,order):
        frame=frames[frame_idx]
        left=pane.region.left-base_region.left
        area=np.s_[:,left:left+pane.region.width]
        canvas[:,cursor:cursor+pane.region.width]=rgb_by_scan[frame.scan][area]
        alpha[:,cursor:cursor+pane.region.width]=support_by_scan[frame.scan][area]
        chosen.append({"pane":pane.name,"scan":frame.scan,"depth_um":frame.depth,
                       "band_x0":cursor,"band_x1":cursor+pane.region.width})
        if cursor>0:
            seams.append(cursor)
        cursor+=pane.region.width
    image=as_rgba(canvas,alpha).convert("RGBA")
    draw=ImageDraw.Draw(image)
    for x in seams:
        draw.line((x,0,x,height-1),fill=(239,175,78,255),width=1)
    for item in chosen:
        draw.text((item["band_x0"]+3,3),f'{item["pane"]} z={item["depth_um"]:g}',
                  font=font(11),fill=(245,232,190,255),stroke_width=1,stroke_fill=(35,45,40,230))
    return image,chosen,seams


def _band_csv(frames, matrix, order, panes, plan) -> bytes:
    out=StringIO(newline="")
    writer=csv.writer(out)
    writer.writerow(["pane","scan","depth_um","sharpness_rms","coverage","eligible","chosen"])
    for i,frame in enumerate(frames):
        for j,pane in enumerate(panes):
            cell=matrix[i][j]
            writer.writerow([pane.name,frame.scan,frame.depth,
                             round(cell["rms"],8) if cell["rms"] is not None else "",
                             round(cell["coverage"],6),"yes" if cell["eligible"] else "no",
                             "yes" if order is not None and order[j]==i else "no"])
    return out.getvalue().encode("utf-8")


def focus_band(view: View, peers: dict[str,View], args: dict) -> Reading:
    plan=BandPlan.read(args,view)
    frames=_read_frames(args,peers)
    panes=_panes(plan)
    matrix,rgb_by_scan,support_by_scan=_evaluate(view,peers,frames,plan,panes)
    order,reachable=_choose(frames,matrix,plan)
    blocked=[panes[j].name for j in range(plan.panes) if not reachable[j]]
    need(not blocked,f"拼不出连续一排：{'、'.join(blocked)} 没有任何焦层同时满足可读覆盖与最低锐度，"
                     "请降低最低焦面锐度、放宽最少可见份额，或补充焦高原照")
    image,chosen,seams=_band_image(frames,order,panes,plan,rgb_by_scan,support_by_scan,plan.selection.region)
    switches=sum(1 for a,b in zip(order,order[1:]) if a!=b)
    seam_records=[]
    for j in range(plan.panes-1):
        gap,within=_depth_gap(frames[order[j]],frames[order[j+1]],plan)
        seam_records.append({"between":[panes[j].name,panes[j+1].name],
                             "left_scan":frames[order[j]].scan,"right_scan":frames[order[j+1]].scan,
                             "left_depth_um":frames[order[j]].depth,"right_depth_um":frames[order[j+1]].depth,
                             "depth_gap_um":gap,"within_limit":bool(within),"band_x":seams[j]})
    total_score=round(sum(matrix[order[j]][j]["rms"] or 0 for j in range(plan.panes)),8)
    grid=[[{"pane":pane.name,**cell} for pane,cell in zip(panes,row)] for row in matrix]
    report={"scope":plan.selection.region.serial(),"objective":plan.objective,"metric":plan.method,
            "panes":plan.panes,"threshold":plan.sharpness,"coverage_limit":plan.supported,
            "max_depth_step_um":plan.max_step,"band_size":[image.width,image.height],
            "frames":[{"scan":f.scan,"depth_um":f.depth,"offset":f.transform.translation.serial()} for f in frames],
            "sharpness_grid":grid,"selection_chain":chosen,"seams":seam_records,
            "layer_switches":switches,"total_sharpness":total_score,"complete":True}
    return Reading(report,
                   {"image":Export.image(image,"focus-band.png","横向清晰带拼图"),
                    "table":Export(_band_csv(frames,matrix,order,panes,plan),
                                   "text/csv","focus-band-readings.csv","各窗各焦层中心锐度与选片")})


def band_point(report: dict, point: Point) -> dict:
    x,y=int(point.x),int(point.y)
    height=report["band_size"][1]
    need(0<=x<report["band_size"][0] and 0<=y<height,"像点在清晰带之外")
    chosen=report["selection_chain"]
    hit=next((row for row in chosen if row["band_x0"]<=x<row["band_x1"]),None)
    if hit is None:
        return {"band_point":point.serial(),"scan":None,"original":None}
    scope=report["scope"]
    local_x=x-hit["band_x0"]
    native=Point(scope["left"]+local_x,scope["top"]+y)
    return {"band_point":point.serial(),"pane":hit["pane"],"scan":hit["scan"],
            "depth_um":hit["depth_um"],"original":native.serial()}


# ---------------------------------------------------------------------------
# 接缝亮度跃迁双原照核验
# ---------------------------------------------------------------------------

def _luma_at(view: View, point: Point) -> tuple[float | None, dict]:
    reading=sample_point(view,point,1,True)
    if reading["evidence"]!="observed" or reading["color"] is None:
        return None,reading
    rgb=np.asarray(reading["color"],dtype=np.float64)/255.0
    luma=float(rgb[0]*.2126+rgb[1]*.7152+rgb[2]*.0722)
    return luma,reading


def _seam_index(point_a: Point, point_b: Point, plan_seam, report, frames) -> int:
    if plan_seam is not None:
        idx=whole(plan_seam,"接缝序号",0,len(report["seams"])-1)
        return idx
    mid=(point_a.x+point_b.x)/2.0
    xs=sorted((seam["band_x"],i) for i,seam in enumerate(report["seams"]))
    nearest=min(xs,key=lambda item:abs(item[0]-mid))
    need(abs(nearest[0]-mid)<=max(6.0,report["band_size"][0]*0.03),
         "两点不在同一个换层接缝附近，请显式给出接缝序号")
    return nearest[1]


def _seam_visual(observations, verdict, points, seam) -> Image.Image:
    width,height=760,380
    page=Image.new("RGB",(width,height),(35,49,46))
    draw=ImageDraw.Draw(page)
    draw.text((18,14),"SEAM BRIGHTNESS JUMP · TWO ORIGINAL FOCUS FRAMES",font=font(15),fill="#c6dcca")
    tone={"confirmed":"#acd391","needs-review":"#e6ad72"}.get(verdict,"#e6ad72")
    draw.text((18,40),f"verdict: {verdict}",font=font(14),fill=tone)
    for col,(side,frame,per_frame) in enumerate(observations):
        x0=18+col*368
        draw.rectangle((x0,78,x0+348,320),outline="#7e937f")
        draw.text((x0+8,84),f"{side}  z={frame.depth:g} μm",font=font(13),fill="#d8e2c8")
        draw.text((x0+8,104),frame.scan,font=font(11),fill="#9fb39e")
        y=134
        for row in per_frame:
            luma=row["luma"]
            shown=f"{luma:.4f}" if luma is not None else "no source"
            p=row["frame_point"]
            draw.text((x0+8,y),f"point {row['label']} luma {shown}  at ({p['x']:g}, {p['y']:g})",
                      font=font(12),fill="#f0dfab")
            y+=26
        a,b=per_frame
        if a["luma"] is not None and b["luma"] is not None:
            delta=b["luma"]-a["luma"]
            draw.text((x0+8,y+4),f"delta b-a = {delta:+.4f}",font=font(13),fill="#9fd0b0")
    note=("same direction & min delta observed on both originals" if verdict=="confirmed"
          else "only on composite, or an original lacks evidence / disagrees: needs re-check")
    draw.text((18,338),note,font=font(12),fill="#c4d1b9")
    draw.text((18,358),f"points: {points[0]} / {points[1]}   seam band_x={seam['band_x']}",
              font=font(11),fill="#8fa594")
    return page


def seam_check(view: View, peers: dict[str,View], args: dict) -> Reading:
    payload=object_of(args.get("band_result") or object_of(args,"接缝核验表单"),"清晰带成果")
    frame_source=args if args.get("frames") is not None else payload
    frames=_read_frames(frame_source,peers)
    frame_by_scan={f.scan:f for f in frames}
    min_delta=number(args.get("min_delta",.047),"最小亮差（灰度 0-1）",0,1)
    points_raw=list_of(args.get("points"),"接缝两侧像点",2,2)
    point_a=Point.read(points_raw[0],"像点一")
    point_b=Point.read(points_raw[1],"像点二")
    need(point_a.distance(point_b)>=1e-6,"两个像点必须不同")
    seams=list_of(payload.get("seams") or args.get("seams"),"换层接缝",1,40)
    idx=_seam_index(point_a,point_b,args.get("seam"),
                    {**payload,"seams":seams,"band_size":payload.get("band_size") or args.get("band_size")},frames)
    seam=seams[idx]
    left_scan,right_scan=seam["left_scan"],seam["right_scan"]
    need(left_scan in frame_by_scan and right_scan in frame_by_scan,"接缝两侧原照不在本次焦层清单内")
    left_frame,right_frame=frame_by_scan[left_scan],frame_by_scan[right_scan]
    # 两张采用的焦高原照，各自量同一对位置（坐标为清晰带/基准视野坐标，按各帧登记位移换算）
    observations=[]
    for side,frame,peer in (("left",left_frame,peers[left_scan]),("right",right_frame,peers[right_scan])):
        per_frame=[]
        for label,base_point in (("a",point_a),("b",point_b)):
            target=frame.transform.point(base_point)
            if target.inside(*peer.size):
                luma,reading=_luma_at(peer,target)
            else:
                luma,reading=None,{"evidence":"outside","color":None}
            per_frame.append({"label":label,"base_point":base_point.serial(),
                              "frame_point":target.serial(),"luma":luma,
                              "evidence":reading.get("evidence"),"color":reading.get("color")})
        observations.append((side,frame,per_frame))
    reasons=[]
    deltas=[]
    directions=[]
    for side,frame,per_frame in observations:
        a,b=per_frame
        if a["luma"] is None or b["luma"] is None:
            reasons.append(f"{side}:原照在该位置缺证")
            deltas.append(None);directions.append(None)
            continue
        delta=b["luma"]-a["luma"]
        deltas.append(round(delta,6))
        if abs(delta)<=LUMA_EPSILON:
            directions.append("flat")
        else:
            directions.append("up" if delta>0 else "down")
        if abs(delta)<min_delta:
            reasons.append(f"{side}:亮差 {abs(delta):.4f} 未达最小亮差 {min_delta:g}")
    supported=all(d is not None for d in deltas)
    if supported:
        if directions[0]!=directions[1] or directions[0]=="flat":
            reasons.append("两张原照的跃迁方向不一致或无方向")
        if abs(deltas[0]-deltas[1])>max(min_delta,0.2):
            reasons.append("两张原照量得的亮差量级不一致")
    verdict="confirmed" if supported and not reasons else "needs-review"
    image=_seam_visual(observations,verdict,
                       [point_a.serial(),point_b.serial()],seam)
    out=StringIO(newline="")
    writer=csv.writer(out)
    writer.writerow(["frame_side","scan","depth_um","point","frame_x","frame_y","luma","evidence"])
    for side,frame,per_frame in observations:
        for row in per_frame:
            p=row["frame_point"]
            writer.writerow([side,frame.scan,frame.depth,row["label"],p["x"],p["y"],
                             row["luma"],row["evidence"]])
    report={"verdict":verdict,"seam_index":idx,"seam":seam,"min_delta":min_delta,
            "left_frame":{"scan":left_scan,"depth_um":left_frame.depth,"points":observations[0][2],
                          "delta_b_minus_a":deltas[0],"direction":directions[0]},
            "right_frame":{"scan":right_scan,"depth_um":right_frame.depth,"points":observations[1][2],
                           "delta_b_minus_a":deltas[1],"direction":directions[1]},
            "same_direction":supported and directions[0]==directions[1] and directions[0]!="flat",
            "both_meet_min_delta":supported and all(abs(d)>=min_delta for d in deltas),
            "review_reasons":reasons}
    return Reading(report,
                   {"image":Export.image(image,"seam-check.png","接缝双原照亮度核验"),
                    "table":Export(out.getvalue().encode("utf-8"),"text/csv",
                                   "seam-readings.csv","两张焦高原照的同位置亮度读数")})
