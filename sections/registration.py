from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from math import ceil
import csv
import numpy as np
from PIL import Image, ImageDraw

from .common import key, list_of, need, number, object_of, option, whole
from .context import Export, Reading, Tile, View, summary_array
from .geometry import Point, Rect, Transform, fit_affine
from .models import Selection
from .raster import as_rgba, color_lab, font, gray, heat, read_pixels

@dataclass(frozen=True)
class Tie:
    first: Point
    second: Point
    label: str

    @classmethod
    def read(cls, raw, first, second, i):
        item=object_of(raw,"对齐点")
        a=Point.read(item.get("reference"),"基准图点")
        b=Point.read(item.get("repeat"),"对照图点")
        need(a.inside(*first) and b.inside(*second),"对齐点不能画出照片外")
        return cls(a,b,str(item.get("name") or f"T{i}")[:32])

    def serial(self) -> dict:
        return {"reference":self.first.serial(),"repeat":self.second.serial(),"name":self.label}


@dataclass(frozen=True)
class Alignment:
    view: str
    selection: Selection
    marks: tuple[Tie,...]
    tone: str
    blend: float
    tolerable: float
    stripes: int

    @classmethod
    def read(cls,args: dict,first: View,second: View) -> Alignment:
        mode=option(args.get("model","translation"),"对齐方式",("translation","similarity","affine"))
        minimum={"translation":1,"similarity":2,"affine":3}[mode]
        source=list_of(args.get("ties"),"参照点对",minimum,36)
        ties=tuple(Tie.read(item,first.size,second.size,pos) for pos,item in enumerate(source,1))
        return cls(mode,Selection.read(args,first.size,budget=1_500_000),ties,
                   option(args.get("output","overlay"),"输出图",("overlay","difference","alternate","support")),
                   number(args.get("blend",.5),"叠加透明度",0,1),
                   number(args.get("tolerance",2.5),"像素误差限",.01,100),
                   whole(args.get("checker",42),"棋盘宽度",4,200))


def _native(view: View, p: Point) -> bool:
    from .context import sample_point
    return sample_point(view,p,1,False)["evidence"]=="observed"


def _tie_estimates(plan: Alignment, main: View, other: View):
    usable=[tie for tie in plan.marks if _native(main,tie.first) and _native(other,tie.second)]
    minimum={"translation":1,"similarity":2,"affine":3}[plan.view]
    need(len(usable)>=minimum,"拍到原图的对应点不足")
    transform,distances=fit_affine([q.first for q in usable],[q.second for q in usable],plan.view)
    if any(v>plan.tolerable for v in distances) and len(usable)>minimum:
        retained=[item for item,diff in zip(usable,distances) if diff<=plan.tolerable]
        if len(retained)>=minimum:
            transform,distances=fit_affine([q.first for q in retained],[q.second for q in retained],plan.view)
    quality=[]
    for item in plan.marks:
        reading=transform.point(item.first)
        worked=item in usable
        error=reading.distance(item.second)
        quality.append({**item.serial(),"predicted":reading.serial(),"visible_in_both":worked,
                        "error_px":round(error,6),
                        "usable":worked and error<=plan.tolerable})
    need(sum(row["usable"] for row in quality)>=minimum,"符合误差限的对应点不足")
    return transform,quality


def _secondary(other: View, xs, ys, selection: Selection):
    region=None
    if np.any((xs>=0)&(ys>=0)&(xs<other.size[0])&(ys<other.size[1])):
        region=Rect(max(0,int(xs.min()//1)-1),max(0,int(ys.min()//1)-1),
                    min(other.size[0],int(ceil(xs.max()))+2),min(other.size[1],int(ceil(ys.max()))+2))
    if not region or region.width<=0 or region.height<=0:
        return np.zeros((*xs.shape,3),dtype=float),np.zeros(xs.shape,dtype=bool)
    need(region.area<=5_000_000,"对照投影超出像素预算")
    tile=other.plane(Selection(region,(),selection.corrected))
    return read_pixels(tile.rgb,tile.where,xs-region.left,ys-region.top)


def aligned(main: View, other: View, scope: Selection, transform: Transform):
    left=main.plane(scope)
    x,y=scope.region.centers()
    rx,ry=transform.apply(x,y)
    second,support=_secondary(other,rx,ry,scope)
    return left,second,support,rx,ry


def _colored_overlay(plan: Alignment, base: Tile, secondary: np.ndarray, covered: np.ndarray,
                     differences: np.ndarray) -> Image.Image:
    overlap=base.where&covered
    one=base.where&~covered
    two=~base.where&covered
    if plan.tone=="difference":
        picture=heat(differences,overlap,0,28,((51,86,78),(148,175,103),(241,165,77),(177,65,67)))
        pixels=np.asarray(picture).copy()
        pixels[one]=(174,139,92,255)
        pixels[two]=(72,155,163,255)
        return Image.fromarray(pixels)
    if plan.tone=="support":
        rgb=np.zeros((*covered.shape,3))
        rgb[overlap]=(126,191,137)
        rgb[one]=(198,143,78)
        rgb[two]=(83,169,192)
        return as_rgba(rgb,base.where|covered)
    show=np.zeros_like(secondary)
    show[base.where]=base.rgb[base.where]
    show[two]=secondary[two]
    if plan.tone=="alternate":
        gx,gy=np.mgrid[:base.region.height,:base.region.width]
        chosen=overlap&((gx//plan.stripes+gy//plan.stripes)%2==1)
        show[chosen]=secondary[chosen]
    else:
        show[overlap]=base.rgb[overlap]*(1-plan.blend)+secondary[overlap]*plan.blend
    return as_rgba(show,base.where|covered)


def _ties_file(quality: list[dict]) -> Export:
    out=StringIO(newline="")
    writer=csv.writer(out)
    writer.writerow(["point","reference x","reference y","observed x","observed y","predicted x",
                     "predicted y","error px","accepted"])
    for p in quality:
        a=p["reference"]
        b=p["repeat"]
        c=p["predicted"]
        writer.writerow([p["name"],a["x"],a["y"],b["x"],b["y"],c["x"],c["y"],p["error_px"],p["usable"]])
    return Export(out.getvalue().encode(),"text/csv","ties.csv","对齐点残差")


def compare(main: View, other: View, args: dict) -> Reading:
    plan=Alignment.read(args,main,other)
    transform,quality=_tie_estimates(plan,main,other)
    tile,b,available,_,_=aligned(main,other,plan.selection,transform)
    common=tile.where&available
    difference=np.zeros(common.shape)
    if common.any():
        diff=color_lab(np.clip(tile.rgb[common],0,255))-color_lab(np.clip(b[common],0,255))
        difference[common]=np.linalg.norm(diff,axis=-1)
    shown=_colored_overlay(plan,tile,b,available,difference)
    for pair in quality:
        p=Point.read(pair["reference"])
        if not tile.region.contains(p):
            continue
        x,y=tile.region.local(p).tuple()
        color="#cce5b6" if pair["usable"] else "#ef98a6"
        draw=ImageDraw.Draw(shown)
        draw.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2)
        draw.text((x+6,y+4),pair["name"],font=font(11),fill=color)
    report={"scope":tile.region.serial(),"repeat":other.identity,"model":plan.view,
            "transform":transform.serial(),"sources":quality,"coverage":
            {"intersection":int(common.sum()),"base_only":int((tile.where&~available).sum()),
             "repeat_only":int((available&~tile.where).sum()),"missing":int((~(tile.where|available)).sum())},
            "delta_e":summary_array(difference[common]),"angle":other.record["angle"],"style":plan.tone}
    return Reading(report,{"image":Export.image(shown,"aligned.png","同场对照图"),"ties":_ties_file(quality)})


def point_check(main: View, other: View, report: dict, raw) -> dict:
    from .context import sample_point
    point=Point.read(raw,"对齐图点")
    rect=Rect.read(report["scope"] if "scope" in report else report["selection"]["region"],main.size)
    need(rect.contains(point),"点在已对齐视野之外")
    tran=Transform.read(report["transform"])
    target=tran.point(point)
    reference=sample_point(main,point,2,True)
    compare=sample_point(other,target,2,True) if target.inside(*other.size) else None
    if not compare or not all(p["color"] is not None for p in (reference,compare)):
        return {"reference":reference,"repeat":compare,"predicted":target.serial(),"state":"unsupported","delta_e":None}
    lab_a=color_lab(np.array(reference["color"]))
    lab_b=color_lab(np.array(compare["color"]))
    return {"reference":reference,"repeat":compare,"predicted":target.serial(),"state":"observed",
            "delta_e":round(float(np.linalg.norm(lab_a-lab_b)),6)}


def direct_compare(main: View, other: View, args: dict) -> Reading:
    depth=number(args.get("tolerance",.12),"亮度差界",0,1)
    area=Selection.read(args,main.size,budget=1_500_000)
    left_shift=number(args.get("dx",0),"横移像素",-500,500)
    top_shift=number(args.get("dy",0),"纵移像素",-500,500)
    tran=Transform(((1,0),(0,1)),Point(left_shift,top_shift))
    block,other_rgb,covered,_,_=aligned(main,other,area,tran)
    overlap=block.where&covered
    a=gray(block.rgb)
    b=gray(other_rgb)
    difference=b-a
    support=np.stack((np.maximum(-difference,0),np.maximum(1-abs(difference),0),np.maximum(difference,0)),axis=-1)
    output=np.array([(234,160,120),(61,105,80),(89,187,218)])
    values=np.clip(support@output,0,255)
    plane=as_rgba(values,overlap)
    changed=(abs(difference)>=depth)&overlap
    report={"repeat":other.identity,"selection":area.serial(),"intersection":int(overlap.sum()),
            "only_base":int((block.where&~covered).sum()),"only_repeat":int((~block.where&covered).sum()),
            "shift":{"dx":left_shift,"dy":top_shift},"threshold":depth,
            "positive":int(((difference>0)&changed).sum()),"negative":int(((difference<0)&changed).sum()),
            "delta":summary_array(difference[overlap]),"transform":tran.serial()}
    return Reading(report,{"image":Export.image(plane,"difference.png","有双实证的亮差")})


# ---------------------------------------------------------------------------
# 同场刻痕平移配准：两组原像点定一个纯平移，逐轴容差、一一配对
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScratchMark:
    point: Point
    label: str

    @classmethod
    def read(cls, raw, size, role, i):
        item=object_of(raw,f"{role}刻痕点")
        point=Point.read(item.get("point",item),f"{role}刻痕点")
        need(point.inside(*size),f"{role}刻痕点不能画出照片外")
        return cls(point,str(item.get("name") or f"{role[0]}{i}")[:32])

    def serial(self):
        return {"point":self.point.serial(),"name":self.label}


@dataclass(frozen=True)
class ScratchPlan:
    first: tuple[ScratchMark,...]
    second: tuple[ScratchMark,...]
    dx_limit: tuple[float,float]
    dy_limit: tuple[float,float]
    tolerance: float
    minimum: int

    @classmethod
    def read(cls, args: dict, main: View, other: View) -> "ScratchPlan":
        left=number(args.get("dx_min",-60),"横移下限",-5000,5000)
        right=number(args.get("dx_max",60),"横移上限",-5000,5000)
        top=number(args.get("dy_min",-60),"纵移下限",-5000,5000)
        bottom=number(args.get("dy_max",60),"纵移上限",-5000,5000)
        need(right>=left and bottom>=top,"每轴平移上限不得小于下限")
        tol=number(args.get("pair_tolerance",3),"配对容差 px",1e-6,200)
        minimum=whole(args.get("minimum_pairs",2),"最少配对数",1,60)
        a_source=list_of(args.get("first_points"),"首扫刻痕点",1,36)
        b_source=list_of(args.get("second_points"),"复扫刻痕点",1,36)
        first=tuple(ScratchMark.read(item,main.size,"首扫",i) for i,item in enumerate(a_source,1))
        second=tuple(ScratchMark.read(item,other.size,"复扫",i) for i,item in enumerate(b_source,1))
        distinct=lambda marks,role: need(len({(round(m.point.x,9),round(m.point.y,9)) for m in marks})==len(marks),
                                         f"{role}刻痕点不能重复")
        distinct(first,"首扫"); distinct(second,"复扫")
        need(minimum<=min(len(first),len(second)),"最少配对数超过任一组刻痕点数")
        return cls(first,second,(left,right),(top,bottom),tol,minimum)


@dataclass(frozen=True)
class _Edge:
    a: int
    b: int
    dx: float
    dy: float
    x_low: float
    x_high: float
    y_low: float
    y_high: float

    def deviation(self, tx: float, ty: float):
        return max(abs(tx-self.dx),abs(ty-self.dy))


def _candidate_edges(plan: ScratchPlan) -> list[_Edge]:
    edges=[]
    for i,mark_a in enumerate(plan.first):
        for j,mark_b in enumerate(plan.second):
            dx=mark_b.point.x-mark_a.point.x
            dy=mark_b.point.y-mark_a.point.y
            x_low=max(plan.dx_limit[0],dx-plan.tolerance)
            x_high=min(plan.dx_limit[1],dx+plan.tolerance)
            y_low=max(plan.dy_limit[0],dy-plan.tolerance)
            y_high=min(plan.dy_limit[1],dy+plan.tolerance)
            if x_low<=x_high and y_low<=y_high:
                edges.append(_Edge(i,j,dx,dy,x_low,x_high,y_low,y_high))
    return edges


def _matching_at(edges: list[_Edge], tx: float, ty: float):
    """固定平移点时，在逐轴容差满足的边里求最大一一匹配。"""
    usable=[e for e in edges if e.x_low<=tx<=e.x_high and e.y_low<=ty<=e.y_high]
    lefts=sorted({e.a for e in usable})
    by_left={i:[e for e in usable if e.a==i] for i in lefts}
    chosen={}
    def augment(i, seen):
        for edge in by_left[i]:
            if edge.b in seen:
                continue
            seen.add(edge.b)
            if edge.b not in chosen or augment(chosen[edge.b].a,seen):
                chosen[edge.b]=edge
                return True
        return False
    for i in lefts:
        augment(i,set())
    return list(chosen.values())


def _solve_translation(plan: ScratchPlan, edges: list[_Edge]):
    need(bool(edges),"没有任何刻痕对同时落在平移范围与配对容差内，找不到可用配对")
    # 最优平移点必在某条候选边的实测位移坐标上：枚举这些角点即可覆盖最优解
    candidates=sorted({(e.dx,e.dy) for e in edges})
    best=None  # (配对数, 最差偏差取负优, 最差偏差, 平移, 匹配)
    for tx,ty in candidates:
        matched=_matching_at(edges,tx,ty)
        if len(matched)<plan.minimum:
            continue
        worst=max(e.deviation(tx,ty) for e in matched)
        if worst>plan.tolerance+1e-9:
            continue
        score=(len(matched),-worst)
        if best is None or score>best[0]:
            best=(score,worst,(tx,ty),matched)
    need(best is not None,
         f"找不到可用配对：满足平移范围、逐轴容差且最少 {plan.minimum} 对的共同平移不存在")
    _,worst,(tx,ty),matched=best
    return matched,(tx,ty),worst


def _scratch_pairs(plan: ScratchPlan, matched: list[_Edge], tx: float, ty: float) -> list[dict]:
    rows=[]
    for edge in sorted(matched,key=lambda e:(e.a,e.b)):
        a=plan.first[edge.a]
        b=plan.second[edge.b]
        rows.append({"first":a.serial(),"second":b.serial(),
                     "measured_dx":round(edge.dx,6),"measured_dy":round(edge.dy,6),
                     "residual_dx":round(tx-edge.dx,6),"residual_dy":round(ty-edge.dy,6),
                     "worst_axis_error":round(edge.deviation(tx,ty),6)})
    return rows


def _scratch_artwork(main: View, other: View, plan: ScratchPlan, matched: list[_Edge],
                     tx: float, ty: float) -> Image.Image:
    base=main.full_plane(True).rgb
    repeat=other.full_plane(True).rgb
    gap=24
    canvas=Image.new("RGB",(base.shape[1]*2+gap,max(base.shape[0],repeat.shape[0])),(38,43,35))
    canvas.paste(Image.fromarray(base.astype(np.uint8),"RGB"),(0,0))
    offset_x=base.shape[1]+gap
    canvas.paste(Image.fromarray(repeat.astype(np.uint8),"RGB"),(offset_x,0))
    draw=ImageDraw.Draw(canvas)
    palette=("#e8c069","#9fd0c8","#d79ac2","#b6d06e","#8fb3e6","#e29a78","#c2b0e8","#7fc98f")
    for rank,edge in enumerate(sorted(matched,key=lambda e:(e.a,e.b))):
        color=palette[rank%len(palette)]
        a=plan.first[edge.a].point
        b=plan.second[edge.b].point
        for x,y in ((a.x,a.y),(offset_x+b.x,b.y)):
            draw.ellipse((x-6,y-6,x+6,y+6),outline=color,width=2)
            draw.line((x-9,y,x+9,y),fill=color,width=1)
            draw.line((x,y-9,x,y+9),fill=color,width=1)
        draw.text((a.x+8,a.y-16),str(rank+1),fill=color,font=font(12))
        draw.text((offset_x+b.x+8,b.y-16),str(rank+1),fill=color,font=font(12))
    draw.text((8,6),f"首扫 {main.record.get('title','')}",fill="#f2f3e6",font=font(13))
    draw.text((offset_x+8,6),f"复扫 {other.record.get('title','')}  平移 dx={tx:.3f} dy={ty:.3f}",
              fill="#f2f3e6",font=font(13))
    return canvas


def _pairs_csv(rows: list[dict]) -> Export:
    out=StringIO(newline="")
    writer=csv.writer(out)
    writer.writerow(["pair","first_name","first_x","first_y","second_name","second_x","second_y",
                     "measured_dx","measured_dy","residual_dx","residual_dy","worst_axis_error"])
    for i,row in enumerate(rows,1):
        writer.writerow([i,row["first"]["name"],row["first"]["point"]["x"],row["first"]["point"]["y"],
                         row["second"]["name"],row["second"]["point"]["x"],row["second"]["point"]["y"],
                         row["measured_dx"],row["measured_dy"],row["residual_dx"],row["residual_dy"],
                         row["worst_axis_error"]])
    return Export(out.getvalue().encode(),"text/csv","scratch-pairs.csv","采用刻痕配对及逐轴残差")


def scratch_shift(main: View, other: View, args: dict) -> Reading:
    plan=ScratchPlan.read(args,main,other)
    edges=_candidate_edges(plan)
    matched,(tx,ty),worst=_solve_translation(plan,edges)
    pairs=_scratch_pairs(plan,matched,tx,ty)
    dx_values=[row["measured_dx"] for row in pairs]
    dy_values=[row["measured_dy"] for row in pairs]
    report={"repeat":other.identity,"method":"scratch_translation",
            "shift":{"dx":round(tx,6),"dy":round(ty,6)},
            "shift_limits":{"dx":list(plan.dx_limit),"dy":list(plan.dy_limit)},
            "pair_tolerance":plan.tolerance,"minimum_pairs":plan.minimum,
            "candidate_pairs":len(edges),"accepted_pairs":len(pairs),
            "worst_axis_error":round(worst,6),
            "displacement_bounds":{"dx":[min(dx_values),max(dx_values)],
                                   "dy":[min(dy_values),max(dy_values)]},
            "pairs":pairs}
    artwork=_scratch_artwork(main,other,plan,matched,tx,ty)
    return Reading(report,{"image":Export.image(artwork,"scratch-shift.png","同场刻痕平移配准图"),
                           "pairs":_pairs_csv(pairs)})


def scratch_point_check(main: View, other: View, report: dict, raw) -> dict:
    point=Point.read(raw.get("point",raw),"成果像点")
    need(point.inside(*main.size),"点在首扫照片之外")
    bounds=report["displacement_bounds"]
    dx_low,dx_high=bounds["dx"]
    dy_low,dy_high=bounds["dy"]
    target=Rect(max(0,int(np.floor(point.x+dx_low))),
                max(0,int(np.floor(point.y+dy_low))),
                min(other.size[0],int(np.ceil(point.x+dx_high))+1),
                min(other.size[1],int(np.ceil(point.y+dy_high))+1))
    answer={"point":point.serial(),
            "search_rect":target.serial(),
            "displacement_bounds":{"dx":[round(dx_low,6),round(dx_high,6)],
                                   "dy":[round(dy_low,6),round(dy_high,6)]},
            "repeat_scan":other.identity}
    if target.width<=0 or target.height<=0:
        answer.update({"state":"no_source","observed":[],"observed_pixels":0,"search_pixels":0,
                       "available_fraction":0.0})
        return answer,_probe_artwork(other,target,[],point,"no_source")
    tile=other.plane(Selection(target,(),True))
    observed=[]
    ys,xs=np.nonzero(tile.where)
    for local_x,local_y in zip(xs,ys):
        observed.append({"x":target.left+int(local_x),"y":target.top+int(local_y)})
    total=target.area
    count=len(observed)
    if count==0:
        state="no_source"
    elif count==total:
        state="observed"
    else:
        state="partial"
    answer.update({"state":state,"observed":observed,"observed_pixels":count,
                   "search_pixels":total,"available_fraction":round(count/total,6)})
    artwork=_probe_artwork(other,target,observed,point,state)
    return answer,artwork


def _probe_artwork(other: View, target: Rect, observed: list[dict], point: Point, state: str) -> Image.Image:
    tile=other.full_plane(True)
    image=Image.fromarray(tile.rgb.astype(np.uint8),"RGB").convert("RGBA")
    overlay=Image.new("RGBA",image.size,(0,0,0,0))
    pen=ImageDraw.Draw(overlay)
    outline={"observed":"#8fd17a","partial":"#e6b85c","no_source":"#e07a6e"}[state]
    # 零宽/零高（范围整体落在照片外）时退化为照片边缘上的一个最小标记框
    left=min(max(target.left,0),max(other.size[0]-1,0))
    top=min(max(target.top,0),max(other.size[1]-1,0))
    right=max(left,min(max(target.right-1,left),other.size[0]-1))
    bottom=max(top,min(max(target.bottom-1,top),other.size[1]-1))
    pen.rectangle((left,top,right,bottom),outline=outline,width=2)
    for item in observed:
        x,y=item["x"],item["y"]
        pen.point((x,y),fill=(143,209,122,255))
    if state=="partial":
        missing=np.ones((target.height,target.width),dtype=bool)
        for item in observed:
            missing[item["y"]-target.top,item["x"]-target.left]=False
        yy,xx=np.nonzero(missing)
        overlay_arr=np.asarray(overlay).copy()
        overlay_arr[target.top+yy,target.left+xx]=[224,122,110,190]
        overlay=Image.fromarray(overlay_arr,"RGBA")
        pen=ImageDraw.Draw(overlay)
    label={"observed":"范围内全部有实证","partial":"部分缺证：范围内只拍到一部分",
           "no_source":"范围内没有实拍证据"}[state]
    text_x=min(max(left+3,2),max(other.size[0]-160,2))
    text_y=min(max(top-14,2),max(other.size[1]-16,2))
    pen.text((text_x,text_y),label,fill=outline,font=font(12),
             stroke_width=1,stroke_fill=(20,26,22,235))
    return Image.alpha_composite(image,overlay).convert("RGB")
