from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from itertools import permutations
from math import ceil, floor
from time import struct_time
import numpy as np
from PIL import Image, ImageDraw

from .common import key, list_of, need, nonempty_distinct, number, object_of, option, string, whole
from .context import Export, Reading, View
from .geometry import Point, Rect
from .models import Selection
from .raster import as_rgba, font


STOCK={"a4":(210,297),"a5":(148,210),"letter":(215.9,279.4)}
MAX_PANES=6
# 整页共同放大倍率：打印 mm / 实物 mm。1 即与薄片 1:1 实尺。
# 倍率完全由毫米版心与照片实物尺寸推出，这里只保留极小值做合理性兜底。
K_MIN=0.02


@dataclass(frozen=True)
class Pane:
    scan: str
    box: Rect
    title: str

    @classmethod
    def read(cls,item,views,ordinal):
        raw=object_of(item,"拼页照片")
        identity=key(raw.get("scan"),"拼页视野")
        need(identity in views,"未找到拼页视野")
        desc=views[identity].record["title"]
        return cls(identity,Rect.read(raw.get("region"),views[identity].size,"拼页裁框",6,1_500_000),
                   string(raw.get("title") or desc,"图格名称",52,True))


@dataclass(frozen=True)
class Sheet:
    form: str
    lay: str
    mode: str
    panes: tuple[Pane,...]
    columns: int
    setting: float
    margin: float
    proof: float
    title: str
    area_w: float | None
    area_h: float | None
    gap: float
    objective: str
    pair: tuple[str,str] | None

    @classmethod
    def read(cls, args, views):
        panes=tuple(Pane.read(x,views,i) for i,x in enumerate(list_of(args.get("panes"),"拼页视野",1,MAX_PANES),1))
        nonempty_distinct([p.scan for p in panes],"拼页视野")
        arch=option(args.get("paper","a4"),"纸张",tuple(STOCK))
        direction=option(args.get("orientation","landscape"),"纸向",("landscape","portrait"))
        mode=option(args.get("mode","physical"),"拼页比例",("fit","physical"))
        pair=None
        if args.get("pair") is not None:
            raw=list_of(args.get("pair"),"同粒双光路照片",2,2)
            pair=tuple(key(q,"同粒双光路照片") for q in raw)
            need(len(set(pair))==2,"同粒双光路需两张不同照片")
            need(all(q in {p.scan for p in panes} for q in pair),"同粒双光路照片必须在拼页内")
        area_w=number(args["type_width"],"版心宽 mm",20,2000) if args.get("type_width") is not None else None
        area_h=number(args["type_height"],"版心高 mm",20,2000) if args.get("type_height") is not None else None
        return cls(arch,direction,mode,panes,
                   whole(args.get("columns",3),"图列数",1,5),
                   number(args.get("dpi",144),"目标 DPI",72,240),
                   number(args.get("margin",11),"页边 mm",5,36),
                   number(args.get("proof",20),"印样量尺 mm",5,100),
                   string(args.get("name") or "Microscope proof board","拼页标题",90,True),
                   area_w,area_h,
                   number(args.get("gap",3.5),"图间间隔 mm",0,30),
                   option(args.get("objective","magnification"),"选版目标",("magnification","order")),
                   pair)

    def px(self, mm: float) -> int:
        return int(round(mm*self.setting/25.4))

    def mm(self):
        a,b=STOCK[self.form]
        return (b,a) if self.lay=="landscape" else (a,b)

    def dimension(self):
        return tuple(self.px(q) for q in self.mm())

    def type_area(self) -> tuple[float,float]:
        w,h=self.mm()
        # 默认占满可用纸面：横向去掉两侧页边，纵向再让出标题带与底边
        return (self.area_w if self.area_w is not None else w-2*self.margin,
                self.area_h if self.area_h is not None else h-2*self.margin-34)


def _isotropic(view: View) -> float:
    meter=view.calibration()
    need(meter is not None,"实尺度拼页需要每张原照拥有等距标尺")
    a=meter.serial()
    need(abs(a["x_um_per_px"]-a["y_um_per_px"])<=.02*a["x_um_per_px"],"非等比例标尺不能当单一倍率输出")
    return float(a["x_um_per_px"])


def _print_surface(page: Image.Image, sheet: Sheet, foot: int):
    pen=ImageDraw.Draw(page)
    left=sheet.px(sheet.margin)
    width,length=page.size
    h=sheet.px(4)
    pen.line((left,foot,left+sheet.px(sheet.proof),foot),fill="#3d4b3e",width=2)
    for x in (left,left+sheet.px(sheet.proof)):
        pen.line((x,foot-h//2,x,foot+h//2),fill="#3d4b3e",width=2)
    pen.text((left+sheet.px(sheet.proof)+11,foot-h),f"{sheet.proof:g} mm print check",font=font(17),fill="#435b49")
    pen.text((width-left-sheet.px(48),foot-h),f"{sheet.form.upper()}  |  {sheet.setting:g} dpi",
             font=font(15),fill="#435b49")


def _title_band(page: Image.Image, sheet: Sheet, note: str):
    pen=ImageDraw.Draw(page)
    margin=sheet.px(sheet.margin)
    title_h=sheet.px(16)
    pen.text((margin,margin//2),sheet.title,fill="#2b443b",font=font(max(18,sheet.px(5))))
    pen.line((margin,margin+title_h-9,page.size[0]-margin,margin+title_h-9),fill="#9caa93",width=1)
    if note:
        pen.text((page.size[0]-margin-sheet.px(96),margin//2),note,font=font(14),fill="#566651")


# 固定 PDF 文档日期，保证同资料重算字节一致（否则 Pillow 写入当前墙钟时间）
PDF_EPOCH=struct_time((2000,1,1,0,0,0,5,1,0))


def _save_pdf(page: Image.Image, sheet: Sheet) -> bytes:
    stream=BytesIO()
    page.save(stream,format="PDF",resolution=sheet.setting,quality=96,title=sheet.title,
              creationDate=PDF_EPOCH,modDate=PDF_EPOCH)
    return stream.getvalue()


# --------------------------------------------------------------------------- #
# 旧版自适应拼页：保留以重算历史成果
# --------------------------------------------------------------------------- #
def _fit_image(tile, bounded: tuple[int,int]) -> Image.Image:
    photo=as_rgba(tile.rgb,tile.where)
    photo.thumbnail(bounded,Image.Resampling.LANCZOS)
    return photo


def board_fit(sheet: Sheet, peers: dict[str,View]) -> Reading:
    width,height=sheet.dimension()
    need(width*height<=8_500_000,"画布超过打印输出预算")
    page=Image.new("RGB",(width,height),(249,247,238))
    pen=ImageDraw.Draw(page)
    margin=sheet.px(sheet.margin)
    title_h=sheet.px(16)
    foot=height-margin//2
    gap=sheet.px(3.5)
    columns=min(len(sheet.panes),sheet.columns)
    rows=ceil(len(sheet.panes)/columns)
    space_w=(width-margin*2-gap*(columns-1))//columns
    space_h=(height-margin*2-title_h-gap*(rows-1))//rows
    need(min(space_w,space_h)>=86,"页面格位过窄")
    _title_band(page,sheet,"")
    placements=[]
    for i,pane in enumerate(sheet.panes):
        peer=peers[pane.scan]
        position=pane.box
        readings=peer.plane(Selection(position,(),True))
        picture=_fit_image(readings,(space_w-12,space_h-52))
        pcol=i%columns
        prow=i//columns
        x=margin+pcol*(space_w+gap)
        y=margin+title_h+prow*(space_h+gap)
        pen.rectangle((x,y,x+space_w,y+space_h),fill="#f2efe0",outline="#c2c9b5",width=1)
        pen.text((x+7,y+3),f"{i+1:02d}  {pane.title}",fill="#394f40",font=font(16))
        ink=(x+(space_w-picture.width)//2,y+26+(space_h-52-picture.height)//2)
        page.paste(picture,ink,mask=picture.getchannel("A"))
        footnote=f"{peer.record['lighting'].upper()}  {peer.record['angle']:g} deg  /  {readings.fraction():.0%} observed"
        pen.text((x+7,y+space_h-22),footnote,font=font(13),fill="#566651")
        placements.append({"scan":peer.identity,"source_region":position.serial(),
                           "geometry":[*ink,picture.width,picture.height],
                           "coverage":round(readings.fraction(),6),"source_scale_um_per_px":None})
    _print_surface(page,sheet,foot)
    pdf=_save_pdf(page,sheet)
    report={"expected_size_mm":sheet.mm(),"pixel_canvas":[width,height],"mode":"fit","dpi":sheet.setting,
            "paper":sheet.form,"orientation":sheet.lay,"panes":placements,
            "measurement_bar":{"length_mm":sheet.proof,"pixels":sheet.px(sheet.proof)}}
    return Reading(report,{"image":Export.image(page,"microscopy-proof.png","拼页原尺寸位图"),
                           "pdf":Export(pdf,"application/pdf","microscopy-proof.pdf","带印样尺的打印页")})


# --------------------------------------------------------------------------- #
# 实尺拼页：整纸同一放大倍率，原方向、不裁切
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Cell:
    pane: Pane
    col: int
    row: int
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class Plan:
    order: tuple[int,...]
    columns: int
    rows: int
    k: float
    inversions: int
    cells: tuple[Cell,...]


def _valid_orders(n: int, columns: int, pair: tuple[str,str] | None, scans: tuple[str,...]):
    base=tuple(range(n))
    for order in permutations(base):
        if pair is not None:
            ia,ib=scans.index(pair[0]),scans.index(pair[1])
            pa,pb=order.index(ia),order.index(ib)
            # 行主序：同排且列相邻
            if pa//columns!=pb//columns or abs(pa-pb)!=1:
                continue
        yield order


def _inversions(order: tuple[int,...]) -> int:
    return sum(1 for a in range(len(order)) for b in range(a+1,len(order)) if order[a]>order[b])


# 每个图格内为标题与脚注预留的纵向像素（与绘制时的 26px 题头、22px 脚注对应）
CELL_HEAD=26
CELL_FOOT=26


def _plan_for(sheet: Sheet, images: list[Image.Image], scales: list[float],
              columns: int, order: tuple[int,...], area_px: tuple[int,int], origin_px: tuple[int,int]) -> Plan:
    n=len(sheet.panes)
    rows=ceil(n/columns)
    gap_px=sheet.px(sheet.gap)
    cell_w=(area_px[0]-gap_px*(columns-1))//columns
    cell_h=(area_px[1]-gap_px*(rows-1))//rows
    image_h=cell_h-CELL_HEAD-CELL_FOOT
    need(min(cell_w,image_h)>=sheet.px(4),"版心格位过窄，放大后照片放不下")
    ox,oy=origin_px
    k_values=[]
    cells=[]
    for slot,pane_idx in enumerate(order):
        pane=sheet.panes[pane_idx]
        col=slot%columns
        row=slot//columns
        region_w,region_h=images[pane_idx].size
        # 打印 mm = 原照实物 mm * k；原照实物 mm = 像素 × μm/px / 1000
        limit_w=(cell_w-18)*25.4/sheet.setting
        limit_h=image_h*25.4/sheet.setting
        physical_w=region_w*scales[pane_idx]/1000.0
        physical_h=region_h*scales[pane_idx]/1000.0
        k_values.append(min(limit_w/physical_w,limit_h/physical_h))
        cells.append(Cell(pane,col,row,ox+col*(cell_w+gap_px),oy+row*(cell_h+gap_px),cell_w,cell_h))
    k=max(K_MIN,min(k_values))
    return Plan(order,columns,rows,k,_inversions(order),tuple(cells))


def physical_board(sheet: Sheet, peers: dict[str,View]) -> Reading:
    n=len(sheet.panes)
    width,height=sheet.dimension()
    need(width*height<=8_500_000,"画布超过打印输出预算")
    area_w,area_h=sheet.type_area()
    page_w,page_h=sheet.mm()
    need(area_w<=page_w-2*sheet.margin and area_h<=page_h-2*sheet.margin-12,"毫米版心超出纸面可排范围")
    scales=[_isotropic(peers[p.scan]) for p in sheet.panes]
    rendered=[]
    for pane in sheet.panes:
        tile=peers[pane.scan].plane(Selection(pane.box,(),True))
        rendered.append((tile,as_rgba(tile.rgb,tile.where)))
    scans=tuple(p.scan for p in sheet.panes)
    area_px=(sheet.px(area_w),sheet.px(area_h))
    origin_px=((width-area_px[0])//2,sheet.px(sheet.margin)+sheet.px(16))
    need(origin_px[1]+area_px[1]<=height-sheet.px(sheet.margin)-sheet.px(8),"毫米版心纵向放不下，请减小版心高")
    candidates=[]
    for columns in range(max(1,ceil(n/2)),n+1):
        for order in _valid_orders(n,columns,sheet.pair,scans):
            plan=_plan_for(sheet,[img for _,img in rendered],scales,columns,order,area_px,origin_px)
            key_rank=(-plan.k,plan.inversions) if sheet.objective=="magnification" else (plan.inversions,-plan.k)
            candidates.append((key_rank,plan))
    need(candidates,"没有满足同粒相邻条件的排法")
    candidates.sort(key=lambda q:q[0])
    plan=candidates[0][1]
    page=Image.new("RGB",(width,height),(249,247,238))
    pen=ImageDraw.Draw(page)
    _title_band(page,sheet,f"k={plan.k:g}x  inv={plan.inversions}  {plan.columns}x{plan.rows}")
    pen.rectangle((origin_px[0],origin_px[1],origin_px[0]+area_px[0],origin_px[1]+area_px[1]),
                  outline="#8f9c83",width=2)
    placements=[]
    pair_set=set(sheet.pair) if sheet.pair else set()
    for slot,cell in enumerate(plan.cells):
        pane_idx=plan.order[slot]
        pane=sheet.panes[pane_idx]
        peer=peers[pane.scan]
        tile,picture0=rendered[pane_idx]
        target_w=max(1,int(round(picture0.size[0]*scales[pane_idx]/1000.0*plan.k*sheet.setting/25.4)))
        target_h=max(1,int(round(picture0.size[1]*scales[pane_idx]/1000.0*plan.k*sheet.setting/25.4)))
        need(target_w<=cell.w and target_h<=cell.h,"实尺度裁片超出格位")
        picture=picture0.resize((target_w,target_h),Image.Resampling.LANCZOS)
        pen.rectangle((cell.x,cell.y,cell.x+cell.w,cell.y+cell.h),fill="#f2efe0",outline="#c2c9b5",width=1)
        label=pane.title if font(16).getlength(f"{slot+1:02d}  {pane.title}")<=cell.w-14 else pane.title[:18]+"…"
        pen.text((cell.x+7,cell.y+4),f"{slot+1:02d}  {label}",fill="#394f40",font=font(16))
        image_top=cell.y+CELL_HEAD
        image_band=cell.h-CELL_HEAD-CELL_FOOT
        ink=(cell.x+(cell.w-target_w)//2,image_top+(image_band-target_h)//2)
        need(ink[1]>=image_top and ink[1]+target_h<=cell.y+cell.h-CELL_FOOT,"实尺度裁片超出格位图区")
        page.paste(picture,ink,mask=picture.getchannel("A"))
        tag=" · 同粒双光路" if pane.scan in pair_set else ""
        footnote=f"{peer.record['lighting'].upper()} {peer.record['angle']:g}° · {tile.fraction():.0%}{tag}"
        pen.text((cell.x+7,cell.y+cell.h-19),footnote,font=font(12),fill="#566651")
        placements.append({"scan":peer.identity,"source_region":pane.box.serial(),
                           "geometry":[*ink,picture.width,picture.height],
                           "cell":[cell.x,cell.y,cell.w,cell.h],
                           "coverage":round(tile.fraction(),6),
                           "source_scale_um_per_px":round(scales[pane_idx],6),
                           "entry_index":pane_idx+1,"slot":slot+1})
    foot=height-sheet.margin//2
    _print_surface(page,sheet,foot)
    pdf=_save_pdf(page,sheet)
    report={"expected_size_mm":sheet.mm(),"pixel_canvas":[width,height],"mode":"physical","dpi":sheet.setting,
            "paper":sheet.form,"orientation":sheet.lay,"panes":placements,
            "type_area_mm":[area_w,area_h],"type_area_px":[*area_px],"type_origin_px":[*origin_px],
            "gap_mm":sheet.gap,"objective":sheet.objective,"pair":list(sheet.pair) if sheet.pair else None,
            "common_magnification":round(plan.k,8),"columns":plan.columns,"rows":plan.rows,
            "entry_order":list(i+1 for i in plan.order),"inversions":plan.inversions,
            "measurement_bar":{"length_mm":sheet.proof,"pixels":sheet.px(sheet.proof)}}
    return Reading(report,{"image":Export.image(page,"microscopy-proof.png","拼页原尺寸位图"),
                           "pdf":Export(pdf,"application/pdf","microscopy-proof.pdf","带印样尺的打印页")})


def board(view: View, peers: dict[str,View], args: dict) -> Reading:
    sheet=Sheet.read(args,peers)
    return board_fit(sheet,peers) if sheet.mode=="fit" else physical_board(sheet,peers)


# --------------------------------------------------------------------------- #
# 像点回查与纸面毫米圆斑取证
# --------------------------------------------------------------------------- #
def _pane_at(report: dict, point: Point) -> dict | None:
    for pane in report["panes"]:
        x,y,w,h=pane["geometry"]
        if x<=point.x<x+w and y<=point.y<y+h:
            return pane
    return None


def _native_point(pane: dict, point: Point) -> Point:
    x,y,w,h=pane["geometry"]
    source=Rect(**pane["source_region"])
    return Point(source.left+(point.x-x)*source.width/w,source.top+(point.y-y)*source.height/h)


def location(report: dict, point: Point) -> dict:
    pane=_pane_at(report,point)
    if pane is None:
        return {"scan":None,"original":None,"page":point.serial(),"pane":None}
    native=_native_point(pane,point)
    return {"scan":pane["scan"],"original":native.serial(),"page":point.serial(),"pane":pane}


def disk_check(report: dict, point: Point, diameter_mm: float, views: dict[str,View]) -> dict:
    pane=_pane_at(report,point)
    base={"page":point.serial(),"diameter_mm":diameter_mm}
    if pane is None:
        return {**base,"scan":None,"original":None,"evidence":"no_source",
                "reason":"测光位置落在图格照片之外","samples":0,"observed":0}
    dpi=report["dpi"]
    radius_px=max(0.5,diameter_mm*dpi/25.4/2.0)
    r_int=max(1,int(ceil(radius_px)))
    xs=np.arange(floor(point.x-r_int),ceil(point.x+r_int)+1)
    ys=np.arange(floor(point.y-r_int),ceil(point.y+r_int)+1)
    grid_x,grid_y=np.meshgrid(xs,ys)
    inside=(grid_x-point.x)**2+(grid_y-point.y)**2<=radius_px**2
    sample_x=grid_x[inside]
    sample_y=grid_y[inside]
    x0,y0,w,h=pane["geometry"]
    source=Rect(**pane["source_region"])
    frac_x=(sample_x-x0)/w
    frac_y=(sample_y-y0)/h
    nat_x=source.left+frac_x*source.width
    nat_y=source.top+frac_y*source.height
    out_of_frame=(nat_x<source.left)|(nat_x>=source.right)|(nat_y<source.top)|(nat_y>=source.bottom)
    view=views[pane["scan"]]
    tile=view.plane(Selection(source,(),True))
    ix=np.floor(nat_x).astype(int)-source.left
    iy=np.floor(nat_y).astype(int)-source.top
    valid=~out_of_frame
    covered=np.zeros(len(sample_x),dtype=bool)
    if valid.any():
        covered[valid]=tile.where[iy[valid],ix[valid]]
    observed=int(covered.sum())
    samples=int(len(sample_x))
    if out_of_frame.any():
        reason="圆斑有部分超出原裁框"
        status="no_source"
    elif observed<samples:
        reason="圆斑有部分落在格子的原照缺区（透明区或启用的缺区标注）"
        status="no_source"
    else:
        reason="整个圆斑均有实际原照证据"
        status="observed"
    native=_native_point(pane,point)
    colors=tile.rgb[iy[valid],ix[valid]][covered[valid]] if observed else np.zeros((0,3))
    mean_rgb=[round(float(v),3) for v in colors.mean(axis=0)] if observed else None
    scale_um=pane.get("source_scale_um_per_px")
    native_radius=(round(radius_px*(source.width/max(1,w))*scale_um,5) if scale_um else None)
    return {**base,"scan":pane["scan"],"original":native.serial(),"evidence":status,"reason":reason,
            "samples":samples,"observed":observed,"missing":samples-observed,
            "source_region":source.serial(),"mean_rgb":mean_rgb,"native_radius_um":native_radius}
