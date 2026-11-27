from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from math import ceil
import numpy as np
from PIL import Image, ImageDraw

from .common import key, list_of, need, number, object_of, option, string, whole
from .context import Export, Reading, View
from .geometry import Point, Rect
from .models import Selection
from .raster import as_rgba, compose, font


STOCK={"a4":(210,297),"a5":(148,210),"letter":(215.9,279.4)}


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

    @classmethod
    def read(cls, args, views):
        panes=tuple(Pane.read(x,views,i) for i,x in enumerate(list_of(args.get("panes"),"拼页视野",1,12),1))
        arch=option(args.get("paper","a4"),"纸张",tuple(STOCK))
        direction=option(args.get("orientation","landscape"),"纸向",("landscape","portrait"))
        return cls(arch,direction,option(args.get("mode","fit"),"拼页比例",("fit","physical")),panes,
                   whole(args.get("columns",3),"图列数",1,5),
                   number(args.get("dpi",144),"目标 DPI",72,240),
                   number(args.get("margin",11),"页边 mm",5,36),
                   number(args.get("proof",20),"印样量尺 mm",5,100),
                   string(args.get("name") or "Microscope proof board","拼页标题",90,True))

    def px(self, mm: float) -> int:
        return int(round(mm*self.setting/25.4))

    def mm(self):
        a,b=STOCK[self.form]
        return (b,a) if self.lay=="landscape" else (a,b)

    def dimension(self):
        return tuple(self.px(q) for q in self.mm())


def _pane_image(tile, bounded: tuple[int,int], scale: float | None, style: str, sheet: Sheet) -> Image.Image:
    photo=as_rgba(tile.rgb,tile.where)
    source=photo.size
    if style=="physical":
        need(scale is not None,"实尺度拼页需要每张原图标尺")
        expected=(max(1,sheet.px(source[0]*scale/1000)),max(1,sheet.px(source[1]*scale/1000)))
        need(expected[0]<=bounded[0] and expected[1]<=bounded[1],"实尺度裁片超出格位，缩小裁框或减少列数")
        photo=photo.resize(expected,Image.Resampling.LANCZOS)
    else:
        photo.thumbnail(bounded,Image.Resampling.LANCZOS)
    return photo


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


def board(view: View, peers: dict[str,View], args: dict) -> Reading:
    sheet=Sheet.read(args,peers)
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
    pen.text((margin,margin//2),sheet.title,fill="#2b443b",font=font(max(18,sheet.px(5))))
    pen.line((margin,margin+title_h-9,width-margin,margin+title_h-9),fill="#9caa93",width=1)
    placements=[]
    for i,pane in enumerate(sheet.panes):
        peer=peers[pane.scan]
        position=pane.box
        readings=peer.plane(Selection(position,(),True))
        meter=peer.calibration()
        nominal=None
        if meter:
            a=meter.serial()
            need(sheet.mode!="physical" or abs(a["x_um_per_px"]-a["y_um_per_px"])<=.02*a["x_um_per_px"],
                 "非等比例标尺不能当单一倍率输出")
            nominal=a["x_um_per_px"]
        picture=_pane_image(readings,(space_w-12,space_h-52),nominal,sheet.mode,sheet)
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
                           "coverage":round(readings.fraction(),6),"source_scale_um_per_px":nominal})
    _print_surface(page,sheet,foot)
    stream=BytesIO()
    page.save(stream,format="PDF",resolution=sheet.setting,quality=96,title=sheet.title)
    report={"expected_size_mm":sheet.mm(),"pixel_canvas":[width,height],"mode":sheet.mode,"dpi":sheet.setting,
            "paper":sheet.form,"orientation":sheet.lay,"panes":placements,
            "measurement_bar":{"length_mm":sheet.proof,"pixels":sheet.px(sheet.proof)}}
    return Reading(report,{"image":Export.image(page,"microscopy-proof.png","拼页原尺寸位图"),
                           "pdf":Export(stream.getvalue(),"application/pdf","microscopy-proof.pdf","带印样尺的打印页")})


def location(report: dict, point: Point) -> dict:
    for pane in report["panes"]:
        x,y,w,h=pane["geometry"]
        if x<=point.x<x+w and y<=point.y<y+h:
            source=Rect(**pane["source_region"])
            native=Point(source.left+(point.x-x)*source.width/w,source.top+(point.y-y)*source.height/h)
            return {"scan":pane["scan"],"original":native.serial(),"page":point.serial(),"pane":pane}
    return {"scan":None,"original":None,"page":point.serial(),"pane":None}
