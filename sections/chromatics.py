from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
import csv
import numpy as np
from PIL import Image, ImageDraw

from .common import list_of, need, number, object_of, option, string, whole
from .context import Export, Reading, View, summary_array
from .geometry import Rect
from .models import Selection
from .raster import as_rgba, color_lab, font


@dataclass(frozen=True)
class ColorChip:
    label: str
    rgb: tuple[float,float,float]

    @classmethod
    def read(cls, value) -> ColorChip:
        item=object_of(value,"色样")
        return cls(string(item.get("label"),"色样名",42,True),
                   tuple(number(c,"色值",0,255) for c in list_of(item.get("rgb"),"RGB色值",3,3)))


def _tones(color: np.ndarray) -> dict:
    report={}
    for offset,name in enumerate(("L","a","b")):
        row=color[:,offset]
        report[name]=summary_array(row)
    return report


def color_area(view: View, args: dict) -> Reading:
    scope=Selection.read(args,view.size,min_side=5,budget=1_500_000)
    tile=view.plane(scope)
    readers=tile.rgb[tile.where]
    need(tile.available>0,"样框内无原像")
    lab=color_lab(readers)
    median=np.median(readers,axis=0)
    tag=np.clip(np.rint(median),0,255).astype(int)
    count=whole(args.get("colors",7),"色群数",2,24)
    quantization=whole(args.get("bucket",16),"颜色分组宽度",4,64)
    group=(np.floor(readers/quantization)).astype(int)
    labels,inv,records=np.unique(group,return_inverse=True,return_counts=True,axis=0)
    chosen=np.argsort(-records)[:count]
    colors=[]
    for idx in chosen:
        pixels=readers[inv==idx]
        color=np.rint(pixels.mean(axis=0)).astype(int)
        colors.append({"rgb":color.tolist(),"pixels":int(len(pixels)),
                       "part":round(len(pixels)/len(readers),6),
                       "swatch":"#%02x%02x%02x"%tuple(color)})
    width=620
    paper=Image.new("RGB",(width,100+len(colors)*38),(41,53,48))
    draw=ImageDraw.Draw(paper)
    draw.text((20,19),"MICROSCOPE COLOR / ORIGINAL COVERAGE",font=font(17),fill="#cddcc7")
    for n,chip in enumerate(colors):
        top=69+n*38
        bar=35+int(chip["part"]*(width-248))
        draw.rectangle((18,top,bar,top+21),fill=chip["swatch"],outline="#647966")
        draw.text((width-167,top+3),f"{chip['part']:.1%} {chip['swatch']}",font=font(12),fill="#dce5cc")
    return Reading({"scope":scope.region.serial(),"coverage":tile.fraction(),"median_rgb":tag.tolist(),
                    "median_hex":"#%02x%02x%02x"%tuple(tag),"lab":_tones(lab),"groups":colors,
                    "dominant_pixels":len(readers)},
                   {"image":Export.image(paper,"field-palette.png","样区色群"),
                    "source":Export.image(as_rgba(tile.raw,tile.raw_support),"source-palette.png","色群原样")})


@dataclass(frozen=True)
class Anchor:
    name: str
    selection: Rect

    @classmethod
    def read(cls,raw, size, i):
        item=object_of(raw,"参比样框")
        return cls(string(item.get("name") or f"R{i}","参比名",30,True),
                   Rect.read(item.get("box"),size,"参比框",4,420_000))


def color_references(view: View,args: dict) -> Reading:
    anchors=[Anchor.read(value,view.size,i) for i,value in enumerate(list_of(args.get("patches"),"参比样框",2,18),1)]
    compare=[ColorChip.read(item) for item in list_of(args.get("targets",[]),"参考色",0,18)]
    need(not compare or len(compare)==len(anchors),"参比标准数与样框不一致")
    scope=Selection.read(args,view.size,budget=2_000_000)
    labels=[]
    base=view.plane(scope)
    rendering=as_rgba(base.raw,base.raw_support).convert("RGBA")
    ink=ImageDraw.Draw(rendering)
    for i,piece in enumerate(anchors):
        need(scope.region.extent(piece.selection)==piece.selection,"参比框必须位于当前比较区内")
        part=view.plane(Selection(piece.selection,scope.omitted,scope.corrected))
        selected=part.rgb[part.where]
        shown={"name":piece.name,"source":piece.selection.serial(),"coverage":part.fraction(),"rgb":None,
               "lab":[],"delta_e":None}
        if len(selected)>0:
            median=np.median(selected,axis=0)
            measured=color_lab(median)
            shown.update(rgb=[round(float(q),5) for q in median],lab=[round(float(q),6) for q in measured])
            if compare:
                expected=color_lab(np.array(compare[i].rgb))
                shown.update(target=compare[i].label,
                             delta_e=float(np.linalg.norm(measured-expected)))
        labels.append(shown)
        x,y=piece.selection.left-scope.region.left,piece.selection.top-scope.region.top
        ink.rectangle((x,y,x+piece.selection.width,y+piece.selection.height),outline="#f2bd79",width=2)
        ink.text((x+3,y+5),piece.name,fill="#eac78b",font=font(13),stroke_width=1,stroke_fill="#39493f")
    pair=[]
    for a in range(len(labels)):
        for b in range(a+1,len(labels)):
            one,two=labels[a],labels[b]
            if one["lab"] and two["lab"]:
                delta=float(np.linalg.norm(np.array(one["lab"])-np.array(two["lab"])))
                pair.append({"ref":[one["name"],two["name"]],"separation":round(delta,6)})
    return Reading({"scope":scope.region.serial(),"references":labels,"pair_distances":pair},
                   {"image":Export.image(rendering,"reference-tones.png","原样参比方框"),
                    "reference":Export.json(labels,"reference-tones.json","真实读数和比较值")})


def _retardance_samples(cfg):
    rows=list_of(cfg.get("reference_colors"),"实际干涉色对照",3,40)
    decoded=[]
    for record in rows:
        raw=object_of(record,"干涉色参照")
        chip=ColorChip.read(raw)
        start=number(raw.get("from_nm"),"迟滞范围起点",0,6000)
        end=number(raw.get("to_nm"),"迟滞范围终点",start+.001,8000)
        decoded.append({"label":chip.label,"rgb":chip.rgb,"from_nm":start,"to_nm":end,
                        "lab":color_lab(np.asarray(chip.rgb))})
    return decoded


def _draw_reference(rows) -> Image.Image:
    page=Image.new("RGB",(680,104+len(rows)*45),(36,46,41))
    pen=ImageDraw.Draw(page)
    pen.text((27,18),"INTERFERENCE TINT / INSTRUMENT REFERENCE SWATCHES",font=font(17),fill="#c5d8bc")
    for i,row in enumerate(rows):
        top=70+i*44
        color=tuple(int(q) for q in row["rgb"])
        pen.rectangle((29,top,129,top+30),fill=color,outline="#72875c")
        pen.text((147,top+4),row["label"],font=font(14),fill="#dfe7cc")
        pen.text((402,top+4),f"{row['from_nm']:g} to {row['to_nm']:g} nm",font=font(14),fill="#dfe7cc")
    return page


def interference(view: View, args: dict) -> Reading:
    need(view.record["lighting"]=="xpl","干涉色参考须为正交偏光原照")
    selection=Selection.read(args,view.size,budget=700_000)
    tile=view.plane(selection)
    need(tile.available>=5,"观察范围只有很少的实底")
    references=_retardance_samples(args)
    fit=color_lab(tile.rgb[tile.where])
    center=np.median(fit,axis=0)
    max_distance=number(args.get("delta_limit",9),"可接受颜色间距",.1,50)
    thickness=args.get("thickness")
    thickness=number(thickness,"已知岩片厚度 μm",2,1500) if thickness is not None else None
    result=[]
    for item in references:
        separation=float(np.linalg.norm(item["lab"]-center))
        begin,end=item["from_nm"],item["to_nm"]
        read={key:item[key] for key in ("label","rgb","from_nm","to_nm")}
        read.update(delta_e=round(separation,6),qualified=separation<=max_distance)
        if thickness:
            read["apparent_birefringence"]=[round(begin/(thickness*1000),7),round(end/(thickness*1000),7)]
        result.append(read)
    result.sort(key=lambda row:row["delta_e"])
    plausible=[q for q in result if q["qualified"]]
    report={"scope":selection.region.serial(),"coverage":tile.fraction(),"camera_lab":center.tolist(),
            "thickness_um":thickness,"threshold":max_distance,"matched":plausible,"candidate_colors":result,
            "status":"unmatched" if not plausible else "compatible"}
    return Reading(report,{"image":Export.image(_draw_reference(result),"interference-reference.png","同仪器参考色"),
                           "source":Export.image(as_rgba(tile.raw,tile.raw_support),"interference-source.png","实际选区")})
