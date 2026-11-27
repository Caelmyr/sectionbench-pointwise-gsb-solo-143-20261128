from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
from PIL import Image, ImageDraw

from .common import Asset, json_bytes, need
from .geometry import Point, Rect
from .models import Calibration, Exposure, RegionMark, Selection
from .raster import arrays, encode_png, field_color, font, open_png, read_pixels
from .store import SourceStamp, Store


@dataclass(frozen=True)
class Tile:
    region: Rect
    rgb: np.ndarray
    where: np.ndarray
    raw: np.ndarray
    raw_support: np.ndarray

    @property
    def shape(self) -> tuple[int,int]:
        return self.region.height,self.region.width

    @property
    def available(self) -> int:
        return int(self.where.sum())

    def fraction(self) -> float:
        return self.available/self.region.area

    def bounds(self) -> tuple:
        return self.region.left,self.region.top,self.region.right,self.region.bottom


@dataclass
class View:
    record: dict
    settings: dict
    marks: list[dict]
    stamp: SourceStamp | dict
    original: Image.Image

    @classmethod
    def current(cls, store: Store, row: tuple) -> View:
        record,settings,marks,stamp=row
        reference=open_png(store.blobs.get(record["raster"]))
        table={item["kind"]:item["data"] for item in settings}
        return cls(record,table,marks,stamp,reference)

    @classmethod
    def archived(cls, store: Store, stamp: dict) -> View:
        record={**store.scan(stamp["scan"]),**stamp["view"],"raster":stamp["raster"],"preserved":stamp["original"]}
        settings={k:v["body"] for k,v in stamp["settings"].items()}
        marks=[{**mark,"enabled":True,"label":"archived","remark":""} for mark in stamp["marks"]]
        return cls(record,settings,marks,stamp,open_png(store.blobs.get(stamp["raster"],verify=True)))

    @property
    def size(self) -> tuple[int,int]:
        return self.original.size

    @property
    def identity(self) -> str:
        return self.record["id"]

    def shape_marks(self, skipped: tuple[str,...] = ()) -> list[tuple[dict,RegionMark]]:
        return [(m,RegionMark.read({**m,"enabled":bool(m["enabled"])},self.size)) for m in self.marks
                if m["enabled"] and m["id"] not in skipped]

    def light(self) -> Exposure | None:
        raw=self.settings.get("exposure")
        return Exposure.read(raw) if raw else None

    def calibration(self) -> Calibration | None:
        raw=self.settings.get("scale")
        return Calibration.loaded(raw) if raw else None

    def evidence(self) -> dict:
        return self.stamp.serial() if isinstance(self.stamp,SourceStamp) else self.stamp

    def plane(self, selection: Selection) -> Tile:
        region=selection.region
        raw,valid=arrays(self.original.crop(region.tuple()))
        visible=valid.copy()
        for _,mark in self.shape_marks(selection.omitted):
            if mark.material=="damage":
                visible &= ~mark.mask(region)
        transform=self.light() if selection.corrected else None
        active=transform.apply(raw) if transform else raw
        return Tile(region,active,visible,raw,valid)

    def full_plane(self, corrected: bool = True) -> Tile:
        region=Rect(0,0,*self.size)
        return self.plane(Selection(region,(),corrected))

    def image_with_marks(self, enabled: bool = True) -> Image.Image:
        current=self.original.convert("RGBA")
        if not enabled:
            return current
        overlay=Image.new("RGBA",current.size)
        pen=ImageDraw.Draw(overlay)
        shades={"mineral":"#57a38a","void":"#5abbc7","rim":"#e7c477",
                "opaque":"#423c63","damage":"#c35853","control":"#b08df5"}
        for _,mark in self.shape_marks():
            tint=field_color(shades[mark.material])
            if mark.path:
                points=[p.tuple() for p in mark.path.points]
                pen.polygon(points,fill=(*tint,65),outline=(*tint,245),width=2)
            else:
                box=mark.rect
                pen.rectangle((box.left,box.top,box.right-1,box.bottom-1),
                              fill=(*tint,55),outline=(*tint,245),width=2)
            pen.text((mark.rect.left+3,mark.rect.top+3),mark.label,fill=(*tint,255),
                     stroke_width=1,stroke_fill=(40,40,40,220),font=font(13))
        return Image.alpha_composite(current,overlay)


def summary_array(values: np.ndarray) -> dict:
    if not len(values):
        return {"min":None,"p10":None,"median":None,"p90":None,"max":None,"mean":None,"std":None,"count":0}
    q=np.percentile(values,[10,50,90])
    return {"min":round(float(np.min(values)),6),"p10":round(float(q[0]),6),
            "median":round(float(q[1]),6),"p90":round(float(q[2]),6),
            "max":round(float(np.max(values)),6),"mean":round(float(np.mean(values)),6),
            "std":round(float(np.std(values)),6),"count":int(len(values))}


def sample_point(view: View, point: Point, radius: int, corrected: bool) -> dict:
    x,y=int(point.x),int(point.y)
    region=Rect(max(0,x-radius),max(0,y-radius),min(view.size[0],x+radius+1),min(view.size[1],y+radius+1))
    tile=view.plane(Selection(region,(),corrected))
    padded=Rect(region.left,region.top,min(view.size[0],max(region.right,x+2)),
                min(view.size[1],max(region.bottom,y+2)))
    center=tile if padded==region else view.plane(Selection(padded,(),corrected))
    xs=np.array([point.x-padded.left])
    ys=np.array([point.y-padded.top])
    values,covered=read_pixels(center.rgb,center.where,xs,ys)
    tint=[round(float(p),3) for p in values[0]] if covered[0] else None
    rgb=[round(float(v),5) for v in tile.rgb[tile.where].mean(axis=0)] if tile.where.any() else None
    scale=view.calibration()
    bounds=tile.raw_support
    return {"pixel":point.serial(),"world_um":scale.world(point) if scale else None,
            "window":region.serial(),"observed_pixels":tile.available,"available_fraction":round(tile.fraction(),6),
            "paper_pixels":int(bounds.sum()),"color":tint,"window_rgb":rgb,
            "evidence":"observed" if covered[0] else "no_source"}


@dataclass(frozen=True)
class Export:
    data: bytes
    mime: str
    name: str
    description: str

    @classmethod
    def image(cls, image: Image.Image, name: str, description: str) -> Export:
        return cls(encode_png(image),"image/png",name,description)

    @classmethod
    def json(cls, value: Any, name: str, description: str) -> Export:
        return cls(json_bytes(value),"application/json",name,description)

    def asset(self, store: Store) -> Asset:
        return store.blobs.asset(self.data,self.mime,self.name,self.description)


@dataclass
class Reading:
    report: dict
    outputs: dict[str,Export]
    sample_points: list[dict] | None = None

    def files(self, store: Store) -> dict[str,Asset]:
        need(len(self.outputs)<=16,"单个成果附件太多")
        return {kind:export.asset(store) for kind,export in self.outputs.items()}
