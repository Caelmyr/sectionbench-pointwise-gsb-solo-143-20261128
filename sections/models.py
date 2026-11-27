from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from .common import flag, key, list_of, need, number, object_of, option, string, whole
from .geometry import Path, Point, Rect, Transform, checked_points, fit_affine


LIGHTING={"ppl":"单偏光","xpl":"正交偏光","reflected":"反射光","reference":"校验照"}
MATERIALS={"mineral":"矿物区域","void":"孔隙","rim":"接触边","opaque":"不透明粒","damage":"原图缺区","control":"比对参照"}
REVIEW={"confirmed":"确认","needs-work":"待复查","discarded":"作废"}
SAMPLE_DECISIONS={"undecided":"未判","counted":"归类","invalid":"图像不可读","excluded":"排除"}


def optional_number(raw: dict, field: str, label: str, default: float, low: float, high: float) -> float:
    return number(raw.get(field,default),label,low,high)


def slide_fields(raw: Any) -> dict:
    body=object_of(raw,"岩片资料")
    thickness=body.get("thickness")
    return {"title":string(body.get("title"),"岩片名称",88,True),
            "inventory":string(body.get("inventory"),"岩片编号",36,True),
            "material":string(body.get("material"),"所属岩性",56),
            "description":string(body.get("description"),"岩片说明",600),
            "thickness":number(thickness,"厚度 μm",2,1500) if thickness not in (None,"") else None}


def scan_fields(raw: Any, default_title: str = "") -> dict:
    item=object_of(raw,"视野资料")
    return {"title":string(item.get("title") or default_title,"视野名称",90,True),
            "lighting":option(item.get("lighting","ppl"),"光路",tuple(LIGHTING)),
            "angle":number(item.get("angle",0),"转台角度",-36000,36000)%360,
            "field":string(item.get("field","A1"),"拍摄场号",36,True),
            "objective":number(item.get("objective",10),"物镜倍率",1,200),
            "note":string(item.get("note"),"操作备注",450)}


@dataclass(frozen=True)
class Calibration:
    kind: str
    transform: Transform
    controls: list[dict]
    mean_error: float

    @classmethod
    def measure(cls, value: Any, size: tuple[int,int]) -> Calibration:
        form=object_of(value,"显微标尺")
        kind=option(form.get("kind","bar"),"标尺方式",("bar","grid"))
        points=checked_points(form.get("points"),"标尺点",size,2 if kind=="bar" else 3,20)
        if kind=="bar":
            need(len(points)==2,"一维标尺应点两个端点")
            a,b=points
            measured=a.distance(b)
            need(measured>=8,"尺条在照片上至少跨 8 像素")
            distance=number(form.get("length"),"实际尺条 μm",.1,500000)
            theta=np.arctan2(b.y-a.y,b.x-a.x)
            mag=distance/measured
            matrix=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])*mag
            mapped=[Point(0,0),Point(distance,0)]
            transform=Transform.from_numpy(matrix,-matrix@np.array(a.tuple()))
            error=0.0
        else:
            mapped=[Point.read(q,"物理标尺点 μm") for q in list_of(form.get("world"),"实物坐标",len(points),len(points))]
            transform,errors=fit_affine(points,mapped,"affine")
            error=float(np.mean(errors))
            need(error<=.15*max(q.distance(mapped[0]) for q in mapped),"标尺点不支持一个稳定实物坐标系")
        return cls(kind,transform,[{"pixel":i.serial(),"um":j.serial()} for i,j in zip(points,mapped)],error)

    @classmethod
    def loaded(cls, value: dict) -> Calibration:
        return cls(value["kind"],Transform.read(value["transform"]),value["anchors"],value["mean_error_um"])

    def serial(self) -> dict:
        a,b=self.transform.matrix
        return {"kind":self.kind,"transform":self.transform.serial(),"anchors":self.controls,
                "mean_error_um":round(self.mean_error,6),
                "x_um_per_px":round(float(np.hypot(a[0],b[0])),6),
                "y_um_per_px":round(float(np.hypot(a[1],b[1])),6),
                "um2_per_px":round(abs(self.transform.determinant()),8)}

    def world(self, point: Point) -> dict:
        return self.transform.point(point).serial()


@dataclass(frozen=True)
class Exposure:
    lifts: tuple[float,float,float]
    powers: tuple[float,float,float]
    dark: float
    white: float

    @classmethod
    def read(cls, value: Any) -> Exposure:
        item=object_of(value,"照明修正")
        lifts=[number(c,"通道增益",.1,8) for c in list_of(item.get("gains",[1,1,1]),"通道增益",3,3)]
        powers=[number(c,"通道曲线",.2,5) for c in list_of(item.get("gamma",[1,1,1]),"通道曲线",3,3)]
        dark=number(item.get("black",0),"输入黑端",0,.8)
        white=number(item.get("white",1),"输入亮端",.1,1)
        need(white-dark>=.05,"输入黑亮端须至少相差 0.05")
        return cls(tuple(lifts),tuple(powers),dark,white)

    def apply(self, values: np.ndarray) -> np.ndarray:
        stretch=(values.astype(np.float32)/255-self.dark)/(self.white-self.dark)
        return np.clip(np.clip(stretch,0,1)**np.asarray(self.powers)*np.asarray(self.lifts)*255,0,255)

    def serial(self) -> dict:
        return {"gains":self.lifts,"gamma":self.powers,"black":self.dark,"white":self.white}


@dataclass(frozen=True)
class RegionMark:
    material: str
    label: str
    remark: str
    enabled: bool
    rect: Rect
    path: Path | None

    @classmethod
    def read(cls, value: Any, dimensions: tuple[int,int]) -> RegionMark:
        raw=object_of(value,"原图标注")
        geom=object_of(raw.get("geometry"),"标注区域")
        material=option(raw.get("material","mineral"),"标注类别",tuple(MATERIALS))
        if geom.get("polygon") is not None:
            path=Path.read(geom["polygon"],dimensions,"标注边点",3,90)
            need(path.polygon_area()>=4,"多边形面积太小")
            rect=path.bounds()
            rect=Rect(rect.left,rect.top,min(rect.right,dimensions[0]),min(rect.bottom,dimensions[1]))
        else:
            path=None
            rect=Rect.read(geom.get("rect"),dimensions,"标注框",2)
        return cls(material,string(raw.get("label"),"标注名称",70,True),
                   string(raw.get("remark"),"标注说明",280),
                   flag(raw.get("enabled",True),"启用标注"),rect,path)

    def serial(self) -> dict:
        shape={"rect":self.rect.serial()} if self.path is None else {"polygon":self.path.serial()}
        return {"material":self.material,"label":self.label,"remark":self.remark,"enabled":self.enabled,
                "geometry":shape}

    def mask(self, bounds: Rect) -> np.ndarray:
        area=np.zeros((bounds.height,bounds.width),dtype=bool)
        clip=bounds.extent(self.rect)
        if clip is None:
            return area
        section=np.s_[clip.top-bounds.top:clip.bottom-bounds.top,clip.left-bounds.left:clip.right-bounds.left]
        if self.path:
            area[section]=self.path.mask(clip)
        else:
            area[section]=True
        return area


@dataclass(frozen=True)
class Level:
    floor: float
    ceiling: float

    @classmethod
    def read(cls, raw: Any, label: str, default: tuple[float,float] = (0,1)) -> Level:
        values=list_of(default if raw is None else raw,label,2,2)
        floor=number(values[0],label+"下沿",0,1)
        ceiling=number(values[1],label+"上沿",0,1)
        need(ceiling>floor,label+"上沿必须高于下沿")
        return cls(floor,ceiling)

    def serial(self) -> list[float]:
        return [self.floor,self.ceiling]

    def contains(self, colors: np.ndarray) -> np.ndarray:
        return (colors>=self.floor)&(colors<=self.ceiling)


@dataclass(frozen=True)
class Selection:
    region: Rect
    omitted: tuple[str,...]
    corrected: bool

    @classmethod
    def read(cls, raw: dict, size: tuple[int,int], *, min_side: int = 5, budget: int = 4_000_000) -> Selection:
        return cls(Rect.read(raw.get("region"),size,"测量框",min_side,budget),
                   tuple(key(value,"忽略标注") for value in list_of(raw.get("ignore_marks",[]),"忽略标注",0,100)),
                   flag(raw.get("corrected",True),"采用照明修正"))

    def serial(self) -> dict:
        return {"region":self.region.serial(),"ignore_marks":self.omitted,"corrected":self.corrected}


def review_fields(raw: Any) -> dict:
    data=object_of(raw,"成果复核")
    return {"decision":option(data.get("decision"),"审核结果",tuple(REVIEW)),
            "assessor":string(data.get("assessor"),"复核人",55,True),
            "reason":string(data.get("reason"),"复核意见",700,True)}


def point_fields(raw: Any) -> dict:
    body=object_of(raw,"点计数记录")
    chosen=option(body.get("decision"),"点计数判读",tuple(SAMPLE_DECISIONS))
    return {"decision":chosen,
            "material":string(body.get("material"),"归类",50,chosen=="counted") if chosen=="counted" else "",
            "note":string(body.get("note"),"局部备注",250)}


def probe_fields(data: dict, dimensions: tuple[int,int]) -> tuple[Point,int]:
    raw=data.get("point",data)
    point=Point.read(raw,"原图像点")
    need(point.inside(*dimensions),"像点在原图外")
    return point,whole(data.get("radius",3),"点读半径",0,40)
