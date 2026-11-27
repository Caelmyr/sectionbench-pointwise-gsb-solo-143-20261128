from __future__ import annotations

from dataclasses import dataclass
from math import atan2, ceil, cos, degrees, floor, hypot, radians, sin
from typing import Any
import numpy as np
from PIL import Image, ImageDraw

from .common import list_of, need, number, object_of, whole


@dataclass(frozen=True)
class Point:
    x: float
    y: float

    @classmethod
    def read(cls, value: Any, name: str = "点") -> Point:
        if isinstance(value, (list, tuple)):
            pair = list_of(value, name, 2, 2)
            return cls(number(pair[0], name+"横坐标"), number(pair[1], name+"纵坐标"))
        record = object_of(value, name)
        return cls(number(record.get("x"), name+"横坐标"), number(record.get("y"), name+"纵坐标"))

    def tuple(self) -> tuple[float, float]:
        return self.x, self.y

    def serial(self) -> dict:
        return {"x":self.x, "y":self.y}

    def move(self, x: float, y: float) -> Point:
        return Point(self.x+x,self.y+y)

    def distance(self, other: Point) -> float:
        return hypot(self.x-other.x,self.y-other.y)

    def latitude(self, other: Point) -> float:
        return degrees(atan2(other.y-self.y,other.x-self.x)) % 360

    def inside(self, width: int, height: int, border: bool = False) -> bool:
        if border:
            return 0 <= self.x <= width and 0 <= self.y <= height
        return 0 <= self.x < width and 0 <= self.y < height


@dataclass(frozen=True)
class Rect:
    left: int
    top: int
    right: int
    bottom: int

    @classmethod
    def read(cls, value: Any, size: tuple[int,int], name: str = "样框",
             minimum: int = 1, budget: int = 5_000_000) -> Rect:
        width,height=size
        if value is None:
            result=cls(0,0,width,height)
        elif isinstance(value,(list,tuple)):
            pair=list_of(value,name,4,4)
            limits=(width,height,width,height)
            result=cls(*(whole(p,name,0,cap) for p,cap in zip(pair,limits)))
        else:
            rec=object_of(value,name)
            result=cls(whole(rec.get("left"),name+"左",0,width),
                       whole(rec.get("top"),name+"上",0,height),
                       whole(rec.get("right"),name+"右",0,width),
                       whole(rec.get("bottom"),name+"下",0,height))
        need(result.width >= minimum and result.height >= minimum, f"{name}为空或太小")
        need(result.area <= budget, f"{name}超出处理像素预算")
        return result

    @property
    def width(self) -> int:
        return self.right-self.left

    @property
    def height(self) -> int:
        return self.bottom-self.top

    @property
    def area(self) -> int:
        return self.width*self.height

    def tuple(self) -> tuple[int,int,int,int]:
        return self.left,self.top,self.right,self.bottom

    def serial(self) -> dict:
        return {"left":self.left,"top":self.top,"right":self.right,"bottom":self.bottom}

    def contains(self, point: Point) -> bool:
        return self.left <= point.x < self.right and self.top <= point.y < self.bottom

    def local(self, point: Point) -> Point:
        return point.move(-self.left,-self.top)

    def extent(self, other: Rect) -> Rect | None:
        clip=Rect(max(self.left,other.left),max(self.top,other.top),
                  min(self.right,other.right),min(self.bottom,other.bottom))
        return clip if clip.width>0 and clip.height>0 else None

    def partition(self, rows: int, cols: int) -> list[tuple[int,int,Rect]]:
        vertical=np.linspace(self.top,self.bottom,rows+1).round().astype(int)
        horizontal=np.linspace(self.left,self.right,cols+1).round().astype(int)
        return [(r,c,Rect(int(horizontal[c]),int(vertical[r]),int(horizontal[c+1]),int(vertical[r+1])))
                for r in range(rows) for c in range(cols)]

    def centers(self) -> tuple[np.ndarray,np.ndarray]:
        ys,xs=np.mgrid[self.top:self.bottom,self.left:self.right]
        return xs.astype(float),ys.astype(float)


def checked_points(raw: Any, name: str, size: tuple[int,int], low: int, high: int) -> list[Point]:
    points=[Point.read(x,name) for x in list_of(raw,name,low,high)]
    need(all(point.inside(*size) for point in points),f"{name}有位置在照片外")
    return points


@dataclass(frozen=True)
class Path:
    points: tuple[Point,...]

    @classmethod
    def read(cls, value: Any, size: tuple[int,int], name: str = "测线", low: int = 2, high: int = 128) -> Path:
        pts=checked_points(value,name,size,low,high)
        need(all(a.distance(b)>1e-8 for a,b in zip(pts,pts[1:])),f"{name}有相邻重复点")
        return cls(tuple(pts))

    def serial(self) -> list:
        return [p.serial() for p in self.points]

    def lengths(self) -> np.ndarray:
        pts=np.array([p.tuple() for p in self.points])
        return np.linalg.norm(np.diff(pts,axis=0),axis=1)

    def bounds(self) -> Rect:
        xs=[p.x for p in self.points]
        ys=[p.y for p in self.points]
        return Rect(floor(min(xs)),floor(min(ys)),ceil(max(xs))+1,ceil(max(ys))+1)

    def sample(self, step: float, max_points: int = 4000):
        lengths=self.lengths()
        cumulative=np.r_[0,np.cumsum(lengths)]
        total=float(cumulative[-1])
        count=max(2,ceil(total/step)+1)
        need(count<=max_points,"测线落点过密，须增大步距")
        at=np.linspace(0,total,count)
        positions=np.array([p.tuple() for p in self.points])
        return at,np.interp(at,cumulative,positions[:,0]),np.interp(at,cumulative,positions[:,1])

    def polygon_area(self) -> float:
        pts=np.array([p.tuple() for p in self.points])
        paired=np.roll(pts,-1,axis=0)
        return abs(float(np.sum(pts[:,0]*paired[:,1]-pts[:,1]*paired[:,0])))/2

    def mask(self, bounds: Rect) -> np.ndarray:
        tile=Image.new("1",(bounds.width,bounds.height))
        ImageDraw.Draw(tile).polygon([bounds.local(p).tuple() for p in self.points],fill=1)
        return np.asarray(tile,dtype=bool)


@dataclass(frozen=True)
class Transform:
    matrix: tuple[tuple[float,float],tuple[float,float]]
    translation: Point

    @classmethod
    def read(cls, raw: Any) -> Transform:
        value=object_of(raw,"坐标变换")
        source=list_of(value.get("matrix"),"变换矩阵",2,2)
        matrix=tuple(tuple(number(q,"变换系数",-10000,10000) for q in list_of(row,"行",2,2))
                     for row in source)
        trans=Point.read(value.get("translation"),"偏移")
        result=cls(matrix,trans)
        need(abs(result.determinant())>1e-9,"坐标变换不可逆")
        return result

    @classmethod
    def from_numpy(cls, mat: np.ndarray, offset: np.ndarray) -> Transform:
        return cls(tuple(tuple(float(item) for item in row) for row in mat),
                   Point(float(offset[0]),float(offset[1])))

    def determinant(self) -> float:
        a,b=self.matrix
        return a[0]*b[1]-a[1]*b[0]

    def apply(self, xs: Any, ys: Any) -> tuple:
        a,b=self.matrix
        return a[0]*xs+a[1]*ys+self.translation.x,b[0]*xs+b[1]*ys+self.translation.y

    def point(self, point: Point) -> Point:
        return Point(*self.apply(*point.tuple()))

    def invert(self) -> Transform:
        inverse=np.linalg.inv(np.asarray(self.matrix))
        return Transform.from_numpy(inverse,-inverse @ np.asarray(self.translation.tuple()))

    def serial(self) -> dict:
        return {"matrix":[list(row) for row in self.matrix],"translation":self.translation.serial(),
                "determinant":round(self.determinant(),9)}


def unit_vector(deg: float) -> tuple[float,float]:
    angle=radians(deg)
    return cos(angle),sin(angle)


def fit_affine(before: list[Point], after: list[Point], mode: str) -> tuple[Transform,list[float]]:
    need(len(before)==len(after) and len(before)>=1,"两个视野的对应点数量不一致")
    one=np.array([p.tuple() for p in before])
    two=np.array([p.tuple() for p in after])
    if mode=="translation":
        matrix=np.eye(2)
        translation=(two-one).mean(axis=0)
    elif mode=="similarity":
        need(len(one)>=2 and float(np.var(one,axis=0).sum())>1e-8,"相似对齐需至少两个不同的点")
        x,y=one.T
        design=np.column_stack((x,-y,np.ones(len(x)),np.zeros(len(x))))
        alternate=np.column_stack((y,x,np.zeros(len(x)),np.ones(len(x))))
        least=np.linalg.lstsq(np.vstack((design,alternate)),np.r_[two[:,0],two[:,1]],rcond=None)[0]
        a,b,tx,ty=least
        matrix=np.array([[a,-b],[b,a]])
        translation=np.array([tx,ty])
    else:
        need(len(one)>=3,"仿射对齐需至少三个不共线点")
        design=np.column_stack((one,np.ones(len(one))))
        need(np.linalg.matrix_rank(design)>=3,"基准位置点共线")
        coeff=np.linalg.lstsq(design,two,rcond=None)[0]
        matrix,translation=coeff[:2].T,coeff[2]
    fitted=Transform.from_numpy(matrix,translation)
    need(abs(fitted.determinant())>1e-8,"配准解不能转回双向坐标")
    error=np.linalg.norm(one@matrix.T+translation-two,axis=1)
    return fitted,[float(v) for v in error]


def project_lengths(transform: Transform, path: Path) -> list[float]:
    placed=[transform.point(p) for p in path.points]
    return [a.distance(b) for a,b in zip(placed,placed[1:])]


def arc_distance(a: float, b: float, period: float = 180) -> float:
    return abs((a-b+period/2)%period-period/2)


def axial_summary(values: np.ndarray, weights: np.ndarray, harmonics: int = 2) -> dict:
    if float(weights.sum())<=0:
        return {"mean":None,"coherence":0.0,"observations":int(len(values))}
    angles=np.radians(values)*harmonics
    phasor=np.sum(np.exp(1j*angles)*weights)/weights.sum()
    return {"mean":float(np.degrees(np.angle(phasor))/harmonics%(360/harmonics)),
            "coherence":float(abs(phasor)),"observations":int(len(values))}
