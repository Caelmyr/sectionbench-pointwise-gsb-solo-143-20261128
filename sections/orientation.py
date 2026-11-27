from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from math import pi
import csv
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from .common import need, number, option, whole
from .context import Export, Reading, View, summary_array
from .geometry import Rect, axial_summary
from .illumination import covered_filter
from .models import Selection
from .raster import as_rgba, font, gray


@dataclass(frozen=True)
class Fabric:
    scope: Selection
    sigma: float
    average: float
    coherence: float
    strength: float
    cells: int
    mode: str

    @classmethod
    def read(cls,args,view):
        return cls(Selection.read(args,view.size,min_side=13,budget=1_600_000),
                   number(args.get("sigma",1.3),"导数尺度",.4,9),
                   number(args.get("average",3.2),"结构汇总半径",.8,30),
                   number(args.get("coherence",.28),"方向可信限",0,.99),
                   number(args.get("strength",.0035),"纹理显著限",.0001,.2),
                   whole(args.get("cells",5),"分方格数",2,16),
                   option(args.get("mode","tangent"),"读线或法向",("tangent","normal")))


def _gradient(grayline: np.ndarray, visible: np.ndarray, plan: Fabric) -> tuple:
    spread,available=covered_filter(grayline,visible,plan.sigma)
    dx=gaussian_filter(spread,plan.sigma,order=(0,1),mode="nearest")
    dy=gaussian_filter(spread,plan.sigma,order=(1,0),mode="nearest")
    weighted=visible&(available>.94)
    xx,support=covered_filter(dx**2,weighted,plan.average)
    yy,_=covered_filter(dy**2,weighted,plan.average)
    xy,_=covered_filter(dx*dy,weighted,plan.average)
    power=np.sqrt(np.maximum(xx+yy,0))
    difference=np.hypot(xx-yy,2*xy)
    clarity=difference/np.maximum(xx+yy,1e-10)
    turning=np.degrees(np.arctan2(2*xy,xx-yy))/2
    orientation=(turning+(90 if plan.mode=="tangent" else 0))%180
    measured=(support>.78)&weighted&(power>=plan.strength)&(clarity>=plan.coherence)
    return orientation,clarity,power,measured


def _sectors(angles, intensity, count: int = 18):
    edges=np.linspace(0,180,count+1)
    hist,_=np.histogram(angles,bins=edges,weights=intensity)
    total=max(float(hist.sum()),1e-12)
    return [{"start":float(a),"stop":float(b),"share":round(float(q/total),6)}
            for a,b,q in zip(edges,edges[1:],hist)]


def _map(tile, angle, coherence, accepted) -> Image.Image:
    hue=np.radians(angle)*2
    base=tile.raw.astype(np.float32)
    paints=np.stack((136+77*np.cos(hue),143+61*np.cos(hue-2.1),151+69*np.cos(hue+1.85)),axis=-1)
    opacity=(.19+.65*coherence)[...,None]
    rgb=np.where(accepted[...,None],paints*opacity+base*(1-opacity),base*.55)
    return as_rgba(rgb,tile.raw_support)


def _rose(hist: list[dict]) -> Image.Image:
    page=Image.new("RGB",(520,440),(37,48,43))
    draw=ImageDraw.Draw(page)
    origin=(260,230)
    needle=156
    for radius in (42,84,126,168):
        draw.ellipse((origin[0]-radius,origin[1]-radius,origin[0]+radius,origin[1]+radius),outline="#5b7163")
    for text,location in (("0°",(442,219)),("90°",(245,49)),("180°",(51,219)),("270°",(245,405))):
        draw.text(location,text,font=font(14),fill="#d7ddad")
    draw.text((25,18),"AXIAL ORIENTATION / FIXED ORIGINAL IMAGE COORDINATES",font=font(14),fill="#c5d2b7")
    max_share=max(max(x["share"] for x in hist),.0001)
    for row in hist:
        reach=needle*row["share"]/max_share
        if reach<1:
            continue
        for turn in (0,180):
            start=row["start"]+turn
            stop=row["stop"]+turn
            b=(origin[0]-reach,origin[1]-reach,origin[0]+reach,origin[1]+reach)
            draw.pieslice(b,start,stop,fill="#a2bf8c",outline="#283d32",width=1)
    return page


def _orientation_table(data):
    stream=StringIO(newline="")
    writer=csv.writer(stream)
    writer.writerow(["number","original left","original top","observations","mean degrees","coherence","strength mean"])
    for row in data:
        width=row["source"]
        writer.writerow([row["cell"],width["left"],width["top"],row["observations"],row["mean"],
                         row["coherence"],row["strength"]])
    return Export(stream.getvalue().encode(),"text/csv","fabric-cells.csv","各格轴向与真实原像")


def field(view: View, args: dict) -> Reading:
    plan=Fabric.read(args,view)
    tile=view.plane(plan.scope)
    direction,clarity,power,support=_gradient(gray(tile.rgb),tile.where,plan)
    cells=[]
    for i,j,area in tile.region.partition(plan.cells,plan.cells):
        local=np.s_[area.top-tile.region.top:area.bottom-tile.region.top,area.left-tile.region.left:area.right-tile.region.left]
        inside=support[local]
        found=axial_summary(direction[local][inside],clarity[local][inside]*power[local][inside])
        data=power[local][inside]
        found.update(cell=f"{chr(65+i)}{j+1}",source=area.serial(),strength=float(data.mean()) if len(data) else None)
        cells.append(found)
    histogram=_sectors(direction[support],clarity[support]*power[support])
    report={"scope":tile.region.serial(),"axis_mode":plan.mode,"sectors":histogram,
            "observed":int(support.sum()),"actual_coverage":round(tile.fraction(),6),
            "overall":axial_summary(direction[support],clarity[support]*power[support]),
            "signal":summary_array(power[support]),"cells":cells}
    image=_map(tile,direction,clarity,support)
    return Reading(report,{"image":Export.image(image,"fabric.png","原图轴向着色"),
                           "rose":Export.image(_rose(histogram),"fabric-rose.png","圆形方向分布"),
                           "table":_orientation_table(cells)})


def length_classes(view: View, args: dict) -> Reading:
    kind=option(args.get("material","mineral"),"标注种类",("mineral","void","rim","opaque","control"))
    region=Selection.read(args,view.size,budget=1_200_000)
    tile=view.plane(region)
    source=[]
    conversion=view.calibration()
    for item,mark in view.shape_marks(region.omitted):
        if mark.material!=kind or region.region.extent(mark.rect) is None:
            continue
        mask=mark.mask(region.region)&tile.where
        rows,columns=np.nonzero(mask)
        if len(rows)<3:
            continue
        coordinates=np.stack((columns+tile.region.left,rows+tile.region.top))
        use_real=conversion is not None
        if use_real:
            x,y=conversion.transform.apply(*coordinates)
            coordinates=np.stack((x,y))
        covariance=np.cov(coordinates,ddof=0)
        eig,directions=np.linalg.eigh(covariance)
        axis=directions[:,1]
        width,length=4*np.sqrt(np.maximum(eig,0))
        source.append({"id":item["id"],"label":item["label"],"source":mark.rect.serial(),
                      "pixels":len(rows),"major":float(length),"minor":float(width),
                      "direction":float(np.degrees(np.arctan2(axis[1],axis[0]))%180)})
    unit="um" if conversion else "px"
    weights=np.array([row["major"] for row in source])
    angles=np.array([row["direction"] for row in source])
    overall=axial_summary(angles,weights)
    histogram=_sectors(angles,weights)
    return Reading({"unit":unit,"reading":kind,"samples":source,"major_lengths":summary_array(weights),
                    "direction":overall,"sectors":histogram},
                   {"image":Export.image(_rose(histogram),"marked-rose.png","按标注面积读取的实体方向"),
                    "source":Export.image(view.image_with_marks().crop(tile.region.tuple()),"marked-grains.png","参与的原像标注")})
