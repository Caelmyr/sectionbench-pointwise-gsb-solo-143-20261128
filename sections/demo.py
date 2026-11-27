from __future__ import annotations

from math import cos, pi, sin
from random import Random
from typing import Iterable
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from .common import Page
from .raster import encode_png, font
from .workspace import Workspace


WIDTH, HEIGHT=864,570
ANGLES=(0,18,36,54,72)
GRAINS=((160,140,127,102,22),(418,138,107,109,47),(682,145,123,97,9),
        (216,405,141,103,64),(480,400,104,88,31),(722,424,92,99,77))
COLORS=((218,197,154),(112,127,109),(179,131,117),(144,165,152),(193,158,113),(151,119,112))
POLAR=((249,189,98),(105,117,200),(172,206,140),(192,144,165),(130,203,207),(233,125,78))


def _polygon(center,ordinal):
    x,y,a,b,turn=center
    local=Random(335+ordinal)
    coords=[]
    for i in range(11):
        radians=(i/11)*2*pi
        f=local.uniform(.83,1.08)
        center_x=f*a*cos(radians)
        center_y=f*b*sin(radians)
        q=turn*pi/180
        coords.append((x+cos(q)*center_x-sin(q)*center_y,y+sin(q)*center_x+cos(q)*center_y))
    return coords


def _image(tone: str,angle: float, missing: bool) -> Image.Image:
    seed=np.random.default_rng(619)
    y,x=np.mgrid[:HEIGHT,:WIDTH]
    finer=seed.normal(0,5,(HEIGHT,WIDTH))+gaussian_filter(seed.normal(0,12,(HEIGHT,WIDTH)),1.5)
    fine_sheet=gaussian_filter(seed.uniform(0,1,(HEIGHT,WIDTH)),5)-.5
    rgb=np.zeros((HEIGHT,WIDTH,3),dtype=np.float32)
    background=(67,84,72) if tone=="ppl" else (31,33,46)
    for j,value in enumerate(background):
        rgb[...,j]=value+finer*.7+fine_sheet*70
    for i,(item,color,nature) in enumerate(zip(GRAINS,COLORS,POLAR)):
        pane=Image.new("1",(WIDTH,HEIGHT))
        pen=ImageDraw.Draw(pane)
        pen.polygon(_polygon(item,i),fill=1)
        field=np.asarray(pane,dtype=bool)
        border=(_smooth_mask(field,2)<.94)&field
        theta=item[4]*pi/180
        ribs=(x*cos(theta)+y*sin(theta))/7
        repeat=np.sin(ribs)+.5*np.sin(ribs*.59+i)
        radii=np.hypot((x-item[0])/item[2],(y-item[1])/item[3])
        zonation=np.sin(radii*22+i)*.6
        section=repeat*6+zonation*5+finer*1.4
        if tone=="xpl":
            phase=(angle-item[4])*pi/180
            intensity=.13+.84*(sin(2*phase))**2
            base=np.array(nature)*intensity
        else:
            base=np.array(color)
        for j,value in enumerate(base):
            pixels=rgb[...,j]
            pixels[field]=(value+section[field])*.985
            pixels[border]*=.60
    pore=Image.new("1",(WIDTH,HEIGHT))
    pen=ImageDraw.Draw(pore)
    for x0,y0,w,h in ((90,277,31,20),(311,296,37,29),(550,280,46,17),(758,266,25,29),(661,523,39,16)):
        pen.ellipse((x0,y0,x0+w,y0+h),fill=1)
    hole=np.asarray(pore,dtype=bool)
    rgb[hole]=np.array((19,27,38))+finer[hole,None]*.25
    alpha=np.full((HEIGHT,WIDTH),255,dtype=np.uint8)
    if missing:
        alpha[125:215,590:674]=0
        alpha[410:485,206:225]=0
        alpha[415:490,749:864]=0
    outcome=Image.fromarray(np.dstack((np.clip(np.rint(rgb),0,255).astype(np.uint8),alpha)))
    draw=ImageDraw.Draw(outcome)
    for axis in ((24,24),(818,36),(33,505),(820,527)):
        a,b=axis
        draw.line((a-6,b,a+6,b),fill="#c8d8b2",width=1)
        draw.line((a,b-6,a,b+6),fill="#c8d8b2",width=1)
    draw.rectangle((31,526,251,552),fill="#2f4335")
    draw.line((47,541,154,541),fill="#d9e0a6",width=2)
    for x0 in (47,154):
        draw.line((x0,536,x0,546),fill="#d9e0a6",width=2)
    draw.text((167,532),"200 um",font=font(14),fill="#d9e0a6")
    return outcome


def _smooth_mask(values: np.ndarray,radius: float):
    return gaussian_filter(values.astype(np.float32),radius)


def source_items() -> Iterable[tuple[dict,bytes]]:
    yield {"title":"合成 · A1 透光原照","lighting":"ppl","angle":0,"field":"A1","objective":10,
           "note":"程序绘制的教学练习素材，不是实测岩石"},encode_png(_image("ppl",0,False))
    for angle in ANGLES:
        yield {"title":f"合成 · A1 正偏 {angle}°","lighting":"xpl","angle":angle,"field":"A1","objective":10,
               "note":"程序绘制的教学练习素材；最后角度含人为缺区"},encode_png(_image("xpl",angle,angle==ANGLES[-1]))


def seed(space: Workspace) -> dict:
    old=space.db.slides("SYN-SECTION-1",Page(0,10))
    already=next((item for item in old["rows"] if item["inventory"]=="SYN-SECTION-1"),None)
    if already:
        return space.slide_detail(already["id"])
    slide=space.slide_create({"inventory":"SYN-SECTION-1","title":"合成训练：细砂岩薄片",
                         "material":"合成练习样","description":"真实可操作的显微岩片合成训练，不作为实际观测","thickness":32})
    for spec,asset in source_items():
        scan=space.upload(slide["id"],asset,f"synthetic-{spec['lighting']}-{spec['angle']}.png",spec,0)
        space.setting(scan["id"],"scale",{"data":{"kind":"bar","points":[[47,541],[154,541]],"length":200}})
    return space.slide_detail(slide["id"])
