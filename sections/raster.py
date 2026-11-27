from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Literal
import warnings
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError
from scipy.ndimage import map_coordinates

from .common import Problem, need
from .geometry import Point, Rect, Transform


SUPPORTED=("PNG","JPEG","TIFF","BMP","WEBP")
MAX_BYTES=28*1024*1024
MAX_PIXEL_COUNT=20_000_000
Image.MAX_IMAGE_PIXELS=MAX_PIXEL_COUNT*2


@dataclass(frozen=True)
class Scan:
    original: bytes
    normalized: bytes
    filename: str
    width: int
    height: int
    mode: str
    format: str
    frame: int
    original_frames: int
    dpi: tuple[float,float] | None

    def metadata(self) -> dict:
        return {"filename":self.filename, "width":self.width, "height":self.height,
                "mode":self.mode,"format":self.format,"frame":self.frame,
                "original_frames":self.original_frames,"dpi":self.dpi}


def encode_png(image: Image.Image) -> bytes:
    result=BytesIO()
    image.save(result, format="PNG", compress_level=4)
    return result.getvalue()


def encode_preview(image: Image.Image, cap: int = 1200) -> bytes:
    limited=image.copy()
    limited.thumbnail((cap,cap), Image.Resampling.LANCZOS)
    return encode_png(limited)


def open_png(value: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(value)) as image:
            image.load()
            return image.copy()
    except (UnidentifiedImageError,OSError,ValueError):
        raise Problem("留存的标准图像不能读取", 409, "bad_asset") from None


def decode(raw: bytes, filename: str, frame: int = 0) -> Scan:
    need(0<len(raw)<=MAX_BYTES,"图像文件超出 28 MiB 或为空",status=413,code="upload_size")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error",Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw)) as source:
                fmt=source.format or ""
                need(fmt in SUPPORTED,"仅支持 PNG、JPEG、TIFF、BMP 和静态 WebP")
                frames=int(getattr(source,"n_frames",1))
                need(0<=frame<frames and (frames==1 or fmt=="TIFF"),"页号超出范围或为动态图片")
                source.seek(frame)
                width,height=source.size
                need(16<=width<=9000 and 16<=height<=9000 and width*height<=MAX_PIXEL_COUNT,
                     "图像尺寸不在 16×16 至政策上限内")
                resolution=source.info.get("dpi")
                dpi=None
                if isinstance(resolution,tuple) and len(resolution)==2 and all(1<float(n)<100000 for n in resolution):
                    dpi=tuple(round(float(q),6) for q in resolution)
                fixed=ImageOps.exif_transpose(source)
                alpha="A" in fixed.getbands() or "transparency" in fixed.info
                outcome=fixed.convert("RGBA" if alpha else "RGB")
                return Scan(raw,encode_png(outcome),filename,outcome.width,outcome.height,
                            outcome.mode,fmt,frame,frames,dpi)
    except Problem:
        raise
    except (UnidentifiedImageError,OSError,ValueError,EOFError,Image.DecompressionBombError,Image.DecompressionBombWarning):
        raise Problem("无法解码这张显微照片") from None


def arrays(image: Image.Image) -> tuple[np.ndarray,np.ndarray]:
    pixels=np.asarray(image.convert("RGBA"),dtype=np.uint8)
    return pixels[:,:,:3],pixels[:,:,3]>=128


def gray(rgb: np.ndarray) -> np.ndarray:
    value=rgb.astype(np.float32,copy=False)
    return (value[...,0]*.2126+value[...,1]*.7152+value[...,2]*.0722)/255


def gamma_to_linear(rgb: np.ndarray) -> np.ndarray:
    srgb=rgb.astype(np.float64,copy=False)/255
    return np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4)


def color_lab(rgb: np.ndarray) -> np.ndarray:
    linear=gamma_to_linear(rgb)
    coefficient=np.array([[.4124564,.3575761,.1804375],
                          [.2126729,.7151522,.0721750],
                          [.0193339,.1191920,.9503041]])
    xyz=linear@coefficient.T/np.array([.95047,1,1.08883])
    pivot=np.where(xyz>(6/29)**3,np.cbrt(xyz),xyz*(841/108)+4/29)
    return np.stack((116*pivot[...,1]-16,500*(pivot[...,0]-pivot[...,1]),
                     200*(pivot[...,1]-pivot[...,2])),axis=-1)


def support_points(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray, *, order: int = 1) -> np.ndarray:
    coords=np.stack((ys,xs))
    interp=map_coordinates(mask.astype(np.float32),coords,order=order,mode="constant",cval=0,prefilter=False)
    return interp>.9999


def read_pixels(rgb: np.ndarray, bounds: np.ndarray, xs: np.ndarray, ys: np.ndarray,
                *, order: int = 1) -> tuple[np.ndarray,np.ndarray]:
    coords=np.stack((ys,xs))
    support=support_points(bounds,xs,ys,order=order)
    data=np.stack([map_coordinates(rgb[...,k].astype(np.float32),coords,order=order,
                                   mode="constant",cval=0,prefilter=False)
                   for k in range(3)],axis=-1)
    return data,support


def aligned_tile(other: Image.Image, other_mask: np.ndarray, region: Rect, transform: Transform):
    x,y=region.centers()
    rx,ry=transform.apply(x,y)
    rgb,_=arrays(other)
    pix,support=read_pixels(rgb,other_mask,rx,ry)
    return pix,support,(rx,ry)


def as_rgba(rgb: np.ndarray, support: np.ndarray) -> Image.Image:
    shown=np.clip(np.rint(rgb),0,255).astype(np.uint8)
    alpha=np.where(support,255,0).astype(np.uint8)
    return Image.fromarray(np.dstack((shown,alpha)))


def masked_preview(image: Image.Image, visible: np.ndarray, color: tuple[int,int,int] = (219,183,74)) -> Image.Image:
    memory=np.asarray(image.convert("RGB"),dtype=np.float32).copy()
    faded=memory*.36+np.asarray(color)*.64
    memory[~visible]=faded[~visible]
    return Image.fromarray(np.clip(np.rint(memory),0,255).astype(np.uint8))


def heat(values: np.ndarray, visible: np.ndarray, low: float, high: float,
         stops: tuple[tuple[int,int,int],...]) -> Image.Image:
    fraction=np.clip((values-low)/max(high-low,1e-8),0,1)
    pos=np.linspace(0,1,len(stops))
    rgb=np.stack([np.interp(fraction,pos,[stop[c] for stop in stops]) for c in range(3)],axis=-1)
    return as_rgba(rgb,visible)


def field_color(value: Any, fallback: str = "#485c52") -> tuple[int,int,int]:
    try:
        return ImageColor.getcolor(str(value or fallback),"RGB")
    except (ValueError,TypeError):
        raise Problem("无法读取标记颜色") from None


def font(size: int = 15):
    choices=("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
             "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf")
    for file in choices:
        if Path(file).is_file():
            return ImageFont.truetype(file,size)
    return ImageFont.load_default()


def compose(white: tuple[int,int,int], source: Image.Image) -> Image.Image:
    photo=source.convert("RGBA")
    output=Image.new("RGB",photo.size,white)
    output.paste(photo,mask=photo.getchannel("A"))
    return output


def card_strip(title: str, photo: Image.Image, rows: list[str], width: int = 620) -> Image.Image:
    pane=compose((242,240,230),photo)
    pane.thumbnail((width-36,520),Image.Resampling.LANCZOS)
    f=font(17)
    base=Image.new("RGB",(width,pane.height+80+25*len(rows)),(246,244,235))
    draw=ImageDraw.Draw(base)
    draw.text((18,17),title,fill=(45,58,53),font=font(22))
    origin=(int((width-pane.width)/2),58)
    base.paste(pane,origin)
    y=origin[1]+pane.height+14
    for row in rows:
        draw.text((18,y),row,fill=(52,67,60),font=f)
        y+=25
    return base


def crop(image: Image.Image, region: Rect) -> Image.Image:
    return image.crop(region.tuple())


def ruler_line(draw: ImageDraw.ImageDraw, one: Point, two: Point, label: str):
    draw.line((one.tuple(),two.tuple()),fill=(247,199,79),width=3)
    for p in (one,two):
        draw.ellipse((p.x-4,p.y-4,p.x+4,p.y+4),fill=(43,67,59),outline=(220,201,107),width=2)
    draw.text(((one.x+two.x)/2+8,(one.y+two.y)/2+8),label,fill=(238,203,100),stroke_width=1,
              stroke_fill=(58,51,40),font=font())
