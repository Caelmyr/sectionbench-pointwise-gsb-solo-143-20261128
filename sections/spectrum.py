from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from math import atan2, degrees, hypot
import csv
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter

from .common import need, number, option, whole
from .context import Export, Reading, View, summary_array
from .geometry import Rect
from .models import Selection
from .raster import as_rgba, font, gray, heat


@dataclass(frozen=True)
class Spectrum:
    selection: Selection
    minimum: float
    low: float
    high: float
    peaks: int
    relative: float
    detrend: str

    @classmethod
    def read(cls,args,view):
        selected=Selection.read(args,view.size,min_side=20,budget=524_288)
        low=number(args.get("shortest_period",4),"最短空间周期 px",2,min(selected.region.width,selected.region.height))
        high=number(args.get("longest_period",min(110,max(selected.region.width,selected.region.height))),
                    "最长空间周期 px",low,max(selected.region.width,selected.region.height))
        return cls(selected,number(args.get("minimum",.9),"最低实照覆盖",.55,1),low,high,
                   whole(args.get("peaks",8),"峰数上限",1,32),
                   number(args.get("relative_peak",.15),"相对于首峰强度",.01,1),
                   option(args.get("detrend","plane"),"亮度基线",("plane","median")))


def _frequency(height,width):
    fx=np.fft.fftshift(np.fft.fftfreq(width))
    fy=np.fft.fftshift(np.fft.fftfreq(height))
    return np.meshgrid(fx,fy)


def _filled(source,where,method):
    if method=="median":
        return np.where(where,source-float(np.median(source[where])),0)
    y,x=np.mgrid[:source.shape[0],:source.shape[1]].astype(float)
    x=(x-x.mean())/source.shape[1]
    y=(y-y.mean())/source.shape[0]
    design=np.column_stack((x[where],y[where],np.ones(int(where.sum()))))
    u,v,o=np.linalg.lstsq(design,source[where],rcond=None)[0]
    return np.where(where,source-(u*x+v*y+o),0)


def _magnitudes(array,mask):
    vertical=np.hanning(array.shape[0]); horizontal=np.hanning(array.shape[1]); taper=np.outer(vertical,horizontal)
    window=taper*mask
    spread=abs(np.fft.fftshift(np.fft.fft2(array*window)))
    weights=abs(np.fft.fftshift(np.fft.fft2(window)))
    normal=max(float(window.sum()),1e-12)
    return spread/normal,weights/normal


def _peaks_from_rows(frequencies_x,frequencies_y,magnitudes,window,distance,plan,view):
    bound=(distance>=1/plan.high)&(distance<=1/plan.low)
    symmetrical=(frequencies_x>0)|((frequencies_x==0)&(frequencies_y>0))
    maximum=maximum_filter(magnitudes,size=3,mode="wrap")
    loc=((maximum<=magnitudes+1e-12)&bound&symmetrical)
    rows,cols=np.nonzero(loc)
    if len(rows)==0:
        return [],bound
    strength=magnitudes[rows,cols]
    rank=np.lexsort((cols,rows,-strength))
    prominent=float(strength[rank[0]])
    scaler=view.calibration()
    wave=np.linalg.inv(np.asarray(scaler.transform.matrix)).T if scaler else None
    peaks=[]
    for ranked in rank[:plan.peaks]:
        y,x=int(rows[ranked]),int(cols[ranked])
        height=float(magnitudes[y,x])
        if height<max(prominent*plan.relative,1e-7):
            break
        fx,fy=float(frequencies_x[y,x]),float(frequencies_y[y,x])
        frequency=np.array((fx,fy))
        normal=degrees(atan2(fy,fx))%180
        calibrated=None
        if wave is not None:
            dx,dy=wave@frequency
            calibrated={"period_um":round(1/hypot(dx,dy),7),"normal_degrees":round(degrees(atan2(dy,dx))%180,7)}
        peaks.append({"rank":len(peaks)+1,"frequency":{"x":round(fx,9),"y":round(fy,9)},
                      "normal_deg":round(normal,6),"line_deg":round((normal+90)%180,6),
                      "period_px":round(1/hypot(fx,fy),7),"amplitude":round(height,8),
                      "mask_response":round(float(window[y,x]),8),"spectrum_pixel":{"x":x,"y":y},"physical":calibrated})
    return peaks,bound


def _spectral_view(magnitudes, plan_mask, rows):
    ceiling=float(np.percentile(magnitudes[plan_mask],98.5)) if plan_mask.any() else 0
    floor=max(ceiling*.018,1e-8)
    tone=np.log1p(magnitudes/floor)
    shades=((39,45,68),(47,92,101),(115,146,117),(245,211,134))
    picture=heat(tone,np.ones_like(plan_mask),0,max(float(np.log1p(ceiling/floor)),1e-7),shades).convert("RGBA")
    render=ImageDraw.Draw(picture)
    middle_x,middle_y=picture.width//2,picture.height//2
    render.line((middle_x,0,middle_x,picture.height),fill="#aeb993",width=1)
    render.line((0,middle_y,picture.width,middle_y),fill="#aeb993",width=1)
    for row in rows:
        x,y=row["spectrum_pixel"]["x"],row["spectrum_pixel"]["y"]
        render.ellipse((x-4,y-4,x+4,y+4),outline="#f5eed2",width=1)
        render.text((x+6,y+4),str(row["rank"]),font=font(10),fill="#fff7d0",stroke_width=1,stroke_fill="#394332")
    return picture


def _axis_image(tile, peaks):
    picture=as_rgba(tile.raw,tile.raw_support).convert("RGBA")
    render=ImageDraw.Draw(picture)
    ox,oy=picture.width*.5,picture.height*.5
    half=min(picture.size)*.42
    for row in reversed(peaks[:4]):
        a=np.radians(row["line_deg"])
        d=half*(1-.12*(row["rank"]-1))
        vx,vy=np.cos(a)*d,np.sin(a)*d
        ink=("#eac583","#a6e1c4","#eb9b91","#dabcdf")[row["rank"]-1]
        render.line((ox-vx,oy-vy,ox+vx,oy+vy),fill=ink,width=2)
        render.text((ox+vx,oy+vy),str(row["rank"]),fill=ink,font=font(10),stroke_width=1,stroke_fill="#28362a")
    return picture


def _spectral_csv(peaks):
    stream=StringIO(newline="")
    writer=csv.writer(stream)
    writer.writerow(["rank","signed frequency x px^-1","signed frequency y px^-1","period px","normal degrees",
                     "amplitude","mask amplitude","period um","physical normal degrees"])
    for row in peaks:
        physical=row["physical"] or {}
        writer.writerow([row["rank"],row["frequency"]["x"],row["frequency"]["y"],row["period_px"],row["normal_deg"],
                         row["amplitude"],row["mask_response"],physical.get("period_um"),physical.get("normal_degrees")])
    return Export(stream.getvalue().encode(),"text/csv","spatial-frequencies.csv","各空间频率和实照缺区响应")


def spectrum(view: View,args: dict) -> Reading:
    plan=Spectrum.read(args,view)
    tile=view.plane(plan.selection)
    need(tile.fraction()>=plan.minimum,"有效原照面积小于本次频谱最小比例")
    luma=gray(tile.rgb)
    values=luma[tile.where]
    centered=_filled(luma,tile.where,plan.detrend)
    x,y=_frequency(*tile.shape)
    magnitudes,mask=_magnitudes(centered,tile.where)
    rows,selected=_peaks_from_rows(x,y,magnitudes,mask,np.hypot(x,y),plan,view)
    report={"scope":tile.region.serial(),"coverage":round(tile.fraction(),7),"detrend":plan.detrend,
            "mask_luma":summary_array(values),"accepted_periods_px":[plan.low,plan.high],"peaks":rows,
            "observed":tile.available,"eligible_bins":int(selected.sum()),"axes":{"positive_y":"image down","angles":"axial"}}
    return Reading(report,{"image":Export.image(_spectral_view(magnitudes,selected,rows),"spatial-spectrum.png","有效采样窗频率图"),
                           "source":Export.image(_axis_image(tile,rows),"spatial-axes.png","原像空间纹理方向"),
                           "table":_spectral_csv(rows)})
