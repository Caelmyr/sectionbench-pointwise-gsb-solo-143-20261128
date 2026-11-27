from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable
import numpy as np

from . import aberration, archive, boundaries, chromatics, counting, illumination, mapping, modal_regions
from . import montage, morphometry, orientation, particles, polar, preparation, profiles, radial, registration, resolution, spectrum
from .common import Asset, Page, Problem, Revision, digest, key, list_of, need, object_of, option, string
from .context import Reading, View, sample_point
from .geometry import Point, Rect
from .models import Calibration, Exposure, RegionMark, point_fields, probe_fields, review_fields, scan_fields, slide_fields
from .raster import decode, encode_png
from .store import Store


@dataclass(frozen=True)
class Tool:
    label: str
    category: str
    description: str
    method: Callable
    input_kind: str = "single"
    probe: bool = False

    def serial(self) -> dict:
        return {"label":self.label,"category":self.category,"help":self.description,
                "input":self.input_kind,"probe":self.probe}


TOOLS={
 "illumination":Tool("分格照明质检","原照","分开读实底、黑亮端与局部对比",illumination.check),
 "histogram":Tool("灰度直方窗","原照","原照掩图内分箱计亮度或通道",illumination.histogram),
 "flat":Tool("视野平场","原照","用实拍底纹估照明，保留不足区",illumination.flatten),
 "focus":Tool("焦平面质检","原照","按视野实拍纹理估计局部清晰度",resolution.focus),
 "fringe":Tool("通道色边校验","原照","同张原照的通道纹理局部位移",aberration.fringe),
 "reticle":Tool("刻珠网板校验","原照","从已知刻珠对应位置读取实拍残差",preparation.reticle),
 "focus-sweep":Tool("焦高试片比对","比对","依原照支持与纹理对照各焦高",resolution.focus_sweep,"frames"),
 "palette":Tool("原图区颜色","色相","同一读图区的Lab统计和主色",chromatics.color_area),
 "references":Tool("显微色样参比","色相","比较用户画的多个实物色块和标准RGB",chromatics.color_references),
 "interference":Tool("干涉色参照","色相","在同相机偏光色样上比较可选迟滞范围",chromatics.interference),
 "profile":Tool("测线强度","线测","量沿视野路径的像素、实尺和强度",profiles.measure),
 "intercepts":Tool("点线交切","线测","采样中断反查实际标注边界",profiles.intersections),
 "grain":Tool("颗粒分群轴向","颗粒","按原图分群计算面积、主轴和原像位置",particles.grain),
 "porosity":Tool("孔隙带统计","颗粒","以原图或标注统计实底上有证孔隙",particles.porosity),
 "rim-survey":Tool("矿物边缘观测","颗粒","比较标注颗粒的实拍边缘、中心和外侧",boundaries.rim_survey),
 "contact":Tool("颗粒接触夹角","线测","量穿过中心点的实拍接触角和左右信息",boundaries.contact),
 "radial":Tool("辐射测线","线测","从中心向外读取角度和半径上的亮度变化",radial.radial),
 "fabric":Tool("片理方向图","颗粒","按实拍局部纹理和可信度测方向",orientation.field),
 "marked-axis":Tool("已画颗粒轴向","颗粒","从原像覆盖面积得标注颗粒方向",orientation.length_classes),
 "count":Tool("岩相点计数","颗粒","原图支持的系统或分层取样，保留人工分类",counting.grid),
 "modal":Tool("岩相组分网格","颗粒","从已有原照标注量分布、接触和未测区",modal_regions.modal),
 "modal-transect":Tool("组分横截带","颗粒","沿一个方向检查组分变化和无证区",modal_regions.transect),
 "morphometry":Tool("原照颗粒形状","颗粒","核对实拍边界和包络尺寸",morphometry.morphometry),
 "size-classes":Tool("完整颗粒级配","颗粒","按可测实拍颗粒的等效直径计级配",morphometry.size_classes),
 "spatial-spectrum":Tool("空间纹理谱","颗粒","实拍窗口频率纹理、方向与遮挡响应",spectrum.spectrum),
 "alignment":Tool("同场刻痕配准","比对","用原照对应点拟合、比色及像点回查",registration.compare,"pair",True),
 "scratch-shift":Tool("同场刻痕平移","比对","两组原像点按逐轴容差与平移范围定一个平移，回查复扫落点",registration.scratch_shift,"pair",True),
 "light-difference":Tool("复扫亮度对照","比对","手填原像位移，分别统计可共同读到的亮度",registration.direct_compare,"pair",True),
 "extinction":Tool("转台消光曲线","比对","同一岩粒在多个实拍转台角的亮度和消光角",polar.extinction,"frames",True),
 "polar-contrast":Tool("偏光转台叠图","比对","读转台多角的局部动态强度",polar.stage_composite,"frames"),
 "mosaic":Tool("显微多场拼览","输出","布局、实照覆盖、重叠和回查",mapping.mosaic,"photos",True),
 "board":Tool("实尺复核拼页","输出","复核板原照出处，PNG及带量尺PDF",montage.board,"panes",True),
 "crop":Tool("原照裁片","输出","输出裁片、带实尺，保留原像坐标回查",preparation.crop,"single",True),
}


class Workspace:
    def __init__(self, store: Store):
        self.db=store

    def view(self, scan: str) -> View:
        return View.current(self.db,self.db.open_view(scan))

    def views(self, ids: list[str]) -> dict[str,View]:
        return {state[0]["id"]:View.current(self.db,state) for state in self.db.opens(ids)}

    def slide_create(self, raw):
        return self.db.create_slide(slide_fields(raw))

    def slide_detail(self, identity: str) -> dict:
        slide=self.db.slide(identity)
        scans=self.db.scans(identity)
        counts=Counter(record["lighting"] for record in scans)
        fields={}
        for entry in scans:
            field=fields.setdefault(entry["field"],{"count":0,"lights":{},"angles":[]})
            field["count"]+=1
            field["lights"][entry["lighting"]]=field["lights"].get(entry["lighting"],0)+1
            if entry["lighting"]=="xpl":
                field["angles"].append(entry["angle"])
        return {"slide":slide,"views":scans,"by_lighting":dict(counts),"fields":fields}

    def upload(self,slide: str, raw: bytes, filename: str, fields: dict, frame: int) -> dict:
        self.db.slide(slide)
        observation=decode(raw,filename,frame)
        metadata=scan_fields(fields,filename)
        return self.db.add_scan(slide,observation,metadata)

    def scan_detail(self,identity: str) -> dict:
        result,settings,marks,stamp=self.db.open_view(identity)
        return {"scan":result,"settings":settings,"marks":marks,"identity":stamp.summarize()}

    def setting(self,identity: str,kind: str,raw: dict) -> dict:
        data=object_of(raw,"视野设置")
        view=self.view(identity)
        value=object_of(data.get("data"),"设置内容")
        if kind=="scale":
            saved=Calibration.measure(value,view.size).serial()
        else:
            need(kind=="exposure","不支持该视野设置",status=404)
            if value.get("patch") is not None:
                suggested=illumination.from_patch(view,value)
                saved=suggested
            else:
                saved=Exposure.read(value).serial()
        rev=Revision.expected(data["revision"]) if data.get("revision") is not None else None
        return self.db.save_setting(identity,kind,saved,rev)

    def box_mark(self, identity: str,raw: dict) -> dict:
        view=self.view(identity)
        ready=RegionMark.read(raw,view.size).serial()
        return self.db.add_mark(identity,ready)

    def update_mark(self, identity: str,raw: dict) -> dict:
        stored=self.db.mark(identity)
        view=self.view(stored["scan"])
        updated=RegionMark.read(raw,view.size).serial()
        return self.db.change_mark(identity,updated,Revision.expected(raw.get("revision")))

    def view_asset(self, t: str,kind: str) -> Asset:
        item=self.db.scan(t)
        if kind=="thumb":
            return Asset(item["thumbnail"],"image/png","thumbnail.png","视野缩略图")
        if kind=="raster":
            return Asset(item["raster"],"image/png","standard.png","原照标准图")
        if kind=="original":
            dtype=item["meta"]["format"]
            name=item["meta"]["filename"]
            return Asset(item["preserved"],"image/"+dtype.lower(),name,"相机原件")
        if kind=="marks":
            view=self.view(t)
            return self.db.blobs.asset(encode_png(view.image_with_marks()),"image/png","marks.png","原像标注图")
        raise Problem("图层不存在",404,"layer")

    def audit_original(self, ident: str) -> dict:
        scan=self.db.scan(ident)
        byte=self.db.blobs.get(scan["preserved"],verify=True)
        source=decode(byte,scan["meta"]["filename"],scan["meta"]["frame"])
        saved=self.db.blobs.get(scan["raster"],verify=True)
        raster=digest(source.normalized)
        need(raster==scan["raster"],"同一相机原件重读后与标准图不同",status=409)
        return {"id":ident,"verified":True,"original_bytes":len(byte),"raster_bytes":len(saved),
                "shape":[source.width,source.height],"frame":source.frame,"encoding":source.format}

    def original_point(self,identity: str,raw: dict) -> dict:
        view=self.view(identity)
        point,half=probe_fields(raw,view.size)
        return sample_point(view,point,half,bool(raw.get("corrected",True)))

    @staticmethod
    def _tool(operation: str) -> Tool:
        need(operation in TOOLS,"测量工具不存在",status=404)
        return TOOLS[operation]

    @staticmethod
    def dependencies(kind: str, params: dict, tool: Tool) -> list[str]:
        family=tool.input_kind
        if family=="pair":
            return [key(params.get("other"),"对照原照")]
        if family=="single":
            return []
        raw=list_of(params.get(family),"相关原照",1,20)
        return list(dict.fromkeys(key(object_of(q,"关联原照").get("scan"),"相关原照") for q in raw))

    def analysis(self,scan: str,operation: str,input_data: dict,save: bool) -> dict:
        tool=self._tool(operation)
        args=dict(object_of(input_data,"测量表单"))
        scan=key(scan)
        deps=self.dependencies(operation,args,tool)
        need(tool.input_kind!="pair" or deps[0]!=scan,"要比较两张不同照片")
        sources=self.views(list(dict.fromkeys([scan,*deps])))
        main=sources[scan]
        associated=main.record["slide"]
        need(all(v.record["slide"]==associated for v in sources.values()),"只可处理同一岩片的照片")
        outcome=self._compute(tool,main,sources,args)
        artifacts=outcome.files(self.db)
        if save:
            name=string(args.get("title") or tool.label,"成果名称",90,True)
            result=self.db.add_result(scan,operation,name,args,outcome.report,artifacts,
                                      [p.evidence() for p in sources.values()],outcome.sample_points)
            return {"saved":True,"result":result}
        return {"saved":False,"report":outcome.report,
                "temp_assets":{label:asset.serial() for label,asset in artifacts.items()},
                "sources":[p.identity for p in sources.values()]}

    @staticmethod
    def _compute(tool: Tool, main: View, sources: dict[str,View], args) -> Reading:
        family=tool.input_kind
        if family=="pair":
            return tool.method(main,sources[args["other"]],args)
        if family=="single":
            return tool.method(main,args)
        return tool.method(main,sources,args)

    def result_detail(self, ident: str) -> dict:
        data=self.db.result(ident)
        state=self.db.source_status(data["sources"])
        return {"result":data,"current":state,"reviews":self.db.reviews(ident),"notes":self.db.notes(ident)}

    def result_asset(self, ident: str, kind: str) -> Asset:
        result=self.db.result(ident)
        need(kind in result["assets"],"此成果没有该附件",status=404)
        return Asset.load(result["assets"][kind])

    def _snapshot_views(self, rows: list[dict]) -> dict[str,View]:
        if len(rows)>22:
            raise Problem("这份记录的原照数超出重算范围")
        return {s["scan"]:View.archived(self.db,s) for s in rows}

    def replay(self, ident: str) -> dict:
        record=self.db.result(ident)
        measured=self._tool(record["operation"])
        sources=self._snapshot_views(record["sources"])
        result=self._compute(measured,sources[record["scan"]],sources,record["settings"])
        same=compare_json(record["payload"],result.report)
        artifacts=[{"name":name,"present":name in result.outputs,
                    "byte_equal":name in result.outputs and digest(result.outputs[name].data)==raw["digest"],
                    "format":raw["mime"]} for name,raw in record["assets"].items()]
        return {"reproduced":not bool(same),"differences":same,"assets":artifacts,
                "image_content_equal":all(row["byte_equal"] for row in artifacts if row["format"]=="image/png"),
                "current":self.db.source_status(record["sources"]),"operation":record["operation"]}

    def result_probe(self,ident: str,raw: dict) -> dict:
        record=self.db.result(ident)
        point=Point.read(raw.get("point",raw),"成果像点")
        action=record["operation"]
        need(self._tool(action).probe,"此成果没有原照反查",status=404)
        if action=="board":
            answer=montage.location(record["payload"],point)
            if answer["original"]:
                v=self._snapshot_views(record["sources"])[answer["scan"]]
                answer["evidence"]=sample_point(v,Point.read(answer["original"]),2,True)
            return answer
        views=self._snapshot_views(record["sources"])
        main=views[record["scan"]]
        if action=="crop":
            return preparation.crop_return(main,record["payload"],point)
        if action=="mosaic":
            return mapping.map_point(record["payload"],views,point)
        if action=="extinction":
            return polar.extinction_probe(main,views,record["settings"],point)
        if action=="scratch-shift":
            answer,artwork=registration.scratch_point_check(main,views[record["settings"]["other"]],
                                                            record["payload"],point.serial())
            answer["mark_image"]={"digest":self.db.blobs.put(encode_png(artwork)),"mime":"image/png",
                                  "name":"scratch-probe.png","purpose":"复扫落点范围与实拍位置标注"}
            return answer
        return registration.point_check(main,views[record["settings"]["other"]],record["payload"],point.serial())

    def result_review(self,ident: str,raw: dict) -> dict:
        return self.db.add_review(ident,review_fields(raw),Revision.expected(raw.get("revision")))

    def sample_lists(self, ident: str) -> dict:
        result=self.db.result(ident)
        need(result["operation"]=="count","该成果不是点计数")
        samples=self.db.sample_points(ident)
        return {"points":samples,"summary":counting.summarize(samples),"version":result["revision"]}

    def sample_review(self, ident: str, raw: dict) -> dict:
        return self.db.change_sample(ident,point_fields(raw),Revision.expected(raw.get("revision")))

    def count_csv(self, ident: str):
        return counting.report_table(self.sample_lists(ident)["points"])

    def archive(self, slide: str,raw: dict):
        return archive.create(self.db,slide,raw)


def compare_json(archived, current, *, cap: int = 25):
    results=[]
    def compare(a,b,base):
        if len(results)>=cap:
            return
        if isinstance(a,dict) and isinstance(b,dict):
            for name in sorted(a.keys()|b.keys()):
                if name in a and name in b:
                    compare(a[name],b[name],f"{base}.{name}")
                else:
                    results.append({"where":f"{base}.{name}","change":"missing_key"})
        elif isinstance(a, (list,tuple)) and isinstance(b,(list,tuple)):
            if len(a)!=len(b):
                results.append({"where":base,"change":"length","was":len(a),"new":len(b)})
            else:
                for i,(x,y) in enumerate(zip(a,b)):
                    compare(x,y,f"{base}[{i}]")
        elif type(a) in (int,float) and type(b) in (int,float):
            if not np.isclose(a,b,rtol=1e-7,atol=1e-7):
                results.append({"where":base,"change":"number","was":a,"new":b})
        elif a!=b:
            results.append({"where":base,"change":"value","was":a,"new":b})
    compare(archived,current,"result")
    return results[:cap]
