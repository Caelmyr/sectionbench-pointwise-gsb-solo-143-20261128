from __future__ import annotations

from io import BytesIO
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile
from dataclasses import dataclass
from collections import Counter
from typing import Iterator
import json

from .common import Asset, Problem, digest, json_bytes, key, list_of, need, option, object_of, safe_name, valid_digest
from .store import Store
from .context import Export


FORMAT="sections.package.v1"
MAX_PACKAGE=70_000_000
MAX_ITEMS=220
MAX_READ=180_000_000
MANIFEST="section-index.json"


@dataclass(frozen=True)
class Member:
    path: str
    digest: str
    size: int
    kind: str

    @classmethod
    def from_bytes(cls,path,raw,kind):
        return cls(path,digest(raw),len(raw),kind)

    @classmethod
    def read(cls,raw):
        record=object_of(raw,"检查清单条")
        path=record.get("path")
        need(safe_member(path),"发现无效包内路径")
        checksum=valid_digest(record.get("sha256"))
        size=record.get("bytes")
        need(isinstance(size,int) and not isinstance(size,bool) and 0<=size<=MAX_READ,"发现无效文件大小")
        kind=option(record.get("kind"),"文件类型",("record","source","preview","derived","review"))
        return cls(path,checksum,size,kind)

    def serial(self) -> dict:
        return {"path":self.path,"sha256":self.digest,"bytes":self.size,"kind":self.kind}


def safe_member(name) -> bool:
    if not isinstance(name,str) or len(name)>180 or "\\" in name or ":" in name:
        return False
    if name.startswith("/") or name.endswith("/") or "//" in name:
        return False
    parts=PurePosixPath(name).parts
    return bool(parts) and all(1<=len(item)<=110 and item not in (".","..") and all(ord(x)>=32 for x in item)
                               for item in name.split("/"))


class Package:
    def __init__(self,slide):
        self.slide=slide
        self.members={}
        self.payload={}
        self.readings=[]
        self.scans=[]
        self.total=0

    def append(self,path,raw,kind) -> Member:
        need(safe_member(path) and path not in self.members and path!=MANIFEST,"包内记录名重复")
        self.total+=len(raw)
        need(self.total<=MAX_READ and len(self.payload)<MAX_ITEMS-1,"选择的原图超过交接包预算")
        item=Member.from_bytes(path,raw,kind)
        self.members[path]=item
        self.payload[path]=raw
        return item

    def write(self) -> tuple[bytes,dict]:
        paths=sorted(self.members)
        records=[self.members[name].serial() for name in paths]
        payload={"format":FORMAT,"slide":self.slide,"scans":self.scans,"readings":self.readings,
                 "items":records,"content":digest(json_bytes(records))}
        binary=BytesIO()
        with ZipFile(binary,"w",compression=ZIP_DEFLATED,compresslevel=4) as zip:
            zip.writestr(MANIFEST,json_bytes(payload))
            for name in paths:
                zip.writestr(name,self.payload[name])
        need(binary.tell()<=MAX_PACKAGE,"压缩后交接文件超过 70 MB")
        return binary.getvalue(),payload


def _add_result(package: Package, store: Store, ident: str, slide: str) -> dict:
    record=store.result(ident)
    need(record["slide"]==slide,"成果属于另一张薄片")
    prefix=f"readings/{ident}"
    package.readings.append(ident)
    package.append(f"{prefix}/result.json",json_bytes(record),"record")
    reviewed=[row for row in store.reviews(ident) if row["result_revision"]==record["revision"]]
    if reviewed:
        package.append(f"{prefix}/reviews.json",json_bytes(reviewed),"review")
    if record["operation"] in ("count","zoned-count"):
        package.append(f"{prefix}/modal.json",json_bytes(store.sample_points(ident)),"review")
    for position,saved in enumerate(record["assets"].items(),1):
        name,item=saved
        asset=Asset.load(item)
        file=safe_name(asset.name,"analysis")
        body=store.blobs.get(asset.digest,verify=True)
        purpose="preview" if asset.mime.startswith("image/") else "derived"
        package.append(f"{prefix}/files/{position:02d}-{safe_name(name)}-{file}",body,purpose)
    return record


def _add_source(package: Package,store: Store,stamp: dict,mode: str):
    ident=stamp["scan"]
    scan=store.scan(ident)
    folder=f"views/{ident}"
    if ident in package.scans:
        return
    info={"scan":scan["id"],"label":scan["title"],"raster":stamp["raster"],"preserved":stamp["original"],
          "width":scan["meta"]["width"],"height":scan["meta"]["height"],"angle":stamp["view"]["angle"],
          "light":stamp["view"]["lighting"],"pixel_format":scan["meta"]["format"]}
    package.append(f"{folder}/source.json",json_bytes(info),"record")
    if mode in ("both","normalized"):
        package.append(f"{folder}/normalized.png",store.blobs.get(stamp["raster"],verify=True),"source")
    if mode=="both":
        extension={"JPEG":"jpg","TIFF":"tiff","PNG":"png","WEBP":"webp","BMP":"bmp"}.get(scan["meta"]["format"],"img")
        package.append(f"{folder}/original.{extension}",store.blobs.get(stamp["original"],verify=True),"source")
    package.scans.append(ident)


def create(store: Store,slide: str,raw) -> tuple[Export,dict]:
    values=object_of(raw,"交接设置")
    picks=[key(q,"成果编号") for q in list_of(values.get("results"),"交接成果",1,28)]
    need(len(set(picks))==len(picks),"交接列表有重复成果")
    mode=option(values.get("source_mode","normalized"),"原照范围",("both","normalized","metadata"))
    section=store.slide(slide)
    package=Package({"id":slide,"inventory":section["inventory"],"title":section["title"],"source_mode":mode})
    saved=[_add_result(package,store,ident,slide) for ident in picks]
    for record in saved:
        for stamp in record["sources"]:
            _add_source(package,store,stamp,mode)
    binary,manifest=package.write()
    return (Export(binary,"application/zip",safe_name(section["inventory"],"section")+"-evidence.zip","显微证据交接"),
            {"readings":len(manifest["readings"]),"scans":len(manifest["scans"]),"entries":len(manifest["items"]),
             "content":manifest["content"]})


def _read_json(archive:ZipFile, name:str, ceiling:int, *, required:bool=True):
    try:
        info=archive.getinfo(name)
    except KeyError:
        if required:
            raise Problem(f"包里缺少 {name}")
        return None
    need(info.file_size<=ceiling,f"{name} 超出元数据可读预算")
    try:
        return json.loads(archive.read(info))
    except (ValueError,UnicodeError,OSError):
        raise Problem(f"{name} 不是可读的记录") from None


def _stream_digest(archive:ZipFile,name:str):
    import hashlib
    hasher=hashlib.sha256()
    read=0
    with archive.open(name) as binary:
        while True:
            block=binary.read(65536)
            if not block:
                break
            hasher.update(block)
            read+=len(block)
            need(read<=MAX_READ,"包内读取解压超过预算")
    return hasher.hexdigest(),read


def _members(archive: ZipFile,manifest: dict) -> tuple[dict,list]:
    table={}
    unexpected=[]
    listed=list_of(manifest.get("items"),"清单",1,MAX_ITEMS-1)
    need(manifest.get("format")==FORMAT,"无法识别此包档案版本")
    need(digest(json_bytes(listed))==manifest.get("content"),"交接清单摘要不一致")
    for raw in listed:
        member=Member.read(raw)
        need(member.path not in table and member.path!=MANIFEST,"清单有重复记录")
        table[member.path]=member
    names={q.filename for q in archive.infolist()}-{MANIFEST}
    unexpected=sorted(names-set(table))
    return table,unexpected


def _check_native(archive: ZipFile, table: dict, manifest: dict) -> list[dict]:
    scan_ids=[key(q,"交接视野") for q in list_of(manifest.get("scans"),"交接视野",1,100)]
    need(len(set(scan_ids))==len(scan_ids),"交接视野编号重复")
    mode=option(object_of(manifest.get("slide"),"岩片").get("source_mode"),"原照范围",
                ("both","normalized","metadata"))
    markers={}
    problems=[]
    for scan in scan_ids:
        prefix=f"views/{scan}"
        metadata=_read_json(archive,f"{prefix}/source.json",10000,required=False)
        if metadata is None:
            problems.append({"kind":"missing_record","path":prefix})
            continue
        metadata=object_of(metadata,"原照记录")
        if metadata.get("scan")!=scan:
            problems.append({"kind":"wrong_scan","path":prefix})
        markers[scan]=metadata
        png=table.get(f"{prefix}/normalized.png")
        if mode in ("both","normalized") and (not png or png.digest!=metadata.get("raster")):
            problems.append({"kind":"unbound_raster","path":prefix})
        if mode=="both":
            raw=[member for path,member in table.items() if path.startswith(f"{prefix}/original.")]
            if len(raw)!=1 or raw[0].digest!=metadata.get("preserved"):
                problems.append({"kind":"unbound_original","path":prefix})
    read_ids=[key(q,"交接成果") for q in list_of(manifest.get("readings"),"交接成果",1,100)]
    need(len(set(read_ids))==len(read_ids),"交接成果编号重复")
    for result in read_ids:
        prefix=f"readings/{result}"
        detail=_read_json(archive,f"{prefix}/result.json",13_000_000,required=False)
        if detail is None:
            problems.append({"kind":"missing_record","path":prefix})
            continue
        record=object_of(detail,"成果记录")
        if record.get("id")!=result or record.get("slide")!=manifest["slide"].get("id"):
            problems.append({"kind":"wrong_reading","path":prefix})
        for stamp in list_of(record.get("sources"),"原照依据",1,20):
            input_record=object_of(stamp,"原照依据")
            matched=markers.get(input_record.get("scan"))
            if not matched or matched.get("raster")!=input_record.get("raster") or matched.get("preserved")!=input_record.get("original"):
                problems.append({"kind":"wrong_source_revision","path":prefix,"scan":input_record.get("scan")})
        local={member.digest for path,member in table.items() if path.startswith(f"{prefix}/files/")}
        for name,value in object_of(record.get("assets"),"成果附件").items():
            asset=Asset.load(value)
            if asset.digest not in local:
                problems.append({"kind":"missing_result_asset","path":prefix,"file":name})
    return problems


def verify(binary: bytes) -> dict:
    need(0<len(binary)<=MAX_PACKAGE,"交接包为空或超过 70 MB",status=413)
    try:
        with ZipFile(BytesIO(binary)) as archive:
            contain=archive.infolist()
            need(0<len(contain)<=MAX_ITEMS and sum(i.file_size for i in contain)<=MAX_READ,"交接包批次超出预算")
            names=[i.filename for i in contain]
            need(len(set(names))==len(names) and all(safe_member(path) for path in names),"交接包有重复文件或非法路径")
            need(all(i.compress_type in (0,ZIP_DEFLATED) for i in contain),"压缩方式不支持")
            manifest=object_of(_read_json(archive,MANIFEST,200000),"文件清单")
            table,unknown=_members(archive,manifest)
            files=[]
            raw_names=set(names)
            for path,item in table.items():
                ok=False
                if path in raw_names:
                    sha,size=_stream_digest(archive,path)
                    ok=sha==item.digest and size==item.size
                files.append({"path":path,"matches":ok,"kind":item.kind})
            untrusted=bool(unknown) or any(not item["matches"] for item in files)
            failures=[] if untrusted else _check_native(archive,table,manifest)
            return {"valid":not (untrusted or failures),"checked":len(files),"extra":unknown,"parts":files,
                    "bindings":failures,"summary":dict(Counter(item["kind"] for item in files)),
                    "original_mode":manifest["slide"].get("source_mode"),"slide":manifest["slide"],
                    "content":manifest["content"]}
    except (BadZipFile,OSError,RuntimeError,NotImplementedError):
        raise Problem("交接内容不可解压",415,"bad_zip") from None
