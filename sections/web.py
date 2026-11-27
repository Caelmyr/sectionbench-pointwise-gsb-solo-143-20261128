from __future__ import annotations

from io import BytesIO
from pathlib import Path
from threading import BoundedSemaphore, Lock
import os
import time
import werkzeug.exceptions
from flask import Flask, Response, jsonify, request, send_file

from . import archive, demo
from .common import Asset, Page, Problem, Revision, flag, key, need, object_of, safe_name, string, valid_digest, whole
from .raster import MAX_BYTES
from .models import scan_fields, slide_fields
from .store import Store
from .workspace import TOOLS, Workspace


def app() -> Flask:
    static=Path(__file__).resolve().parent.parent/"static"
    web=Flask(__name__,static_folder=str(static),static_url_path="/static")
    web.config.update(MAX_CONTENT_LENGTH=archive.MAX_PACKAGE+1_000_000,JSON_SORT_KEYS=False)
    web.json.ensure_ascii=False
    home=Path(os.environ.get("SECTIONS_DATA","/data")).resolve()
    space=Workspace(Store(home))
    workers=BoundedSemaphore(3)
    seed_lock=Lock()
    webhook_start=time.monotonic()

    def body():
        return dict(object_of(request.get_json(),"请求"))

    def compute(operation,*args):
        if not workers.acquire(timeout=7):
            raise Problem("显微工作台当前较忙，请稍后再读",503,"busy")
        try:
            return operation(*args)
        finally:
            workers.release()

    def file_input(field: str, limit: int, label: str):
        upload=request.files.get(field)
        need(bool(upload) and bool(upload.filename),f"请选择{label}")
        payload=upload.stream.read(limit+1)
        need(0<len(payload)<=limit,f"{label}为空或超过上传预算",status=413)
        return payload,upload.filename

    def attached(asset: Asset, *, download: bool = False):
        raw=space.db.blobs.get(asset.digest)
        result=send_file(BytesIO(raw),mimetype=asset.mime,as_attachment=download,
                         download_name=safe_name(asset.name),max_age=0)
        result.headers["X-Content-SHA256"]=asset.digest
        return result

    @web.after_request
    def hardening(response):
        response.headers.setdefault("X-Content-Type-Options","nosniff")
        response.headers.setdefault("Referrer-Policy","same-origin")
        response.headers.setdefault("X-Frame-Options","SAMEORIGIN")
        return response

    @web.errorhandler(Problem)
    def user_error(exc):
        return jsonify(error=str(exc),code=exc.code),exc.status

    @web.errorhandler(werkzeug.exceptions.HTTPException)
    def protocol_error(exc):
        return jsonify(error=exc.description,code=exc.name.lower().replace(" ","_")),exc.code

    @web.get("/")
    def home_page():
        return web.send_static_file("index.html")

    @web.get("/health")
    def health():
        return {"status":"ready","product":"SectionBench","tools":len(TOOLS),
                "age_seconds":int(time.monotonic()-webhook_start)}

    @web.get("/api/catalog")
    def tools():
        return {"tools":{name:item.serial() for name,item in TOOLS.items()},
                "limits":{"scan_bytes":MAX_BYTES,"package_bytes":archive.MAX_PACKAGE,
                          "angle_views":16,"images_per_section":400}}

    @web.get("/api/slides")
    def slides():
        return space.db.slides(string(request.args.get("query"),"搜索",80),Page.read(request.args))

    @web.post("/api/slides")
    def new_slide():
        return jsonify(space.slide_create(body())),201

    @web.post("/api/demo")
    def trial():
        with seed_lock:
            return jsonify(compute(demo.seed,space)),201

    @web.get("/api/slides/<identity>")
    def open_slide(identity):
        return jsonify(space.slide_detail(identity))

    @web.patch("/api/slides/<identity>")
    def alter_slide(identity):
        data=body()
        return jsonify(space.db.change_slide(identity,slide_fields(data),Revision.expected(data.get("revision"))))

    @web.post("/api/slides/<identity>/views")
    def view_upload(identity):
        data,filename=file_input("photo",MAX_BYTES,"显微原照")
        page=whole(request.form.get("page",0),"TIFF页号",0,80)
        return jsonify(compute(space.upload,identity,data,filename,request.form.to_dict(),page)),201

    @web.get("/api/views/<identity>")
    def open_view(identity):
        return jsonify(space.scan_detail(identity))

    @web.patch("/api/views/<identity>")
    def change_view(identity):
        data=body()
        old=space.db.scan(identity)
        return jsonify(space.db.change_scan(identity,scan_fields({**old,**data}),Revision.expected(data.get("revision"))))

    @web.get("/api/views/<identity>/image/<kind>")
    def image(identity,kind):
        return attached(space.view_asset(identity,kind),download=request.args.get("download")=="1")

    @web.post("/api/views/<identity>/check")
    def verify_source(identity):
        return jsonify(compute(space.audit_original,identity))

    @web.put("/api/views/<identity>/settings/<kind>")
    def measurement_setting(identity,kind):
        return jsonify(compute(space.setting,identity,kind,body()))

    @web.post("/api/views/<identity>/marks")
    def new_mark(identity):
        return jsonify(space.box_mark(identity,body())),201

    @web.patch("/api/marks/<identity>")
    def modify_mark(identity):
        return jsonify(space.update_mark(identity,body()))

    @web.post("/api/views/<identity>/probe")
    def point_probe(identity):
        return jsonify(compute(space.original_point,identity,body()))

    @web.post("/api/views/<identity>/analysis/<operation>")
    def analysis(identity,operation):
        args=body()
        save=flag(args.pop("save",True),"保存成果")
        return jsonify(compute(space.analysis,identity,operation,args,save)),201 if save else 200

    @web.get("/api/slides/<identity>/results")
    def results(identity):
        return jsonify(space.db.results(identity,scan=request.args.get("scan",""),
                            operation=string(request.args.get("operation"),"工具类别"),page=Page.read(request.args)))

    @web.get("/api/results/<identity>")
    def open_result(identity):
        return jsonify(space.result_detail(identity))

    @web.patch("/api/results/<identity>")
    def rename_result(identity):
        args=body()
        title=string(args.get("title"),"成果名称",90,True)
        return jsonify(space.db.rename_result(identity,title,Revision.expected(args.get("revision"))))

    @web.post("/api/results/<identity>/replay")
    def replay_result(identity):
        return jsonify(compute(space.replay,identity))

    @web.post("/api/results/<identity>/point")
    def source_replay(identity):
        return jsonify(compute(space.result_probe,identity,body()))

    @web.post("/api/results/<identity>/reviews")
    def review(identity):
        return jsonify(space.result_review(identity,body())),201

    @web.post("/api/results/<identity>/notes")
    def note(identity):
        source=body()
        return jsonify(space.db.add_note(identity,string(source.get("label"),"便笺名",55,True),
                          string(source.get("body"),"便笺内容",600,True))),201

    @web.patch("/api/notes/<identity>")
    def record_note(identity):
        info=body()
        complete=flag(info.get("recorded"),"解决便笺")
        return jsonify(space.db.record_note(identity,complete,Revision.expected(info.get("revision"))))

    @web.get("/api/results/<identity>/assets/<kind>")
    def result_attachment(identity,kind):
        return attached(space.result_asset(identity,kind),download=request.args.get("download")=="1")

    @web.get("/api/temp/<identity>")
    def preview_only(identity):
        signature=valid_digest(identity)
        raw=space.db.blobs.get(signature)
        need(raw.startswith(b"\x89PNG\r\n\x1a\n"),"临时预览只显示PNG",status=404)
        return Response(raw,mimetype="image/png")

    @web.get("/api/results/<identity>/samples")
    def grid_samples(identity):
        return jsonify(space.sample_lists(identity))

    @web.patch("/api/samples/<identity>")
    def point_count(identity):
        return jsonify(space.sample_review(identity,body()))

    @web.get("/api/results/<identity>/table")
    def sample_table(identity):
        result=space.count_csv(identity)
        return attached(result.asset(space.db),download=True)

    @web.post("/api/slides/<identity>/package")
    def pack(identity):
        asset,report=compute(space.archive,identity,body())
        response=attached(asset.asset(space.db),download=True)
        response.headers["X-Package-Content"]=report["content"]
        return response

    @web.post("/api/package/verify")
    def verify_package():
        binary,filename=file_input("package",archive.MAX_PACKAGE,"证据交接 ZIP")
        return jsonify(compute(archive.verify,binary))

    return web


if __name__=="__main__":
    app().run(host="0.0.0.0",port=int(os.environ.get("SECTIONS_PORT","8080")),threaded=True)
