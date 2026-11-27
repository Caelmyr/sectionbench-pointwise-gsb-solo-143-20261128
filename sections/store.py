from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import os
import sqlite3
import tempfile

from .common import Asset, Page, Problem, Revision, canonical, digest, key, need, now, token, valid_digest
from .raster import Scan, encode_preview, open_png


class Blobs:
    def __init__(self, place: Path):
        self.root=place
        place.mkdir(exist_ok=True,parents=True)

    def locate(self, identity: str) -> Path:
        name=valid_digest(identity)
        return self.root/name[:2]/name[2:]

    def put(self, value: bytes) -> str:
        identity=digest(value)
        target=self.locate(identity)
        if target.exists():
            return identity
        target.parent.mkdir(exist_ok=True,parents=True)
        output=None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as stream:
                output=Path(stream.name)
                stream.write(value)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(output,target)
        finally:
            if output is not None:
                output.unlink(missing_ok=True)
        return identity

    def get(self, identity: str, verify: bool = False) -> bytes:
        target=self.locate(identity)
        try:
            data=target.read_bytes()
        except FileNotFoundError:
            raise Problem("档案中的图像文件不在",409,"asset_missing") from None
        if verify:
            need(digest(data)==identity,"档案图像的摘要不符",status=409,code="bad_digest")
        return data

    def size(self, identity: str) -> int:
        try:
            return self.locate(identity).stat().st_size
        except FileNotFoundError:
            raise Problem("档案图像文件不在",409,"asset_missing") from None

    def asset(self, value: bytes, mime: str, name: str, purpose: str) -> Asset:
        return Asset(self.put(value),mime,name,purpose)


def row_dict(row: sqlite3.Row | None, label: str) -> dict:
    need(row is not None,f"未找到{label}",status=404,code="not_found")
    return dict(row)


def unpack_record(row: dict, *names: str) -> dict:
    for name in names:
        row[name]=json.loads(row[name])
    return row


def where_like(text: str) -> str:
    return "%"+text.replace("\\","\\\\").replace("%","\\%").replace("_","\\_")+"%"


@dataclass
class SourceStamp:
    scan: str
    original: str
    raster: str
    settings: dict[str,dict]
    marks: list[dict]
    view: dict

    @classmethod
    def make(cls, entry: dict, settings: list[dict], marks: list[dict]) -> SourceStamp:
        settled={row["kind"]:{"revision":row["revision"],"body":row["data"]} for row in settings}
        observed=[{key:row[key] for key in ("id","material","geometry","revision")} for row in marks if row["enabled"]]
        identity={k:entry[k] for k in ("lighting","angle","field","objective")}
        return cls(entry["id"],entry["preserved"],entry["raster"],settled,observed,identity)

    def serial(self) -> dict:
        return {"scan":self.scan,"original":self.original,"raster":self.raster,"settings":self.settings,
                "marks":self.marks,"view":self.view}

    def summarize(self) -> dict:
        return {"scan":self.scan,
                "setting_revisions":{name:item["revision"] for name,item in self.settings.items()},
                "mark_count":len(self.marks),
                "identity":digest(canonical(self.serial()).encode("utf-8"))}


class Store:
    def __init__(self, location: Path):
        self.root=location
        self.root.mkdir(exist_ok=True,parents=True)
        self.dbfile=location/"sections.sqlite3"
        self.blobs=Blobs(location/"blobs")
        with self.db() as db:
            db.executescript(Path(__file__).with_name("storage.sql").read_text(encoding="utf-8"))
            db.execute("PRAGMA journal_mode=WAL")

    @contextmanager
    def db(self, write: bool = False) -> Iterator[sqlite3.Connection]:
        db=sqlite3.connect(self.dbfile,timeout=8,isolation_level=None)
        db.row_factory=sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if write:
                db.execute("COMMIT")
        except sqlite3.IntegrityError as exc:
            if write and db.in_transaction:
                db.execute("ROLLBACK")
            raise Problem("编号或记录关系已经存在",409,"conflict") from exc
        except BaseException:
            if write and db.in_transaction:
                db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    @staticmethod
    def _slide(db: sqlite3.Connection, slide: str) -> dict:
        return row_dict(db.execute("SELECT * FROM slides WHERE id=?",(key(slide),)).fetchone(),"岩片")

    def slide(self, slide: str) -> dict:
        with self.db() as db:
            return self._slide(db,slide)

    def slides(self, text: str, page: Page) -> dict:
        with self.db() as db:
            filt=where_like(text)
            where=" WHERE title LIKE ? ESCAPE '\\' OR inventory LIKE ? ESCAPE '\\' OR material LIKE ? ESCAPE '\\'"
            total=db.execute("SELECT COUNT(*) FROM slides"+where,(filt,filt,filt)).fetchone()[0]
            fields="""SELECT s.*, (SELECT COUNT(*) FROM scans c WHERE c.slide=s.id) AS scans,
                         (SELECT COUNT(*) FROM results r WHERE r.slide=s.id) AS results
                      FROM slides s"""
            rows=db.execute(fields+where+" ORDER BY s.updated DESC,s.id LIMIT ? OFFSET ?",
                            (filt,filt,filt,page.limit,page.offset))
            return page.result([dict(row) for row in rows],total)

    def create_slide(self, data: dict) -> dict:
        identifier=token("slide")
        at=now()
        with self.db(True) as db:
            db.execute("""INSERT INTO slides(id,title,inventory,material,description,thickness,created,updated)
                          VALUES(?,?,?,?,?,?,?,?)""",
                       (identifier,data["title"],data["inventory"],data["material"],data["description"],data["thickness"],at,at))
            return self._slide(db,identifier)

    def change_slide(self, slide: str, data: dict, revision: Revision) -> dict:
        with self.db(True) as db:
            current=self._slide(db,slide)
            revision.check(current["revision"])
            db.execute("""UPDATE slides SET title=?, inventory=?,material=?,description=?,thickness=?,updated=?,
                          revision=revision+1 WHERE id=?""",
                       (data["title"],data["inventory"],data["material"],data["description"],data["thickness"],now(),slide))
            return self._slide(db,slide)

    @staticmethod
    def _scan(db: sqlite3.Connection, scan: str) -> dict:
        return unpack_record(row_dict(db.execute("SELECT * FROM scans WHERE id=?",(key(scan),)).fetchone(),"视野"),"meta")

    def scan(self, scan: str) -> dict:
        with self.db() as db:
            return self._scan(db,scan)

    def scans(self, slide: str, field: str = "", lighting: str = "") -> list[dict]:
        with self.db() as db:
            self._slide(db,slide)
            terms=["slide=?"]
            parameters=[slide]
            if field:
                terms.append("field=?")
                parameters.append(field)
            if lighting:
                terms.append("lighting=?")
                parameters.append(lighting)
            rows=db.execute("SELECT * FROM scans WHERE "+" AND ".join(terms)+
                            " ORDER BY field, lighting, angle, created,id LIMIT 400",parameters)
            return [unpack_record(dict(row),"meta") for row in rows]

    def add_scan(self, slide: str, scan: Scan, item: dict) -> dict:
        ident=token("scan")
        original=self.blobs.put(scan.original)
        standard=self.blobs.put(scan.normalized)
        thumb=self.blobs.put(encode_preview(open_png(scan.normalized),420))
        at=now()
        with self.db(True) as db:
            self._slide(db,slide)
            count=db.execute("SELECT COUNT(*) FROM scans WHERE slide=?",(slide,)).fetchone()[0]
            need(count<400,"单张岩片最多留 400 份视野照片")
            db.execute("""INSERT INTO scans(id,slide,title,lighting,angle,field,objective,meta,preserved,raster,
                          thumbnail,note,created,updated) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                       (ident,slide,item["title"],item["lighting"],item["angle"],item["field"],item["objective"],
                        canonical(scan.metadata()),original,standard,thumb,item["note"],at,at))
            db.execute("UPDATE slides SET updated=? WHERE id=?",(at,slide))
            return self._scan(db,ident)

    def change_scan(self, scan: str, data: dict, revision: Revision):
        with self.db(True) as db:
            item=self._scan(db,scan)
            revision.check(item["revision"])
            db.execute("""UPDATE scans SET title=?,lighting=?,angle=?,field=?,objective=?,note=?,
                          revision=revision+1,updated=? WHERE id=?""",
                       (data["title"],data["lighting"],data["angle"],data["field"],data["objective"],data["note"],now(),scan))
            return self._scan(db,scan)

    @staticmethod
    def _settings(db: sqlite3.Connection, scan: str) -> list[dict]:
        return [unpack_record(dict(row),"data") for row in db.execute(
            "SELECT * FROM settings WHERE scan=? ORDER BY kind",(scan,))]

    def settings(self, ident: str) -> list[dict]:
        with self.db() as db:
            self._scan(db,ident)
            return self._settings(db,ident)

    def save_setting(self, ident: str, kind: str, data: dict, revision: Revision | None) -> dict:
        with self.db(True) as db:
            self._scan(db,ident)
            old=db.execute("SELECT * FROM settings WHERE scan=? AND kind=?",(ident,kind)).fetchone()
            at=now()
            if old is not None:
                need(revision is not None,"更新设置需要当前版本",status=409,code="missing_revision")
                revision.check(old["revision"])
                db.execute("UPDATE settings SET data=?, updated=?, revision=revision+1 WHERE scan=? AND kind=?",
                           (canonical(data),at,ident,kind))
            else:
                need(revision is None,"当前设置尚未建立",status=409)
                db.execute("INSERT INTO settings(scan,kind,data,created,updated) VALUES(?,?,?,?,?)",
                           (ident,kind,canonical(data),at,at))
            return unpack_record(dict(db.execute("SELECT * FROM settings WHERE scan=? AND kind=?",(ident,kind)).fetchone()),"data")

    @staticmethod
    def _marks(db: sqlite3.Connection, scan: str) -> list[dict]:
        return [unpack_record(dict(row),"geometry") for row in db.execute(
            "SELECT * FROM marks WHERE scan=? ORDER BY created,id",(scan,))]

    def marks(self, scan: str) -> list[dict]:
        with self.db() as db:
            self._scan(db,scan)
            return self._marks(db,scan)

    def add_mark(self, scan: str, data: dict) -> dict:
        ident=token("mark")
        at=now()
        with self.db(True) as db:
            self._scan(db,scan)
            count=db.execute("SELECT count(*) FROM marks WHERE scan=?",(scan,)).fetchone()[0]
            need(count<180,"同一视野的分区标注已达到上限")
            db.execute("""INSERT INTO marks(id,scan,material,geometry,label,remark,enabled,created,updated)
                          VALUES(?,?,?,?,?,?,?,?,?)""",
                       (ident,scan,data["material"],canonical(data["geometry"]),data["label"],data["remark"],
                        int(data["enabled"]),at,at))
            return self._mark(db,ident)

    @staticmethod
    def _mark(db: sqlite3.Connection, ident: str) -> dict:
        return unpack_record(row_dict(db.execute("SELECT * FROM marks WHERE id=?",(key(ident),)).fetchone(),"标注"),"geometry")

    def mark(self, ident: str) -> dict:
        with self.db() as db:
            return self._mark(db,ident)

    def change_mark(self, ident: str, data: dict, revision: Revision) -> dict:
        with self.db(True) as db:
            current=self._mark(db,ident)
            revision.check(current["revision"])
            db.execute("""UPDATE marks SET material=?,geometry=?,label=?,remark=?,enabled=?,updated=?,revision=revision+1
                          WHERE id=?""",
                       (data["material"],canonical(data["geometry"]),data["label"],data["remark"],int(data["enabled"]),
                        now(),ident))
            return self._mark(db,ident)

    def open_view(self, ident: str) -> tuple[dict,list[dict],list[dict],SourceStamp]:
        with self.db() as db:
            db.execute("BEGIN")
            scan=self._scan(db,ident)
            settings=self._settings(db,ident)
            marks=self._marks(db,ident)
            return scan,settings,marks,SourceStamp.make(scan,settings,marks)

    def opens(self, identities: list[str]) -> list[tuple[dict,list[dict],list[dict],SourceStamp]]:
        data=[]
        with self.db() as db:
            db.execute("BEGIN")
            for ident in identities:
                scan=self._scan(db,ident)
                settings=self._settings(db,ident)
                marks=self._marks(db,ident)
                data.append((scan,settings,marks,SourceStamp.make(scan,settings,marks)))
        return data

    @staticmethod
    def _result(db: sqlite3.Connection, ident: str) -> dict:
        return unpack_record(row_dict(db.execute("SELECT * FROM results WHERE id=?",(key(ident),)).fetchone(),
                                      "测量成果"),"settings","payload","sources","assets")

    @staticmethod
    def _current_stamp(db: sqlite3.Connection, ident: str) -> SourceStamp:
        return SourceStamp.make(Store._scan(db,ident),Store._settings(db,ident),Store._marks(db,ident))

    @staticmethod
    def assert_stamps(db: sqlite3.Connection, stamps: list[dict]):
        for stamp in stamps:
            current=Store._current_stamp(db,stamp["scan"]).serial()
            need(current==stamp,"处理时视野证据发生变更，请重新测量",status=409,code="source_changed")

    def source_status(self, samples: list[dict]) -> dict:
        officials=[]
        with self.db() as db:
            db.execute("BEGIN")
            for observed in samples:
                current=self._current_stamp(db,observed["scan"]).serial()
                changes=[name for name in ("original","raster","settings","marks","view") if current[name]!=observed[name]]
                officials.append({"scan":observed["scan"],"current":not changes,"changed":changes})
        return {"current":all(row["current"] for row in officials),"inputs":officials}

    def results(self, slide: str, *, scan: str = "", operation: str = "", page: Page | None = None) -> dict:
        page=page or Page(0,60)
        with self.db() as db:
            self._slide(db,slide)
            clause=["slide=?"]
            parameters=[slide]
            if scan:
                clause.append("scan=?")
                parameters.append(key(scan))
            if operation:
                clause.append("operation=?")
                parameters.append(operation)
            where=" AND ".join(clause)
            maximum=db.execute("SELECT COUNT(*) FROM results WHERE "+where,parameters).fetchone()[0]
            query="SELECT id,slide,scan,title,operation,created,updated,revision,assets FROM results WHERE "+where
            selected= [unpack_record(dict(row),"assets") for row in db.execute(
                query+" ORDER BY created DESC,rowid DESC LIMIT ? OFFSET ?",[*parameters,page.limit,page.offset])]
            return page.result(selected,maximum)

    def result(self, ident: str) -> dict:
        with self.db() as db:
            return self._result(db,ident)

    def add_result(self, scan: str, operation: str, title: str, request: dict, payload: dict,
                   assets: dict[str,Asset], stamps: list[dict], points: list[dict] | None = None) -> dict:
        identity=token("result")
        at=now()
        with self.db(True) as db:
            item=self._scan(db,scan)
            self.assert_stamps(db,stamps)
            db.execute("""INSERT INTO results(id,slide,scan,operation,title,settings,payload,sources,assets,created,updated)
                          VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                       (identity,item["slide"],scan,operation,title,canonical(request),canonical(payload),canonical(stamps),
                        canonical({name:asset.serial() for name,asset in assets.items()}),at,at))
            if points:
                db.executemany("""INSERT INTO sample_points(id,result,ordinal,visible,decision,x,y,material,note,updated)
                                  VALUES(?,?,?,?,?,?,?,?,?,?)""",
                               [(token("point"),identity,i+1,int(p["visible"]),"undecided" if p["visible"] else "invalid",
                                 p["x"],p["y"],"","",at) for i,p in enumerate(points)])
            db.execute("UPDATE slides SET updated=? WHERE id=?",(at,item["slide"]))
            return self._result(db,identity)

    def rename_result(self, ident: str, title: str, revision: Revision) -> dict:
        with self.db(True) as db:
            current=self._result(db,ident)
            revision.check(current["revision"])
            db.execute("UPDATE results SET title=?,updated=?,revision=revision+1 WHERE id=?",(title,now(),ident))
            return self._result(db,ident)

    def add_review(self, ident: str, data: dict, revision: Revision) -> dict:
        with self.db(True) as db:
            current=self._result(db,ident)
            revision.check(current["revision"])
            if data["decision"]=="confirmed":
                self.assert_stamps(db,current["sources"])
            review=token("review")
            db.execute("""INSERT INTO reviews(id,result,decision,assessor,reason,result_revision,created)
                          VALUES(?,?,?,?,?,?,?)""",
                       (review,ident,data["decision"],data["assessor"],data["reason"],revision.number,now()))
            return dict(db.execute("SELECT * FROM reviews WHERE id=?",(review,)).fetchone())

    def reviews(self, ident: str) -> list[dict]:
        with self.db() as db:
            self._result(db,ident)
            return [dict(row) for row in db.execute("SELECT * FROM reviews WHERE result=? ORDER BY rowid DESC",(ident,))]

    def add_note(self, ident: str, label: str, body: str) -> dict:
        item=token("note")
        with self.db(True) as db:
            self._result(db,ident)
            db.execute("INSERT INTO notes(id,result,label,body,created) VALUES(?,?,?,?,?)",(item,ident,label,body,now()))
            return dict(db.execute("SELECT * FROM notes WHERE id=?",(item,)).fetchone())

    def notes(self, ident: str) -> list[dict]:
        with self.db() as db:
            self._result(db,ident)
            return [dict(row) for row in db.execute("SELECT * FROM notes WHERE result=? ORDER BY rowid DESC",(ident,))]

    def record_note(self, ident: str, finished: bool, revision: Revision) -> dict:
        with self.db(True) as db:
            current=row_dict(db.execute("SELECT * FROM notes WHERE id=?",(key(ident),)).fetchone(),"复核便笺")
            revision.check(current["revision"])
            db.execute("UPDATE notes SET recorded=?,revision=revision+1 WHERE id=?",(int(finished),ident))
            return dict(db.execute("SELECT * FROM notes WHERE id=?",(ident,)).fetchone())

    def sample_points(self, ident: str) -> list[dict]:
        with self.db() as db:
            self._result(db,ident)
            return [dict(row) for row in db.execute("SELECT * FROM sample_points WHERE result=? ORDER BY ordinal",(ident,))]

    def change_sample(self, ident: str, data: dict, revision: Revision) -> dict:
        with self.db(True) as db:
            point=row_dict(db.execute("SELECT * FROM sample_points WHERE id=?",(key(ident),)).fetchone(),"点计数位置")
            revision.check(point["revision"])
            need(point["visible"] or data["decision"] in ("invalid","excluded"),"无底图的点不能判定矿相")
            db.execute("""UPDATE sample_points SET material=?,decision=?,note=?,updated=?,revision=revision+1
                          WHERE id=?""",
                       (data["material"],data["decision"],data["note"],now(),ident))
            return dict(db.execute("SELECT * FROM sample_points WHERE id=?",(ident,)).fetchone())
