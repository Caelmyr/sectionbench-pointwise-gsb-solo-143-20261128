from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from itertools import combinations
import csv
import numpy as np
from PIL import Image, ImageDraw

from .common import key, list_of, need, number, option, whole
from .context import Export, Reading, View
from .geometry import Rect
from .models import Selection
from .raster import as_rgba, font


GRAIN_MATERIALS=("mineral","opaque","rim")
OBJECTIVES=(("area","保住总实拍颗粒面积"),("count","保住可数颗粒更多"))
CHOSEN=(110,196,143)
REJECTED=(214,124,107)
CANDIDATE=(226,205,138)
MISSING=(72,84,104)


@dataclass(frozen=True)
class ConsensusPlan:
    selection: Selection
    sources: tuple[str,...]
    cap: int
    minimum_coverage: float
    objective: str

    @classmethod
    def read(cls,args,view):
        sources=tuple(key(item,"候选颗粒标注") for item in list_of(args.get("marks",[]),"候选颗粒标注",2,40))
        need(len(sources)==len(set(sources)),"候选颗粒标注不能重复")
        cap=whole(args.get("cap",12),"候选轮廓上限",1,12)
        coverage=number(args.get("minimum_coverage",.5),"最低原照覆盖比例",0,1)
        objective=option(args.get("objective","area"),"保颗粒目标",tuple(name for name,_ in OBJECTIVES))
        return cls(Selection.read(args,view.size,min_side=12,budget=1_600_000),
                   sources,cap,coverage,objective)


@dataclass(frozen=True)
class Candidate:
    identity: str
    label: str
    material: str
    rect: Rect
    planned: np.ndarray
    observed: np.ndarray
    missing: np.ndarray
    planned_px: int
    seen_px: int
    unseen_px: int
    coverage: float


def _candidates(view,tile,plan):
    lookup={record["id"]:(record,mark) for record,mark in view.shape_marks(plan.selection.omitted)}
    missing=set(plan.sources)-set(lookup)
    need(not missing,"候选中有未登记或已停用的标注")
    chosen=[]
    for identity in plan.sources:
        record,mark=lookup[identity]
        need(mark.material in GRAIN_MATERIALS,"仅可选择矿物、不透明粒或接触边颗粒标注")
        region=tile.region.extent(mark.rect)
        need(region is not None,"候选标注不在取样窗内")
        span=np.s_[region.top-tile.region.top:region.bottom-tile.region.top,
                   region.left-tile.region.left:region.right-tile.region.left]
        planned=mark.mask(region)
        visible=tile.where[span]
        observed=planned&visible
        unseen=planned&~visible
        planned_px=int(planned.sum())
        seen_px=int(observed.sum())
        need(planned_px>0,"候选轮廓在取样窗内没有面积")
        # 用存档记录里的稳定名称，避免重算视图的占位标签影响可复现。
        chosen.append(Candidate(identity,record["label"],mark.material,region,planned,observed,unseen,
                                planned_px,seen_px,int(unseen.sum()),round(seen_px/planned_px,7)))
    eligible=[item for item in chosen if item.coverage>=plan.minimum_coverage and item.seen_px>0]
    need(bool(eligible),"没有候选达到最低原照覆盖比例")
    eligible.sort(key=lambda item:(-item.coverage,-item.seen_px,item.identity))
    return eligible[:plan.cap],chosen


def _conflict(a: Candidate,b: Candidate) -> int:
    region=a.rect.extent(b.rect)
    if region is None:
        return 0
    span_a=np.s_[region.top-a.rect.top:region.bottom-a.rect.top,region.left-a.rect.left:region.right-a.rect.left]
    span_b=np.s_[region.top-b.rect.top:region.bottom-b.rect.top,region.left-b.rect.left:region.right-b.rect.left]
    return int((a.observed[span_a]&b.observed[span_b]).sum())


def _independent_set(candidates,conflicts,objective):
    # 至多 12 个候选，直接枚举全部子集；目标值相同再按编号字典序保证结果可复现。
    best_key=None
    best_members=()
    n=len(candidates)
    for size in range(n,0,-1):
        for combo in combinations(range(n),size):
            if any((candidates[i].identity,candidates[j].identity) in conflicts
                   for i,j in combinations(combo,2)):
                continue
            members=tuple(candidates[k].identity for k in combo)
            weight=sum(candidates[k].seen_px for k in combo) if objective=="area" else size
            value=(weight,tuple(-ord(ch) for ch in ",".join(members)))
            if best_key is None or value>best_key:
                best_key=value
                best_members=members
    return list(best_members)


def _paint(tile,candidates,selected,conflicts):
    frame=as_rgba(tile.raw,tile.raw_support).convert("RGBA")
    overlay=Image.new("RGBA",frame.size)
    sheet=np.zeros((*tile.shape,4),dtype=np.uint8)
    missing_mask=~tile.where
    sheet[missing_mask]=(*MISSING,150)
    chosen=set(selected)
    for item in candidates:
        span=np.s_[item.rect.top-tile.region.top:item.rect.bottom-tile.region.top,
                   item.rect.left-tile.region.left:item.rect.right-tile.region.left]
        tint=CHOSEN if item.identity in chosen else (REJECTED if item.coverage>0 else CANDIDATE)
        sheet[span][item.planned]=(*tint,96)
    overlay=Image.alpha_composite(overlay,Image.fromarray(sheet))
    diagram=Image.alpha_composite(frame,overlay)
    pen=ImageDraw.Draw(diagram)
    for item in candidates:
        box=(item.rect.left-tile.region.left,item.rect.top-tile.region.top,
             item.rect.right-tile.region.left-1,item.rect.bottom-tile.region.top-1)
        color="#6fd09c" if item.identity in chosen else "#e08a76"
        pen.rectangle(box,outline=color,width=2)
        pen.text((box[0]+2,box[1]+1),item.label[:18],font=font(11),
                 fill=color,stroke_width=1,stroke_fill=(30,40,34,230))
    if conflicts:
        pen.text((8,8),f"实拍冲突轮廓对 {len(conflicts)} 组 · 采用 {len(selected)} 条",
                 font=font(13),fill="#f3e6c2",stroke_width=1,stroke_fill=(30,40,34,235))
    return diagram


def _table(rows,selected,conflicts,unit_area):
    buffer=StringIO(newline="")
    writer=csv.writer(buffer)
    writer.writerow(["mark id","label","material","planned px","observed px","missing px","coverage",
                     "adopted",f"observed area {unit_area[0]}","conflict partners"])
    chosen=set(selected)
    partners={}
    for a,b in conflicts:
        partners.setdefault(a,[]).append(b)
        partners.setdefault(b,[]).append(a)
    for item in rows:
        writer.writerow([item.identity,item.label,item.material,item.planned_px,item.seen_px,
                         item.unseen_px,item.coverage,item.identity in chosen,
                         round(item.seen_px*unit_area[1],6) if unit_area[1] is not None else None,
                         "|".join(sorted(partners.get(item.identity,[])))])
    return Export(buffer.getvalue().encode(),"text/csv","outline-consensus.csv","重叠轮廓去重候选与采用情况")


def consensus(view: View,args: dict) -> Reading:
    plan=ConsensusPlan.read(args,view)
    tile=view.plane(plan.selection)
    candidates,all_marks=_candidates(view,tile,plan)
    need(len(all_marks)>=2,"至少需要两条候选颗粒轮廓")
    conflicts={}
    for a,b in combinations(candidates,2):
        overlap=_conflict(a,b)
        if overlap>0:
            conflicts[(a.identity,b.identity)]=overlap
    selected=_independent_set(candidates,conflicts,plan.objective)
    chosen=[item for item in candidates if item.identity in selected]
    calibration=view.calibration()
    unit_area=("um2",abs(calibration.transform.determinant()) if calibration else None)
    objective_label=dict(OBJECTIVES)[plan.objective]
    total_seen=sum(item.seen_px for item in chosen)
    total_planned=sum(item.planned_px for item in chosen)
    report={"scope":tile.region.serial(),"objective":plan.objective,"objective_label":objective_label,
            "cap":plan.cap,"minimum_coverage":plan.minimum_coverage,
            "calibration_unit":"um" if calibration else "px",
            "candidate_total":len(all_marks),"eligible":len(candidates),
            "dropped_coverage":[item.identity for item in all_marks
                                if item.coverage<plan.minimum_coverage or item.seen_px==0],
            "adopted_count":len(selected),"adopted_marks":selected,
            "adopted_observed_px":total_seen,"adopted_planned_px":total_planned,
            "adopted_observed_area":round(total_seen*unit_area[1],6) if unit_area[1] is not None else None,
            "conflict_pairs":[{"one":a,"two":b,"shared_observed_px":overlap}
                              for (a,b),overlap in sorted(conflicts.items())],
            "candidates":[{"id":item.identity,"material":item.material,
                           "rect":item.rect.serial(),"planned_px":item.planned_px,
                           "observed_px":item.seen_px,"missing_px":item.unseen_px,
                           "coverage":item.coverage,"adopted":item.identity in selected}
                          for item in candidates]}
    image=_paint(tile,candidates,selected,conflicts)
    return Reading(report,{"image":Export.image(image,"outline-consensus.png","去重后采用的颗粒轮廓"),
                           "table":_table(candidates,selected,conflicts,unit_area)})
