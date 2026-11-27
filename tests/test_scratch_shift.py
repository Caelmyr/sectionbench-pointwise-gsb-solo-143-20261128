#!/usr/bin/env python3 -I
"""同场刻痕平移配准的求解器与端到端验证。

直接运行：python3 -I tests/test_scratch_shift.py
（-I 保持隔离模式；依赖在非标准 site-packages 时按本机环境显式注入，
测试文件自身不放在 sections 包内，避免被当作受信代码自动加载。）
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

for _candidate in ("/opt/pointwise-env/site-packages",):
    if Path(_candidate).is_dir() and _candidate not in sys.path:
        sys.path.insert(0, _candidate)
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
from PIL import Image

from sections.common import Problem
from sections.registration import (
    ScratchPlan,
    _candidate_edges,
    _solve_translation,
    scratch_point_check,
    scratch_shift,
)
from sections.raster import encode_png
from sections.store import Store
from sections.workspace import Workspace


WIDTH, HEIGHT = 220, 160


def make_png(with_hole: bool = False) -> bytes:
    rng = np.random.default_rng(7)
    rgb = rng.integers(40, 200, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    alpha = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    if with_hole:
        alpha[40:70, 120:150] = 0  # 复扫缺区
    image = Image.fromarray(np.dstack((rgb, alpha)), "RGBA")
    return encode_png(image)


def new_workspace() -> tuple[Workspace, str, str, str]:
    place = tempfile.mkdtemp(prefix="sectionbench-test-")
    space = Workspace(Store(Path(place)))
    slide = space.slide_create({"inventory": "T-1", "title": "测试片", "material": "砂岩",
                                "description": "", "thickness": 30})
    first = space.upload(slide["id"], make_png(False), "first.png",
                         {"title": "首扫", "lighting": "ppl", "angle": 0, "field": "A1",
                          "objective": 10, "note": ""}, 0)
    second = space.upload(slide["id"], make_png(True), "second.png",
                          {"title": "复扫", "lighting": "ppl", "angle": 0, "field": "A1",
                           "objective": 10, "note": ""}, 0)
    return space, slide["id"], first["id"], second["id"]


def plan(first_points, second_points, **overrides):
    args = {"dx_min": -60, "dx_max": 60, "dy_min": -60, "dy_max": 60,
            "pair_tolerance": 3, "minimum_pairs": 2,
            "first_points": [{"point": p} for p in first_points],
            "second_points": [{"point": p} for p in second_points]}
    args.update(overrides)
    return args


def solve(space, first_id, second_id, args):
    view_a = space.view(first_id)
    view_b = space.view(second_id)
    cfg = ScratchPlan.read(args, view_a, view_b)
    edges = _candidate_edges(cfg)
    matched, shift, worst = _solve_translation(cfg, edges)
    return cfg, matched, shift, worst


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    print(f"  ok - {name}")


def test_basic_recovery():
    print("test_basic_recovery")
    space, _, a, b = new_workspace()
    # 真实平移 (5.2, -3.7)，第二组点带量点扰动
    first = [(20, 30), (60, 80), (110, 50), (150, 120)]
    second = [(25.3, 26.2), (65.1, 76.4), (115.4, 46.1), (155.0, 116.5)]
    cfg, matched, shift, worst = solve(space, a, b, plan(first, second))
    check("四个刻痕全部配对", len(matched) == 4)
    check("平移落在实测位移之间", min(e.dx for e in matched) <= shift[0] <= max(e.dx for e in matched))
    check("平移落在实测位移之间(dy)", min(e.dy for e in matched) <= shift[1] <= max(e.dy for e in matched))
    check("最差单轴偏差不超过容差", worst <= cfg.tolerance + 1e-9)
    check("每个首扫刻痕只参与一对", len({e.a for e in matched}) == len(matched))
    check("每个复扫刻痕只参与一对", len({e.b for e in matched}) == len(matched))


def test_one_to_one_and_max_count():
    print("test_one_to_one_and_max_count")
    space, _, a, b = new_workspace()
    # 两个首扫点都能配上同一个复扫点，另外还有各自独立的复扫点；应选两条独立配对
    first = [(20, 20), (100, 100)]
    second = [(22, 21), (23, 22), (102, 101)]
    cfg, matched, shift, worst = solve(space, a, b, plan(first, second, minimum_pairs=1))
    check("一一匹配给出两条配对", len(matched) == 2)
    check("复扫刻痕不重复", len({e.b for e in matched}) == 2)


def test_shift_limits_exclude_pairs():
    print("test_shift_limits_exclude_pairs")
    space, _, a, b = new_workspace()
    first = [(20, 20), (30, 30)]
    # 实测位移约 80px，超出 ±60 的平移范围
    second = [(100, 20), (110, 30)]
    try:
        solve(space, a, b, plan(first, second))
    except Problem as exc:
        check("超范围时报找不到可用配对", "找不到可用配对" in str(exc))
    else:
        raise AssertionError("应当因平移范围失败")


def test_minimum_pairs_not_met():
    print("test_minimum_pairs_not_met")
    space, _, a, b = new_workspace()
    first = [(20, 20), (30, 30)]
    second = [(22, 21), (90, 90)]  # 第二个点对不上
    try:
        solve(space, a, b, plan(first, second, minimum_pairs=2))
    except Problem as exc:
        check("配对不足时提示", "找不到可用配对" in str(exc))
    else:
        raise AssertionError("应当因最少配对数失败")


def test_minimax_prefers_smaller_worst_error():
    print("test_minimax_prefers_smaller_worst_error")
    space, _, a, b = new_workspace()
    # 首扫两个刻痕；复扫三个候选：B0/B1 与首扫近似同移（偏差小），B2 让第二刻痕产生大平移。
    # 候选平移 (5,2) 可同时配上两对且偏差小；(18,2) 只能配上一条，因此最优应保留两对、偏差小。
    first = [(20, 20), (120, 20)]
    second = [(25, 22), (125, 22), (138, 22)]
    cfg, matched, shift, worst = solve(space, a, b, plan(first, second, minimum_pairs=2,
                                                          pair_tolerance=4))
    check("保留配对数达到最多", len(matched) == 2)
    check("选用偏差小的平移", abs(shift[0] - 5) <= 1e-9 and abs(shift[1] - 2) <= 1e-9)
    check("最差偏差被压到较小水平", worst <= 2.0 + 1e-9)
    for edge in matched:
        check("逐轴残差不超过容差",
              abs(shift[0] - edge.dx) <= cfg.tolerance + 1e-9
              and abs(shift[1] - edge.dy) <= cfg.tolerance + 1e-9)
    check("每个刻痕只参与一对", len({e.a for e in matched}) == len({e.b for e in matched}) == 2)


def test_duplicate_points_rejected():
    print("test_duplicate_points_rejected")
    space, _, a, b = new_workspace()
    args = plan([(20, 20), (20, 20)], [(21, 21), (22, 22)])
    view_a, view_b = space.view(a), space.view(b)
    try:
        ScratchPlan.read(args, view_a, view_b)
    except Problem as exc:
        check("重复刻痕点被拒", "不能重复" in str(exc))
    else:
        raise AssertionError("重复点应当被拒绝")


def test_end_to_end_and_probe_states():
    print("test_end_to_end_and_probe_states")
    space, slide, a, b = new_workspace()
    first = [(20, 30), (60, 80), (110, 50)]
    second = [(25.3, 26.2), (65.1, 76.4), (115.4, 46.1)]
    args = plan(first, second)
    args["other"] = b
    args["title"] = "刻痕平移成果"
    saved = space.analysis(a, "scratch-shift", args, True)
    result_id = saved["result"]["id"]
    payload = space.db.result(result_id)["payload"]
    check("成果记录采用配对数", payload["accepted_pairs"] == 3)
    check("成果含每轴位移上下界", "displacement_bounds" in payload)
    check("成果附件含配对图", "image" in saved["result"]["assets"])

    views = space._snapshot_views(space.db.result(result_id)["sources"])
    main, repeat = views[a], views[b]

    # 1) 普通区域：范围全部落在实拍区 -> observed
    answer, artwork = scratch_point_check(main, repeat, payload, {"point": (30, 30)})
    check("普通区域全部有证", answer["state"] == "observed")
    check("标注图尺寸与复扫一致", artwork.size == repeat.size)
    check("范围像素计数一致", answer["observed_pixels"] == answer["search_pixels"])

    # 2) 搜索范围跨缺区 (复扫缺区 x 120..149, y 40..69) -> partial
    #    点 (115,44) 的落点范围约 x 120..121、y 40..41，x=120 一列在缺区内、x=121 同在缺区，
    #    故改取点 (114,44)：范围 x 119..120，x=119 实拍、x=120 缺区 -> partial
    partial, _ = scratch_point_check(main, repeat, payload, {"point": (114, 44)})
    check("跨缺区标部分缺证", partial["state"] == "partial")
    check("部分缺证时拍到数少于范围数", partial["observed_pixels"] < partial["search_pixels"])
    check("部分缺证仍有部分实拍", partial["observed_pixels"] > 0)

    # 3) 回查经 workspace 写入临时标注图
    probe = space.result_probe(result_id, {"point": [114, 44]})
    check("回查带标注图摘要", probe["mark_image"]["digest"])
    raw = space.db.blobs.get(probe["mark_image"]["digest"])
    check("临时标注图是 PNG", raw.startswith(b"\x89PNG\r\n\x1a\n"))

    # 4) 范围整体落在照片外 -> no_source
    edge_answer, _ = scratch_point_check(main, repeat, payload, {"point": (WIDTH - 2, HEIGHT - 2)})
    check("越界范围判无证", edge_answer["state"] == "no_source")

    # 5) 重算应与保存时一致
    replay = space.replay(result_id)
    check("按保存资料可重算且一致", replay["reproduced"] and not replay["differences"])


def test_full_measurement_reading_shape():
    print("test_full_measurement_reading_shape")
    space, _, a, b = new_workspace()
    first = [(20, 30), (60, 80)]
    second = [(25.3, 26.2), (65.1, 76.4)]
    args = plan(first, second)
    args["other"] = b
    reading = scratch_shift(space.view(a), space.view(b), args)
    check("Reading 报告方法名", reading.report["method"] == "scratch_translation")
    check("Reading 含两个附件", set(reading.outputs) == {"image", "pairs"})
    check("配对 CSV 有内容", reading.outputs["pairs"].data.startswith(b"pair,"))


if __name__ == "__main__":
    test_basic_recovery()
    test_one_to_one_and_max_count()
    test_shift_limits_exclude_pairs()
    test_minimum_pairs_not_met()
    test_minimax_prefers_smaller_worst_error()
    test_duplicate_points_rejected()
    test_end_to_end_and_probe_states()
    test_full_measurement_reading_shape()
    print("\n全部通过")
