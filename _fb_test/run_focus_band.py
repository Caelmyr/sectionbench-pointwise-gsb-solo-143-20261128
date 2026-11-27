import sys
sys.path.insert(0, "/workspace")
sys.path.append("/opt/pointwise-env/site-packages")

import numpy as np
from pathlib import Path
import shutil
from PIL import Image
from scipy.ndimage import gaussian_filter

from sections.store import Store
from sections.workspace import Workspace
from sections.raster import encode_png
from sections.common import Problem
from sections.geometry import Point
from sections import focus_band

W, H = 480, 200
PANES = 4
PW = W // PANES
rng = np.random.default_rng(7)


def base_texture():
    xx = np.arange(W)[None, :]
    yy = np.arange(H)[:, None]
    stripes = 45 * np.sin(xx / 2.0) + 22 * np.sin(yy / 2.3)
    gray = np.clip(128 + stripes, 0, 255)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    # real brightness step at x=250 (crosses pane W2/W3 seam at x=240 region)
    rgb[:, 250:, :] = np.clip(rgb[:, 250:, :] + 90, 0, 255)
    alpha = np.full((H, W), 255, dtype=np.uint8)
    return rgb.astype(np.uint8), alpha


def make_frame(name, blur_map, transparent_box=None):
    rgb0, alpha0 = base_texture()
    rgb = rgb0.copy()
    alpha = alpha0.copy()
    for p in range(PANES):
        x0, x1 = p * PW, (p + 1) * PW
        sig = blur_map[p]
        if sig > 0.05:
            rgb[:, x0:x1] = np.clip(gaussian_filter(rgb0[:, x0:x1].astype(np.float32),
                                                    (sig, sig, 0)), 0, 255).astype(np.uint8)
    if transparent_box:
        l, t, r, b = transparent_box
        alpha[t:b, l:r] = 0
    return encode_png(Image.fromarray(np.dstack([rgb, alpha]), "RGBA"))


def main():
    data = Path("/tmp/fb_data")
    shutil.rmtree(data, ignore_errors=True)
    store = Store(data)
    ws = Workspace(store)
    slide = ws.slide_create({"inventory": "FB-1", "title": "焦高带测试",
                             "material": "测试岩性", "description": "synthetic", "thickness": 30})
    sid = slide["id"]

    # Reference (main) frame: fully covered, sharp only in W1.
    ref = [("a-z0", 0.0, [0.4, 1.6, 1.6, 1.6], None)]
    # Peer focus frames: each is sharp in its own pane. z12 has a real missing-evidence hole
    # in W3 (used by the seam no-evidence test) and z8 a hole in W4 (used by the gap test).
    peer_specs = [
        ("a-z4", 4.0, [3.2, 0.3, 3.2, 3.2], None),
        ("a-z8", 8.0, [3.2, 3.2, 0.3, 3.2], (410, 70, 460, 130)),
        ("a-z12", 12.0, [3.2, 3.2, 3.2, 0.3], (255, 90, 262, 110)),
    ]
    # Group B (steady): includes one frame (b-z16) sharp across every pane.
    specs_b = [
        ("b-z0", 0.0, [1.6, 1.6, 1.6, 1.6], None),
        ("b-z8", 8.0, [3.0, 3.0, 0.3, 3.0], None),
        ("b-z16", 16.0, [0.4, 0.4, 0.4, 0.4], None),
    ]

    def upload(specs):
        out = []
        for title, depth, blur, box in specs:
            rec = ws.upload(sid, make_frame(title, blur, box), f"{title}.png",
                            {"title": title, "lighting": "ppl", "angle": 0, "field": "A1",
                             "objective": 10, "note": "synthetic focus frame"}, 0)
            out.append((rec["id"], depth, title))
        return out

    main_scan = upload(ref)[0][0]
    peers = upload(peer_specs)
    scans = [(main_scan, 0.0, "a-z0")] + peers
    scans_b = upload(specs_b)
    frames = [{"scan": s, "depth": d, "offset": [0, 0]} for s, d, _ in scans]
    frames_b = [{"scan": s, "depth": d, "offset": [0, 0]} for s, d, _ in scans_b]
    region = {"left": 0, "top": 0, "right": W, "bottom": H}
    base_args = {"frames": frames, "region": region, "panes": PANES,
                 "minimum_visible": 0.75, "filter": 1.1, "metric": "gradient"}

    def run(obj, frame_list=None, used=None, **extra):
        args = dict(base_args)
        if frame_list is not None:
            args["frames"] = frame_list
        args["objective"] = obj
        args.update(extra)
        used_scans = used if used is not None else scans
        reading = focus_band.focus_band(ws.view(main_scan),
                                        ws.views([s for s, _, _ in used_scans]), args)
        return args, reading

    print("=== 1) SHARPNESS mode picks the sharp frame for every pane ===")
    args, rd = run("sharpness", threshold=0.02, max_depth_step=8)
    rep = rd.report
    chain = [(c["pane"], c["depth_um"]) for c in rep["selection_chain"]]
    print("chain:", chain)
    print("switches:", rep["layer_switches"], "total sharpness:", rep["total_sharpness"])
    print("seams:", [(s["between"], s["left_depth_um"], s["right_depth_um"], s["within_limit"])
                     for s in rep["seams"]])
    grid = rep["sharpness_grid"]
    for fi, row in enumerate(grid):
        print(" frame", scans[fi][1], "um:", [(c["pane"], round(c["rms"], 4), c["eligible"]) for c in row])
    expect_depths = [0.0, 4.0, 8.0, 12.0]
    assert [c["depth_um"] for c in rep["selection_chain"]] == expect_depths, "sharpness chain mismatch"
    assert rep["layer_switches"] == 3
    assert all(s["within_limit"] for s in rep["seams"])
    img = rd.outputs["image"]
    assert img.mime == "image/png"
    print("band image bytes:", len(img.data), "size:", rep["band_size"])
    assert rep["band_size"] == [W, H]

    print("=== 2) STEADY mode prefers a single layer when one frame is sharp everywhere ===")
    args2, rd2 = run("steady", frame_list=frames_b, used=scans_b, threshold=0.02, max_depth_step=8)
    rep2 = rd2.report
    chain2 = [(c["pane"], c["depth_um"]) for c in rep2["selection_chain"]]
    print("chain:", chain2, "switches:", rep2["layer_switches"])
    assert rep2["layer_switches"] == 0, "steady mode should keep one layer"
    chosen_depths = {c["depth_um"] for c in rep2["selection_chain"]}
    assert len(chosen_depths) == 1, "all panes must use the same layer"

    print("=== 3) impossible band: threshold too high ===")
    try:
        run("sharpness", threshold=0.49)
        raise AssertionError("expected Problem for impossible band")
    except Problem as exc:
        print("blocked message:", str(exc))
        assert "拼不出连续一排" in str(exc)

    print("=== 4) sharpness gate forces a layer jump; tight depth limit flags the seam ===")
    # At threshold 0.04 the reference z0 (W4 rms ~0.033) and middle frames cannot serve W4;
    # only z12 (W4 rms ~0.045) can. The chain must therefore jump to depth 12, and a 2 um
    # limit marks that jump out-of-range while still completing the band for review.
    args4, rd4 = run("sharpness", threshold=0.04, max_depth_step=2)
    rep4 = rd4.report
    print("chain4:", [(c["pane"], c["depth_um"]) for c in rep4["selection_chain"]])
    print("gaps:", [(s["depth_gap_um"], s["within_limit"]) for s in rep4["seams"]])
    assert rep4["selection_chain"][-1]["depth_um"] == 12.0
    assert any(s["within_limit"] is False for s in rep4["seams"])
    assert rep4["complete"] is True

    print("=== 5) save result + replay ===")
    saved = ws.analysis(main_scan, "focus-band", {**args, "threshold": 0.02, "max_depth_step": 8}, True)
    rid = saved["result"]["id"]
    replay = ws.replay(rid)
    print("reproduced:", replay["reproduced"], "diffs:", replay["differences"])
    assert replay["reproduced"] is True
    assert replay["image_content_equal"]

    print("=== 6) result probe maps band point back to the original frame coordinates ===")
    # band x=400 sits in pane W4 (band x 360..480); local x within the pane is 400-360=40,
    # and the strip scope starts at original x=0, so the native coordinate is x=40.
    ans = ws.result_probe(rid, {"point": [400, 100]})
    print("probe:", ans)
    assert ans["scan"] == scans[3][0]
    assert abs(ans["original"]["x"] - 40) < 1e-9 and abs(ans["original"]["y"] - 100) < 1e-9
    ans0 = ws.result_probe(rid, {"point": [50, 100]})
    assert ans0["scan"] == scans[0][0]
    assert abs(ans0["original"]["x"] - 50) < 1e-9

    print("=== 7) seam-check where no real brightness step -> needs-review ===")
    payload = rep
    band_ref = {k: payload[k] for k in ("frames", "seams", "band_size", "scope")}
    # seam 0 joins W1 (z0) and W2 (z4) at band x=120, far from the brightness step at x=250
    seam_args = {"band_result": band_ref, "frames": frames,
                 "points": [[95, 100], [150, 100]], "seam": 0, "min_delta": 0.10}
    sc = focus_band.seam_check(ws.view(main_scan), ws.views([s for s, _, _ in scans]), seam_args)
    print("verdict:", sc.report["verdict"], "reasons:", sc.report["review_reasons"])
    print(" left delta:", sc.report["left_frame"]["delta_b_minus_a"],
          "right delta:", sc.report["right_frame"]["delta_b_minus_a"],
          "dirs:", sc.report["left_frame"]["direction"], sc.report["right_frame"]["direction"])
    assert sc.report["verdict"] == "needs-review"

    print("=== 8) seam-check around the real brightness step (x=250) -> confirmed ===")
    # seam 1 (W2/W3 boundary x=240): left adopted frame z4, right adopted frame z8.
    seam_args2 = {"band_result": band_ref, "frames": frames,
                  "points": [[232, 100], [258, 100]], "seam": 1, "min_delta": 0.10}
    sc2 = focus_band.seam_check(ws.view(main_scan), ws.views([s for s, _, _ in scans]), seam_args2)
    print("verdict:", sc2.report["verdict"], "reasons:", sc2.report["review_reasons"])
    print(" left:", sc2.report["left_frame"]["scan"], sc2.report["left_frame"]["delta_b_minus_a"],
          sc2.report["left_frame"]["direction"])
    print(" right:", sc2.report["right_frame"]["scan"], sc2.report["right_frame"]["delta_b_minus_a"],
          sc2.report["right_frame"]["direction"])
    assert sc2.report["verdict"] == "confirmed", sc2.report["review_reasons"]
    assert sc2.report["same_direction"] and sc2.report["both_meet_min_delta"]

    print("=== 9) seam-check min delta too high -> needs-review ===")
    seam_args3 = dict(seam_args2)
    seam_args3["min_delta"] = 0.60
    sc3 = focus_band.seam_check(ws.view(main_scan), ws.views([s for s, _, _ in scans]), seam_args3)
    print("verdict:", sc3.report["verdict"], "reasons:", sc3.report["review_reasons"])
    assert sc3.report["verdict"] == "needs-review"

    print("=== 10) seam-check missing evidence in one original -> needs-review ===")
    # frame z12 has transparent box (255..268, 90..110); point_b (258,100) hits it.
    # seam index 2 joins W3 (z8) and W4 (z12).
    seam_args4 = {"band_result": band_ref, "frames": frames,
                  "points": [[350, 100], [258, 100]], "seam": 2, "min_delta": 0.10}
    sc4 = focus_band.seam_check(ws.view(main_scan), ws.views([s for s, _, _ in scans]), seam_args4)
    print("verdict:", sc4.report["verdict"], "reasons:", sc4.report["review_reasons"])
    print(" right points evidence:", [p["evidence"] for p in sc4.report["right_frame"]["points"]])
    assert sc4.report["verdict"] == "needs-review"
    assert any("缺证" in r for r in sc4.report["review_reasons"])

    print("\nALL FOCUS-BAND ASSERTIONS PASSED")


if __name__ == "__main__":
    main()
