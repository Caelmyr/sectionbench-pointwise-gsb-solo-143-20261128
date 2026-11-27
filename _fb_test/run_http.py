import sys
sys.path.insert(0, "/workspace")
sys.path.append("/opt/pointwise-env/site-packages")

import os
import shutil
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

_DATA = "/tmp/fb_http"
shutil.rmtree(_DATA, ignore_errors=True)
os.environ["SECTIONS_DATA"] = _DATA

import sections.web as webmod
from sections.raster import encode_png

W, H = 360, 160
PANES = 3
PW = W // PANES
rng = np.random.default_rng(11)


def make_frame(blur):
    xx = np.arange(W)[None, :]
    yy = np.arange(H)[:, None]
    stripes = 45 * np.sin(xx / 2.0) + 22 * np.sin(yy / 2.3)
    g = np.clip(128 + stripes, 0, 255)
    rgb = np.repeat(g[:, :, None], 3, axis=2).astype(np.uint8)
    out = rgb.copy()
    for p in range(PANES):
        x0, x1 = p * PW, (p + 1) * PW
        if blur[p] > 0.05:
            out[:, x0:x1] = np.clip(gaussian_filter(rgb[:, x0:x1].astype(np.float32),
                                                     (blur[p], blur[p], 0)), 0, 255).astype(np.uint8)
    return encode_png(Image.fromarray(out, "RGB"))


data = Path(_DATA)
app = webmod.app()
app.config.update(TESTING=True)
client = app.test_client()

# build a slide + three focus frames via API
r = client.post("/api/slides", json={"inventory": "HTTP-FB", "title": "http 焦高带",
                                    "material": "m", "description": "d", "thickness": 30})
assert r.status_code == 201, r.data
sid = r.get_json()["id"]

specs = [(0.0, [0.4, 1.6, 1.6]), (4.0, [3.0, 0.3, 3.0]), (8.0, [3.0, 3.0, 0.3])]
scan_ids = []
for depth, blur in specs:
    png = make_frame(blur)
    from io import BytesIO
    data_form = {"photo": (BytesIO(png), f"z{depth}.png"),
                 "title": f"z{depth}", "lighting": "ppl", "field": "A1",
                 "angle": "0", "objective": "10", "page": "0"}
    r = client.post(f"/api/slides/{sid}/views", data=data_form,
                    content_type="multipart/form-data")
    assert r.status_code == 201, r.data
    scan_ids.append(r.get_json()["id"])

main = scan_ids[0]
frames = [{"scan": s, "depth": d, "offset": [0, 0]} for s, (d, _) in zip(scan_ids, specs)]
body = {"frames": frames, "region": {"left": 0, "top": 0, "right": W, "bottom": H},
        "panes": PANES, "threshold": 0.02, "minimum_visible": 0.75, "max_depth_step": 8,
        "objective": "sharpness", "metric": "gradient", "save": False}
r = client.post(f"/api/views/{main}/analysis/focus-band", json=body)
assert r.status_code == 200, r.data
preview = r.get_json()
rep = preview["report"]
print("HTTP preview chain:", [(c["pane"], c["depth_um"]) for c in rep["selection_chain"]])
print("assets:", list(preview["temp_assets"].keys()))
assert rep["complete"] is True
assert set(preview["temp_assets"]) == {"image", "table"}

# save a result then probe it
body_save = dict(body)
body_save["save"] = True
r = client.post(f"/api/views/{main}/analysis/focus-band", json=body_save)
assert r.status_code == 201, r.data
rid = r.get_json()["result"]["id"]
r = client.post(f"/api/results/{rid}/point", json={"point": [300, 80]})
assert r.status_code == 200, r.data
print("HTTP probe:", r.get_json())

# seam-check via API using the saved report's seam geometry
seam = rep["seams"][1]
r = client.post(f"/api/views/{main}/analysis/seam-check", json={
    "frames": frames,
    "band_result": {"seams": rep["seams"], "band_size": rep["band_size"], "scope": rep["scope"]},
    "points": [[seam["band_x"] - 10, 80], [seam["band_x"] + 10, 80]], "seam": 1,
    "min_delta": 0.1, "save": False})
assert r.status_code == 200, r.data
sc = r.get_json()["report"]
print("HTTP seam-check verdict:", sc["verdict"], sc["review_reasons"])
assert sc["verdict"] in ("confirmed", "needs-review")

# impossible band returns a 422 Problem with the continuous-row message
bad = dict(body)
bad["threshold"] = 0.49
bad["save"] = False
r = client.post(f"/api/views/{main}/analysis/focus-band", json=bad)
print("impossible status:", r.status_code, r.get_json().get("error"))
assert r.status_code == 422 and "拼不出连续一排" in r.get_json()["error"]

print("\nHTTP SMOKE TEST PASSED")
