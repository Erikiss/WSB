"""The 3D / VR page's static contract and the two server additions it needs.

Offline; only the page, its script and the API are requested. The gestures were checked by hand in Chromium (mouse
drags and the ray path the controllers use) against neox-tiny and pythia-14m; no headset was available (NOTES.md).
"""
import re
import time

import pytest
from fastapi.testclient import TestClient

from wsbench.lang.parser import parse
from wsbench.lang.validate import validate
from wsbench.server.app import app


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("WSB_HOME", str(tmp_path))
    with TestClient(app) as test_client:
        yield test_client


def test_the_page_its_script_and_the_vendored_library_are_served(client):
    html = client.get("/vr")
    script = client.get("/static/vr.js").text
    assert html.status_code == 200 and '<script type="module" src="/static/vr.js">' in html.text
    assert 'href="/vr"' in client.get("/").text
    assert client.get("/static/three.min.js").status_code == 200
    assert "MIT License" in client.get("/static/three.LICENSE").text
    assert set(re.findall(r"\$\('([^']+)'\)", script)) <= set(re.findall(r'\bid="([^"]+)"', html.text))
    assert not re.findall(r"https?://", script + html.text)                  # nothing is loaded from another host


def test_models_lists_the_transformer_geometry(client):
    models = {m["name"]: m for m in client.get("/api/models").json()}
    assert models["neox-tiny"] == dict(name="neox-tiny", local=True, n_layers=4, n_heads=2, d=16, d_mlp=64)
    assert models["pythia-14m"]["n_layers"] == 6 and models["pythia-14m"]["n_heads"] == 4


def test_every_op_a_gesture_can_write_is_valid_wsl():
    ops = [
        "edit swap(L[1], L[2])", "edit delete(L[3])", "gauge permute(L[1].heads, perm([1, 0]))",
        "reparam fold_ln()", "reparam center_writers()", "reparam ln_to_rms()", "gauge rotate(resid, orth1)",
        "gauge rotate(resid, orth)", "edit rotate(resid, orth, layers=[0], embed=false, unembed=false)",
        "gauge scale(resid, 2)", "gauge permute(L[0].mlp, randperm)", "gauge rotate(L[0].mlp, orth)",
        "gauge scale(L[0].mlp, uniform(0.5, 2))", "gauge vo(L[0].H[1], gl)", "gauge qk(L[0].H[1], gl, dims=pass)",
    ]
    statements, errors = parse("model neox-tiny\n" + "\n".join(ops))
    assert not errors and not validate(statements) and len(statements) == len(ops)


def test_a_gesture_run_is_stored_with_source_vr(client):
    run_id = client.post("/api/run", json={"script": "model neox-tiny\nseed 0\nVR: edit swap(L[1], L[2])\n",
                                           "source": "vr"}).json()["run_id"]
    for _ in range(200):
        run = client.get(f"/api/runs/{run_id}").json()
        if run["status"] == "done":
            break
        time.sleep(0.05)
    assert run["source"] == "vr" and run["verdicts"][0]["status"] == "MEASURED"
    name = run["verdicts"][0]["metrics"]["changed_tensors"][0]["name"]
    view = client.get("/api/tensor", params=dict(run_id=run_id, line=3, name=name, which="diff", max=64)).json()
    assert view["name"] == name and view["data"]
