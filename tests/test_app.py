import io
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "flask_app"))

import app as web  # noqa: E402
from services import prediction_service as service  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "UPLOAD_FOLDER", tmp_path / "uploads")
    monkeypatch.setattr(web, "OUTPUT_FOLDER", tmp_path / "outputs")
    monkeypatch.setattr(web, "SAMPLES_FOLDER", tmp_path / "samples")
    for name in ("uploads", "outputs", "samples"):
        (tmp_path / name).mkdir()
    return web.app.test_client()


def picture(kind="JPEG"):
    pixels = np.random.default_rng(0).integers(0, 255, (450, 600, 3), np.uint8)
    data = io.BytesIO()
    Image.fromarray(pixels).save(data, kind)
    data.seek(0)
    return data


def post(client, data, name):
    return client.post("/predict", data={"image": (data, name)}, content_type="multipart/form-data",
                       follow_redirects=True).get_data(as_text=True)


@pytest.mark.parametrize("page", ["/", "/about", "/documentation", "/help", "/shap-evidence"])
def test_pages_load(client, page):
    assert client.get(page).status_code == 200


def test_upload_gives_a_report_with_disclosed_limits(client):
    page = post(client, picture(), "lesion.jpg")
    assert "Lesion Analysis Report" in page or "Analysis Not Displayed" in page
    assert len(list(web.UPLOAD_FOLDER.iterdir())) == 1


def test_bad_uploads_are_refused(client):
    assert "Unsupported file type" in post(client, io.BytesIO(b"x"), "notes.txt")
    assert "could not be analysed" in post(client, io.BytesIO(b"not an image"), "fake.jpg")
    assert "No image file was uploaded" in client.post("/predict", follow_redirects=True).get_data(as_text=True)


def test_demo_mode_blocks_uploads_and_allows_only_samples(client, monkeypatch):
    monkeypatch.setattr(web, "DEMO_MODE", True)
    (web.SAMPLES_FOLDER / "ISIC_1.jpg").write_bytes(picture().getvalue())
    assert "ISIC_1.jpg" in client.get("/").get_data(as_text=True)
    assert "Uploads are turned off" in post(client, picture(), "mine.jpg")
    assert not list(web.UPLOAD_FOLDER.iterdir())
    bad = client.post("/sample", data={"sample": "../../config.py"}, follow_redirects=True)
    assert "choose one of the sample images" in bad.get_data(as_text=True)
    good = client.post("/sample", data={"sample": "ISIC_1.jpg"})
    assert good.status_code == 200 and "Report" in good.get_data(as_text=True)


def test_old_files_are_deleted(client):
    old, new, keep = (web.UPLOAD_FOLDER / n for n in ("old.jpg", "new.jpg", ".gitkeep"))
    for path in (old, new, keep):
        path.write_bytes(b"x")
    past = time.time() - 7200
    os.utime(old, (past, past))
    os.utime(keep, (past, past))
    web.remove_old_files()
    assert not old.exists() and new.exists() and keep.exists()


def test_model_output_is_a_probability_distribution():
    p = service.model.predict(np.zeros((1, 224, 224, 3), np.float32), verbose=0)[0]
    assert p.shape == (7,) and abs(p.sum() - 1) < 1e-4
    assert service.get_last_conv_layer_name() == {"v1.0": "Conv_1", "v2.0": "top_conv"}[service.MODEL_INFO["version"]]


@pytest.mark.parametrize("top, second, hidden", [(.35, .10, True), (.44, .40, True), (.44, .30, False), (.60, .20, False)])
def test_safeguard_boundaries(top, second, hidden):
    import pandas as pd
    rows = pd.DataFrame({"class_code": ["nv", "mel"], "probability": [top, second]})
    assert service.generate_input_suitability_warning(rows)["input_warning"] is hidden


def scores(**known):
    import pandas as pd
    rows = [{"class_code": c, "class_name": c, "probability": known.get(c, 0.0)} for c in service.CLASS_NAMES]
    return pd.DataFrame(rows).sort_values("probability", ascending=False).reset_index(drop=True)


@pytest.mark.parametrize("mel, warned", [(.25, True), (.2009, True), (.19, False)])
def test_melanoma_check_warns_when_melanoma_is_not_the_top_prediction(monkeypatch, mel, warned):
    monkeypatch.setitem(service.MODEL_INFO, "melanoma_threshold", 0.2009)
    table = scores(nv=1 - mel, mel=mel)
    assert service.melanoma_check(table) is warned
    flags = " ".join(service.generate_decision_support_flags(table)["flags"])
    assert ("Melanoma check triggered" in flags) is warned


def test_a_hidden_result_still_shows_the_melanoma_check(client, monkeypatch):
    real = service.model.predict
    fake = np.array([[.10, .10, .14, .02, .30, .32, .02]], np.float32)
    monkeypatch.setattr(service.model, "predict", lambda *a, **k: fake)
    monkeypatch.setitem(service.MODEL_INFO, "melanoma_threshold", 0.2009)
    page = post(client, picture(), "lesion.jpg")
    monkeypatch.setattr(service.model, "predict", real)
    assert "Analysis Not Displayed" in page and "A hidden result is not reassurance" in page


def test_the_page_names_the_model_that_ran(client):
    page = client.get("/about").get_data(as_text=True)
    assert service.MODEL_INFO["name"] in page


def test_demo_samples_follow_the_fixed_rule():
    import csv
    sys.path.insert(0, str(ROOT / "scripts"))
    from fetch_demo_samples import SAMPLES, choose
    with (ROOT / "outputs/splits/test_metadata.csv").open(newline="", encoding="utf-8-sig") as f:
        assert choose(csv.DictReader(f)) == SAMPLES
