import io
import json
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from app import database
from src.settings import RGB_MODEL_DIR


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_real_meal_upload_edit_save_and_reload(fmt, monkeypatch, tmp_path):
    if not (RGB_MODEL_DIR / "calibration.json").exists():
        pytest.skip("Train and calibrate the RGB model first")
    torch.set_num_threads(4)
    monkeypatch.setattr(database, "DB", tmp_path / "meals.sqlite3")
    image_file = Path(pd.read_csv("data/processed/test.csv").iloc[100].rgb_path)
    payload = io.BytesIO()
    with Image.open(image_file) as image:
        image.convert("RGB").save(payload, format=fmt)
    payload.name = "meal.jpg" if fmt == "JPEG" else "meal.png"
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: payload)
    app = AppTest.from_file("app/main.py", default_timeout=40).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert len(app.session_state["meal"]["scores"]) == 100
    app.radio[0].set_value("Ingredients").run()
    app.text_input[0].set_value("cottage cheese")
    app.button[0].click().run()
    app.radio[0].set_value("Nutrition").run()
    app.number_input[0].set_value(100.)
    app.button[0].click().run()
    calories = next(field for field in app.number_input if field.label == "Energy (kcal)")
    calories.set_value(120.)
    app.button[-1].click().run()
    assert not app.exception
    entries = database.all_meals()
    assert len(entries) == 1
    result = json.loads(entries[0][2])
    assert result["ingredients"] == ["cottage cheese"]
    assert result["values"]["热量 (kcal)"] == 120.
    reopened = AppTest.from_file("app/main.py", default_timeout=40).run()
    reopened.radio[0].set_value("Meal history").run()
    assert not reopened.exception and reopened.metric[0].value == "120 kcal"


def test_invalid_image_gets_readable_error(monkeypatch):
    invalid = io.BytesIO(b"not an image")
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: invalid)
    app = AppTest.from_file("app/main.py").run()
    assert not app.exception and "Could not read this image" in app.error[0].value


def test_blank_image_abstains(monkeypatch):
    if not (RGB_MODEL_DIR / "calibration.json").exists():
        pytest.skip("Train and calibrate the RGB model first")
    torch.set_num_threads(4)
    payload = io.BytesIO()
    Image.new("RGB", (224, 224)).save(payload, format="PNG")
    payload.name = "blank.png"
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: payload)
    app = AppTest.from_file("app/main.py", default_timeout=40).run()
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state["meal"]["original_values"] is None
    assert app.warning
