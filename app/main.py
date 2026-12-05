import hashlib
import io
from datetime import datetime
from uuid import uuid4
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from app.appearance import (apply_style, brand, example_plate, ingredient_chips,
                            open_page, page_heading)
from app.database import add
from app import database as db
from app.diet_pages import today_page, settings_page, assistant_page, photo as show_photo, split_names
from src.data.dataset import rgb_transform
from src.models.inference import has_image_detail, nutrition_supported
from src.models.multitask_model import MultiTaskModel
from src.nutrition.calculator import calculate, per_gram
from src.settings import RGB_CHECKPOINT

KEYS = db.KEYS
CHECKPOINT = RGB_CHECKPOINT
PAGES = ["Home", "Ingredients", "Nutrition", "Food diary", "AI meal assistant", "Meal history", "Settings"]
NAV_ICONS = dict(zip(PAGES, ["home", "restaurant", "tune", "calendar_today", "forum", "history", "settings"]))


def update_ingredients(meal, text):
    ingredients = split_names(text)
    if ingredients != meal["ingredients"]:
        meal["ingredients"] = ingredients
        if meal.pop("calculated", None) is not None:
            meal["revision"] = meal.get("revision", 0) + 1


def show_saved_meal(day):
    st.session_state.diary_day = day
    st.session_state.manual_date = day
    open_page("Food diary")


@st.cache_resource
def load(version):
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = MultiTaskModel(len(state["classes"]), pretrained=False).eval()
    model.load_state_dict(state["model"])
    return model, state


def predict(image):
    if not has_image_detail(image):
        return {}, None, .5
    model, state = load(CHECKPOINT.stat().st_mtime_ns)
    tf = rgb_transform(state.get("image_size", 224))
    with torch.inference_mode():
        a, b, embedding = model(tf(image).unsqueeze(0), return_embedding=True)
    probabilities = a[0].sigmoid()
    names = [state["names"].get(item, item) for item in state["classes"]]
    scores = dict(zip(names, probabilities.tolist()))
    threshold = state.get("threshold", .5)
    values = (b[0] * state["scale"] + state["center"]).clamp_min(0).tolist()
    supported = nutrition_supported(probabilities, embedding, state).item()
    return scores, values if supported else None, threshold


def main():
    st.set_page_config(page_title="NutriVision AI", page_icon="🥗", layout="wide")
    apply_style()
    brand()
    if st.session_state.get("navigation", "Home") not in PAGES:
        open_page("Home")
    with st.sidebar:
        page = st.radio("Navigation", PAGES, key="navigation", label_visibility="collapsed",
                        format_func=lambda name: f":material/{NAV_ICONS[name]}: {name}")
    if page in {"Food diary", "AI meal assistant", "Settings"}:
        {"Food diary": today_page, "AI meal assistant": assistant_page, "Settings": settings_page}[page]()
        return
    if page == "Home":
        page_heading("Log a meal", "Upload a photo, review the estimate, and save your meal.")
        upload, preview = st.columns([1, 1], gap="medium")
        with upload.container(key="upload_card"):
            st.subheader("Upload a meal photo")
            file = st.file_uploader("Choose a photo (JPG or PNG)", type=["jpg", "jpeg", "png"])
        if file is None:
            with preview:
                example_plate()
        else:
            payload = file.getvalue()
            try:
                with Image.open(io.BytesIO(payload)) as source:
                    if source.width * source.height > 20_000_000:
                        raise ValueError("Image exceeds 20 megapixels.")
                    image = ImageOps.exif_transpose(source).convert("RGB")
            except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
                st.error("Could not read this image. Choose a JPG or PNG up to 20 megapixels.")
                return
            digest = hashlib.sha256(payload).hexdigest()
            with preview:
                st.image(image, caption="Photo to analyze", use_container_width=True)
            with upload:
                if st.button("Analyze photo", icon=":material/search:", type="primary"):
                    scores, values, threshold = {}, None, .5
                    if CHECKPOINT.exists():
                        with st.spinner("Analyzing photo…"):
                            scores, values, threshold = predict(image)
                    st.session_state.meal = dict(filename=file.name, image=image, scores=scores,
                        original_values=values, threshold=threshold,
                        ingredients=[name for name, p in scores.items() if p >= threshold], digest=digest, draft_id=uuid4().hex)
                meal = st.session_state.get("meal")
                if meal and meal["digest"] == digest:
                    if meal["original_values"] is None:
                        st.warning("We couldn't estimate this meal reliably. Enter the values manually on the Nutrition page.")
                        st.button("Enter nutrition details", on_click=open_page, args=("Nutrition",))
                    else:
                        st.success("Analysis complete.")
                        st.button("Review your meal", on_click=open_page, args=("Nutrition",))
        st.html('<ol class="nv-steps"><li>Upload photo</li><li>Review estimate</li><li>Save meal</li></ol>')
        return
    if page == "Meal history":
        page_heading("Meal history", "Browse saved meals and nutrition trends by date.")
        records, totals_by_day = db.meal_history()
        if not records:
            st.info("Save your first meal to see your nutrition trends.")
            st.button("Log a meal", on_click=open_page, args=("Home",))
            return
        frame = pd.DataFrame([{**r["values"], "Date": r["eaten_at"][:10], "Time": r["eaten_at"][11:16],
                               "Meal type": r["meal_type"],
                               "Photo": "Manual entry" if r["filename"] == "手动记录" else r["filename"]} for r in records])
        dates = sorted(totals_by_day, reverse=True)
        date = st.selectbox("Date", ["All dates", *dates])
        filtered = frame if date == "All dates" else frame[frame["Date"] == date]
        daily = pd.DataFrame.from_dict(totals_by_day, orient="index").sort_index()
        daily.index.name = "Date"
        if date != "All dates":
            daily = daily.loc[[date]]
        with st.container(key="history_summary"):
            summary = st.columns(3)
        summary[0].metric("Total energy", f"{daily[KEYS[1]].sum():.0f} kcal", border=True)
        summary[1].metric("Meal records", len(filtered), border=True)
        summary[2].metric("Days logged", len(daily), border=True)
        energy, nutrients = st.columns(2)
        with energy.container(key="calorie_chart"):
            st.subheader("Daily energy")
            st.bar_chart(daily[KEYS[1]].rename(KEYS[1]), color="#347452", height=240)
        with nutrients.container(key="nutrient_chart"):
            st.subheader("Nutrient trends")
            st.line_chart(daily[KEYS[2:]], color=["#286448", "#aa6436", "#6854a0"], height=240)
        st.subheader("Meal records")
        st.dataframe(filtered, hide_index=True)
        for record in records:
            if date != "All dates" and record["eaten_at"][:10] != date:
                continue
            with st.expander(f"{record['eaten_at'][:16]} · {record['meal_type']} · Photo"):
                show_photo(record)
        return
    page_heading("Review ingredients" if page == "Ingredients" else "Review your meal",
                 "Check the photo and edit the suggested ingredients." if page == "Ingredients" else "Review and adjust the whole-plate estimate before saving.")
    meal = st.session_state.get("meal")
    if not meal:
        st.html('<div class="nv-empty"><h2>No meal to review</h2>'
                '<p>Upload and analyze a meal photo to see the results here.</p></div>')
        st.button("Upload photo", on_click=open_page, args=("Home",))
        return
    if page == "Ingredients":
        photo, details = st.columns([1, 1.3], gap="large")
        with photo.container(key="photo_card"):
            st.image(meal["image"], use_container_width=True)
        with details.container(key="ingredient_card"):
            st.subheader("Confirm ingredients")
            with st.form("ingredients"):
                edited = st.text_input("Ingredients (comma-separated)", ", ".join(meal["ingredients"]))
                if st.form_submit_button("Apply changes"):
                    update_ingredients(meal, edited)
            if meal["ingredients"]:
                ingredient_chips(meal["ingredients"])
            else:
                st.caption("Add ingredients in the field above.")
            st.button("Review nutrition", on_click=open_page, args=("Nutrition",))
        if meal["scores"]:
            with st.expander("See all ingredient scores"):
                scores = pd.DataFrame(sorted(meal["scores"].items(), key=lambda row: -row[1]),
                                      columns=["Ingredients", "Confidence"])
                scores["Confidence"] *= 100
                st.dataframe(scores, hide_index=True, use_container_width=True,
                             column_config={"Confidence": st.column_config.ProgressColumn(
                                 "Confidence", format="%.1f%%", min_value=0, max_value=100)})
        return
    photo_col, form_col = st.columns([1, 1.1], gap="large")
    with photo_col:
        st.image(meal["image"], use_container_width=True)
        with st.popover("Edit ingredients", icon=":material/edit:"):
            edited = st.text_input("Ingredient names (comma-separated)", ", ".join(meal["ingredients"]),
                                   key="review_names_" + meal["draft_id"])
            update_ingredients(meal, edited)
        ingredient_chips(meal["ingredients"])
    with form_col:
        review_nutrition(meal)


def review_nutrition(meal):
    original = meal["original_values"]
    if original is None:
        st.warning("No reliable estimate is available. Enter the meal values manually.")
    else:
        st.caption("The model was trained on Nutrition5k cafeteria photos. Cuisine and camera angle can affect accuracy.")
    table_path = Path("data/processed/ingredient_metadata.csv")
    if table_path.exists() and meal["ingredients"]:
        with st.expander("Recalculate using ingredient weights"):
            known = set(per_gram(table_path).index)
            if set(meal["ingredients"]) <= known:
                with st.form("weights"):
                    grams = {name: st.number_input(f"{name} (g)", min_value=0., step=1.)
                             for name in meal["ingredients"]}
                    if st.form_submit_button("Recalculate") and sum(grams.values()) > 0:
                        nutrients = calculate(grams)
                        meal["calculated"] = [sum(grams.values()), *(nutrients[key] for key in
                                                    ("calories", "protein", "fat", "carb"))]
                        meal["revision"] = meal.get("revision", 0) + 1
            else:
                st.info("Some ingredients are missing from the Nutrition5k table. You can edit the whole-meal totals directly.")
    estimate = meal.get("calculated", original)
    current = estimate or [0.] * len(KEYS)
    with st.form("meal_values"):
        st.subheader("Meal nutrition")
        st.caption("Calculated from ingredient weights" if "calculated" in meal else "Model estimate" if estimate is not None else "Manual entry")
        values = {}
        for group in ([1], [0, 2], [3, 4]):
            for idx, col in zip(group, st.columns(len(group))):
                key = KEYS[idx]
                values[key] = col.number_input(key, min_value=0., value=round(current[idx], 1), step=.1,
                    key=f'{meal["draft_id"]}-{meal.get("revision", 0)}-{key}')
        date_col, time_col = st.columns(2)
        eaten_day = date_col.date_input("Meal date", db.now().date(), key="photo_date")
        eaten_time = time_col.time_input("Meal time", db.now().time().replace(microsecond=0), key="photo_time")
        meal_type = st.selectbox("Meal type", db.MEAL_TYPES[:-1], key="photo_kind")
        if st.form_submit_button("Confirm and save", icon=":material/save:", type="primary"):
            if values[KEYS[0]] <= 0:
                st.error("Enter a meal weight greater than zero.")
            else:
                source = "ingredient_grams" if "calculated" in meal else "model" if original else "manual"
                if any(abs(values[key]-value) > .051 for key, value in zip(KEYS, current)):
                    source = "manual"
                add(meal["filename"], {"values": values, "original_values": original,
                                       "ingredients": meal["ingredients"], "source": source},
                    eaten_at=datetime.combine(eaten_day, eaten_time).isoformat(), meal_type=meal_type,
                    draft_id=f"{meal['draft_id']}:{eaten_day}:{meal_type}", image=meal["image"])
                st.success("Meal saved. You can view or edit it in your food diary.")
                meal["saved_day"] = eaten_day
    if "saved_day" in meal:
        st.button("View saved meal", on_click=show_saved_meal, args=(meal["saved_day"],))


if __name__ == "__main__":
    main()


