"""Diet diary and assistant screens, separate from the existing image workflow."""
import json
from datetime import datetime
from uuid import uuid4

import streamlit as st

from app import database as db
from app.appearance import PLAN_LABELS, open_page, page_heading
from src.agent.service import AssistantError, configuration, run_assistant


def metric_values(values):
    for col, key in zip(st.columns(4), db.KEYS[1:]):
        col.metric(key, f"{values[key]:.1f}")


def photo(record):
    path = db.photo_file(record.get("photo_path"))
    if path:
        st.image(str(path), width=280)
    else:
        st.caption("No photo was saved for this meal.")


def manual_meal(selected_day):
    with st.expander("Log a meal manually"):
        with st.form("manual_meal"):
            day = st.date_input("Meal date", selected_day, key="manual_date")
            time = st.time_input("Meal time", db.now().time().replace(microsecond=0), key="manual_time")
            kind = st.selectbox("Meal type", db.MEAL_TYPES[:-1], key="manual_kind")
            ingredients = st.text_input("Food names (comma-separated)", key="manual_names")
            values = {key: st.number_input(key, min_value=0., key=f"manual_{key}") for key in db.KEYS}
            st.session_state.setdefault("manual_draft", uuid4().hex)
            submitted = st.form_submit_button("Save manual entry")
        if submitted:
            try:
                db.validate_values(values)
                draft = st.session_state.manual_draft
                db.add("Manual entry", {"values": values, "ingredients": split_names(ingredients), "source": "manual"},
                       eaten_at=datetime.combine(day, time).isoformat(), meal_type=kind, draft_id=draft)
                st.session_state.manual_saved = draft
                st.success("Meal saved. Confirming the same draft again will keep a single entry.")
            except ValueError as exc:
                st.error(str(exc))
        if st.session_state.get("manual_saved") == st.session_state.manual_draft:
            if st.button("Log another meal"):
                st.session_state.manual_draft = uuid4().hex
                st.rerun()


def split_names(text):
    return list(dict.fromkeys(n.strip() for n in text.replace("，", ",").split(",") if n.strip()))


def meal_editor(record):
    key = str(record["id"])
    thumb, info = st.columns([1, 4])
    path = db.photo_file(record.get("photo_path"))
    if path:
        thumb.image(str(path), width=104)
    else:
        thumb.caption("Manual entry" if record["result"].get("source") == "manual" else "No photo")
    info.markdown(f"**{record['eaten_at'][11:16]}  ·  {record['meal_type']}**")
    info.text(", ".join(record["result"].get("ingredients", [])) or "No ingredients listed")
    info.caption(f"{record['values'][db.KEYS[1]]:.0f} kcal")
    with st.expander(f"Edit meal · {record['eaten_at'][11:16]} · {record['meal_type']}"):
        moment = datetime.fromisoformat(record["eaten_at"])
        with st.form("edit_" + key):
            day = st.date_input("Meal date", moment.date(), key="date_" + key)
            time = st.time_input("Meal time", moment.time().replace(tzinfo=None), key="time_" + key)
            kind = st.selectbox("Meal type", db.MEAL_TYPES, index=db.MEAL_TYPES.index(record["meal_type"]), key="kind_" + key)
            names = st.text_input("Ingredients", ", ".join(record["result"].get("ingredients", [])), key="names_" + key)
            values = {k: st.number_input(k, min_value=0., value=float(record["values"][k]), key=f"edit_{key}_{k}")
                      for k in db.KEYS}
            if st.form_submit_button("Save changes"):
                try:
                    db.update_meal(record["id"], values, datetime.combine(day, time).isoformat(), kind, split_names(names))
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
        confirmed = st.checkbox("Confirm deletion of this meal and its photo", key="delete_check_" + key)
        if st.button("Delete meal", key="delete_" + key, disabled=not confirmed):
            db.delete_meal(record["id"])
            st.rerun()


def today_page():
    page_heading("Food diary", "Review your confirmed meals and plans for your next meal.")
    calendar, actions = st.columns([1, 2])
    day = calendar.date_input("Diary date", db.now().date(), key="diary_day", on_change=sync_manual_date)
    with actions:
        manual_meal(day)
    diary = db.daily_diary(day)
    with st.container(key="daily_summary"):
        metrics = st.columns(5)
        for col, key in zip(metrics, db.KEYS[1:]):
            col.metric(key, f"{diary['totals'][key]:.1f}")
        metrics[-1].metric("Confirmed meals", len(diary['meals']))
    targets = db.get_profile()["targets"]
    if targets:
        with st.expander("Compare intake with daily targets"):
            for key in db.KEYS[1:]:
                difference = targets[key] - diary["totals"][key]
                st.write(f"{key} · Target {targets[key]:.1f} · {abs(difference):.1f} {'remaining' if difference >= 0 else 'over target'}")
    with st.container(key="meal_list"):
        st.subheader("Confirmed meals")
        if not diary["meals"]:
            st.caption("No meals logged for this date. Upload a photo or add a meal manually.")
            st.button("Log a meal", on_click=open_page, args=("Home",))
        for record in diary["meals"]:
            meal_editor(record)
    with st.container(key="plan_area"):
        st.subheader("Next meal plans")
        if not diary["plans"]:
            st.caption("No plans saved for this date.")
        for plan in diary["plans"]:
            with st.expander(plan["meal_type"] + " · " + plan["title"]):
                render_plan(plan)
                st.caption("Log what you actually ate after the meal to update your intake.")
        st.button("Ask the AI meal assistant", on_click=open_page, args=("AI meal assistant",))


def sync_manual_date():
    st.session_state.manual_date = st.session_state.diary_day


def settings_page():
    page_heading("Settings", "Set your daily targets and the preferences used for meal suggestions.")
    profile = db.get_profile()
    with st.form("profile"):
        st.subheader("Daily nutrition targets")
        st.caption("To save preferences without a daily target, leave all target values at zero.")
        cols = st.columns(2)
        values = {k: cols[i % 2].number_input(k, min_value=0., value=float((profile["targets"] or {}).get(k, 0)),
                                               key="target_" + k) for i, k in enumerate(db.KEYS[1:])}
        st.divider()
        st.subheader("Food preferences and restrictions")
        left, right = st.columns(2)
        preferences = left.text_area("Food preferences", profile["preferences"])
        avoid = right.text_area("Foods to avoid (comma-separated)", profile["avoid"])
        if st.form_submit_button("Save targets and preferences"):
            try:
                db.save_profile(values if any(values.values()) else None, preferences, avoid)
                st.success("Targets and preferences saved.")
            except ValueError as exc:
                st.error(str(exc))


def render_plan(draft):
    st.write(draft["description"])
    calculation = draft.get("calculation")
    if calculation:
        st.caption("Estimated nutrition · " + PLAN_LABELS.get(calculation["source"], calculation["source"]))
        for food in calculation["foods"]:
            unit = food["unit"]
            if unit in {"份", "portion"}:
                unit = "serving" if food["quantity"] == 1 else "servings"
            source = PLAN_LABELS.get(food["source"], food["source"])
            name = "Manual entry" if food["name"] == "手动记录" else food["name"]
            st.write(f"{name}: {food['quantity']:g} {unit} ({source})")
        metric_values(calculation["values"])
        if draft.get("budget"):
            st.caption("Difference from the meal budget (positive values are above budget)")
            st.write({k: round(calculation["values"][k] - v, 1) for k, v in draft["budget"].items()})
    else:
        st.info("Exact nutrition is unavailable without a verified recipe or portion size.")
    st.caption(f"Meals logged when this plan was created: {draft.get('based_on_count', 0)}. Ask again after adding or editing a meal.")


def draft_cards(turn, index):
    for draft in turn.get("drafts", []):
        identity = draft["id"]
        with st.container(border=True):
            if draft["kind"] == "goal":
                st.subheader("Suggested daily targets")
                st.write(draft["reason"])
                metric_values(draft["targets"])
            else:
                st.subheader(draft["title"])
                render_plan(draft)
            if identity in st.session_state.get("accepted_drafts", []):
                st.success("Saved.")
                continue
            profile = db.get_profile()
            allowed = True
            if draft["kind"] == "meal" and profile["avoid"]:
                allowed = st.checkbox("I checked the ingredients against my restrictions: " + profile["avoid"], key="avoid_" + identity)
            label = "Apply these targets" if draft["kind"] == "goal" else "Save this plan"
            if st.button(label, key="accept_" + identity, disabled=not allowed):
                if draft["kind"] == "goal":
                    db.save_profile(draft["targets"], profile["preferences"], profile["avoid"])
                else:
                    db.save_plan(identity, draft)
                st.session_state.setdefault("accepted_drafts", []).append(identity)
                st.session_state.agent_history.append({"role": "user", "content":
                    "I confirmed this draft in the app. Planned meals do not count toward actual intake. " + json.dumps(draft, ensure_ascii=False)})
                st.rerun()


def assistant_page():
    page_heading("AI meal assistant", "Plan your next meal using confirmed records and food preferences.")
    with st.container(key="assistant_intro"):
        summary = db.daily_intake(db.now().date())
        if summary["count"]:
            st.markdown(f"**Meals logged today: {summary['count']}** · {summary['totals'][db.KEYS[1]]:.0f} kcal")
        else:
            st.markdown("**No meals confirmed today**")
        st.caption("The configured cloud service receives relevant text and nutrition summaries. Photos stay on this device.")
    try:
        secrets = dict(st.secrets)
    except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
        secrets = {}
    config = configuration(secrets)
    if not config["api_key"]:
        st.info("Set NUTRIVISION_API_KEY to enable chat. Meal logging is available without an API key.")
    st.session_state.setdefault("agent_history", [])
    st.session_state.setdefault("agent_turns", [])
    if st.button("New conversation"):
        st.session_state.agent_history = []
        st.session_state.agent_turns = []
        st.session_state.pop("agent_retry", None)
        st.session_state.pop("agent_error", None)
        st.rerun()
    for i, turn in enumerate(st.session_state.agent_turns):
        with st.chat_message("user"):
            st.write(turn["prompt"])
        with st.chat_message("assistant"):
            st.write(turn["text"])
            draft_cards(turn, i)
    prompt = st.chat_input("Ask about your next meal or your nutrition targets", disabled=not config["api_key"])
    if st.session_state.get("agent_retry"):
        if st.session_state.get("agent_error"):
            st.error(st.session_state.agent_error)
        st.info("Your previous request did not finish. Saved message: " + st.session_state.agent_retry)
        if st.button("Retry last message", disabled=not config["api_key"]):
            prompt = st.session_state.agent_retry
    if prompt:
        context = {"date": db.now().date().isoformat(), "timezone": "Asia/Shanghai"}
        try:
            with st.spinner("Preparing your reply…"):
                result = run_assistant(prompt, st.session_state.agent_history, config, context=context)
            st.session_state.agent_history = result["history"]
            st.session_state.agent_turns.append({"prompt": prompt, "text": result["text"], "drafts": result["drafts"]})
            st.session_state.pop("agent_retry", None)
            st.session_state.pop("agent_error", None)
            st.rerun()
        except AssistantError as exc:
            st.session_state.agent_retry = prompt
            st.session_state.agent_error = str(exc)
            st.rerun()
