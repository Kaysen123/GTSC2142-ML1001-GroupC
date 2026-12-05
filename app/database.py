"""Local persistence. Confirmed meals and proposed plans are deliberately separate."""
import json
import math
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

DB = Path("data/nutrivision.sqlite3")
TZ = timezone(timedelta(hours=8), "Asia/Shanghai")
# Legacy labels are read at the persistence boundary so existing diaries remain usable.
LEGACY_NUTRIENTS = {
    "重量 (g)": "Weight (g)", "热量 (kcal)": "Energy (kcal)",
    "蛋白质 (g)": "Protein (g)", "脂肪 (g)": "Fat (g)", "碳水 (g)": "Carbohydrates (g)",
}
LEGACY_MEALS = {"早餐": "Breakfast", "午餐": "Lunch", "晚餐": "Dinner", "加餐": "Snack", "未分类": "Unspecified"}
KEYS = list(LEGACY_NUTRIENTS.values())
MEAL_TYPES = list(LEGACY_MEALS.values())
NUTRIENT_ALIASES = {label.replace(" ", ""): english for label, english in LEGACY_NUTRIENTS.items()}
NUTRIENT_ALIASES.update({key.replace(" ", ""): key for key in KEYS})


def english_values(values):
    return {NUTRIENT_ALIASES.get(key.replace(" ", ""), key): value for key, value in values.items()}


def meal_type_label(value):
    return LEGACY_MEALS.get(value, value)


def now():
    return datetime.now(TZ)


def validate_values(values, targets=False):
    expected = KEYS[1:] if targets else KEYS
    if isinstance(values, dict):
        values = english_values(values)
    if not isinstance(values, dict) or set(values) != set(expected):
        raise ValueError("Enter all nutrition values.")
    cleaned = {}
    for key in expected:
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Nutrition values must be numeric.")
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError("Nutrition values must be finite, nonnegative numbers.")
        cleaned[key] = value
    if targets and cleaned[KEYS[1]] <= 0:
        raise ValueError("The daily energy target must be greater than zero.")
    if not targets and cleaned[KEYS[0]] <= 0:
        raise ValueError("Meal weight must be greater than zero.")
    return cleaned


def normalize_values(result):
    raw = english_values(result.get("values", result))
    return {key: float(raw.get(key, 0)) for key in KEYS}


def init():
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB, timeout=15)
    try:
        exists = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='meals'").fetchone()
        version = con.execute("PRAGMA user_version").fetchone()[0]
        if exists and version < 1:
            backup = DB.with_name(DB.name + ".pre-agent.bak")
            if not backup.exists():
                with sqlite3.connect(backup) as dest:
                    con.backup(dest)
        with con:
            con.execute("CREATE TABLE IF NOT EXISTS meals(id INTEGER PRIMARY KEY, created_at TEXT, filename TEXT, result TEXT)")
            columns = {row[1] for row in con.execute("PRAGMA table_info(meals)")}
            for name, definition in {"eaten_at": "TEXT", "meal_type": "TEXT DEFAULT 'Unspecified'",
                                     "photo_path": "TEXT", "draft_id": "TEXT"}.items():
                if name not in columns:
                    con.execute(f"ALTER TABLE meals ADD COLUMN {name} {definition}")
            con.execute("UPDATE meals SET eaten_at=created_at WHERE eaten_at IS NULL")
            con.execute("CREATE UNIQUE INDEX IF NOT EXISTS meals_draft ON meals(draft_id)")
            con.execute("CREATE TABLE IF NOT EXISTS profile(id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL)")
            con.execute("CREATE TABLE IF NOT EXISTS plans(id TEXT PRIMARY KEY, created_at TEXT NOT NULL, payload TEXT NOT NULL)")
            con.execute("PRAGMA user_version=1")
        return con
    except Exception:
        con.close()
        raise


@contextmanager
def connection():
    con = init()
    try:
        with con:
            yield con
    finally:
        con.close()


def validate_time(eaten_at, meal_type):
    if meal_type not in MEAL_TYPES:
        raise ValueError("Choose a valid meal type.")
    value = datetime.fromisoformat(eaten_at)
    if value.tzinfo is None:
        value = value.replace(tzinfo=TZ)
    return value.astimezone(TZ).isoformat(timespec="seconds")


def add(filename, result, *, eaten_at=None, meal_type="Unspecified", draft_id=None, image=None):
    result = {**result, "values": validate_values(normalize_values(result))}
    meal_type = meal_type_label(meal_type)
    eaten_at = validate_time(eaten_at or now().isoformat(), meal_type)
    draft_id = draft_id or uuid4().hex
    photo = None
    with connection() as con:
        con.execute("BEGIN IMMEDIATE")
        existing = con.execute("SELECT id FROM meals WHERE draft_id=?", (draft_id,)).fetchone()
        if existing:
            return existing[0]
        try:
            if image is not None:
                folder = DB.parent / "uploads"
                folder.mkdir(parents=True, exist_ok=True)
                photo = Path("uploads") / (uuid4().hex + ".jpg")
                image.convert("RGB").save(DB.parent / photo, format="JPEG", quality=90)
            cursor = con.execute(
                "INSERT INTO meals(created_at,filename,result,eaten_at,meal_type,photo_path,draft_id) VALUES(?,?,?,?,?,?,?)",
                (now().isoformat(timespec="seconds"), filename, json.dumps(result, ensure_ascii=False), eaten_at,
                 meal_type, photo.as_posix() if photo else None, draft_id))
            return cursor.lastrowid
        except Exception:
            if photo:
                (DB.parent / photo).unlink(missing_ok=True)
            raise


def all_meals():
    # Keep the legacy three-column interface for existing consumers.
    with connection() as con:
        return con.execute("SELECT eaten_at,filename,result FROM meals ORDER BY eaten_at DESC,id DESC").fetchall()


def meals(day=None):
    with connection() as con:
        return _meal_rows(con, day)


def _meal_rows(con, day):
    con.row_factory = sqlite3.Row
    query = "SELECT * FROM meals"
    args = ()
    if day:
        query += " WHERE substr(eaten_at,1,10)=?"
        args = (str(day),)
    rows = con.execute(query + " ORDER BY eaten_at DESC,id DESC", args).fetchall()
    output = []
    for row in rows:
        item = dict(row)
        item["meal_type"] = meal_type_label(item["meal_type"])
        item["result"] = json.loads(item["result"])
        item["values"] = normalize_values(item["result"])
        output.append(item)
    return output


def _intake_totals(records):
    return {key: sum(r["values"][key] for r in records) for key in KEYS}


def meal_history():
    """Build the diary list and trend series from the same normalized records."""
    records = meals()
    daily = {}
    for record in records:
        day = record["eaten_at"][:10]
        totals = daily.setdefault(day, dict.fromkeys(KEYS[1:], 0.0))
        for key in totals:
            totals[key] += record["values"][key]
    return records, daily


def daily_intake(day):
    records = meals(day)
    return {"date": str(day), "count": len(records),
            "totals": _intake_totals(records),
            "meals": [{"meal_type": r["meal_type"], "ingredients": r["result"].get("ingredients", []),
                       "values": r["values"], "source": r["result"].get("source", "legacy")}
                      for r in records],
            "note": "Only confirmed meals are included. The diary may omit meals eaten but never logged."}


def update_meal(meal_id, values, eaten_at, meal_type, ingredients):
    values = validate_values(values)
    meal_type = meal_type_label(meal_type)
    eaten_at = validate_time(eaten_at, meal_type)
    with connection() as con:
        row = con.execute("SELECT result FROM meals WHERE id=?", (meal_id,)).fetchone()
        if row is None:
            raise ValueError("This record no longer exists.")
        result = json.loads(row[0])
        result.update(values=values, ingredients=ingredients, source="manual")
        con.execute("UPDATE meals SET result=?,eaten_at=?,meal_type=? WHERE id=?",
                    (json.dumps(result, ensure_ascii=False), eaten_at, meal_type, meal_id))


def photo_file(relative):
    if not relative:
        return None
    root = (DB.parent / "uploads").resolve()
    path = (DB.parent / relative).resolve()
    return path if path.is_relative_to(root) and path.is_file() else None


def delete_meal(meal_id):
    with connection() as con:
        row = con.execute("SELECT photo_path FROM meals WHERE id=?", (meal_id,)).fetchone()
        con.execute("DELETE FROM meals WHERE id=?", (meal_id,))
    path = photo_file(row[0]) if row else None
    if path:
        path.unlink(missing_ok=True)


def get_profile():
    with connection() as con:
        row = con.execute("SELECT payload FROM profile WHERE id=1").fetchone()
    if row:
        profile = json.loads(row[0])
        if profile.get("targets"):
            profile["targets"] = english_values(profile["targets"])
        return profile
    return {"targets": None, "preferences": "", "avoid": ""}


def save_profile(targets, preferences="", avoid=""):
    profile = {"targets": validate_values(targets, targets=True) if targets is not None else None,
               "preferences": str(preferences)[:2000], "avoid": str(avoid)[:2000]}
    with connection() as con:
        con.execute("INSERT INTO profile VALUES(1,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",
                    (json.dumps(profile, ensure_ascii=False),))
    return profile


def save_plan(plan_id, payload):
    with connection() as con:
        con.execute("INSERT OR IGNORE INTO plans VALUES(?,?,?)",
                    (plan_id, now().isoformat(timespec="seconds"), json.dumps(payload, ensure_ascii=False)))


def plans(day):
    with connection() as con:
        return _plans_for_day(con, day)


def _plans_for_day(con, day):
    rows = con.execute("SELECT id,payload FROM plans WHERE json_extract(payload,'$.date')=? "
                       "ORDER BY created_at DESC,id DESC", (str(day),))
    result = []
    for key, raw in rows:
        plan = {"id": key, **json.loads(raw)}
        plan["meal_type"] = meal_type_label(plan["meal_type"])
        if plan.get("budget"):
            plan["budget"] = english_values(plan["budget"])
        if plan.get("calculation"):
            calculation = plan["calculation"]
            calculation["values"] = english_values(calculation["values"])
        result.append(plan)
    return result


def daily_diary(day):
    """Load confirmed meals and planned meals for one consistent diary view."""
    with connection() as con:
        con.execute("BEGIN")
        records = _meal_rows(con, day)
        return {"meals": records, "totals": _intake_totals(records), "plans": _plans_for_day(con, day)}
