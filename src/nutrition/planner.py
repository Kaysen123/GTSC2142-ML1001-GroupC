"""Deterministic nutrition tools. The model cannot supply calculated numbers."""
import math
import re
from datetime import date
from pathlib import Path
from uuid import uuid4

from app import database as db
from src.nutrition.calculator import per_gram

TABLE = Path("data/processed/ingredient_metadata.csv")


def budget(day, remaining_meals):
    if isinstance(remaining_meals, bool) or not isinstance(remaining_meals, int) or not 1 <= remaining_meals <= 6:
        raise ValueError("Enter the number of remaining meals (1–6).")
    date.fromisoformat(day)
    intake = db.daily_intake(day)
    targets = db.get_profile()["targets"]
    difference = {key: targets[key] - intake["totals"][key] for key in targets} if targets else None
    return {"intake": intake, "targets": targets, "difference": difference,
            "per_meal": {key: max(0., v) / remaining_meals for key, v in difference.items()} if difference else None,
            "remaining_meals": remaining_meals}


def food_options(query=""):
    query = query.strip().casefold()
    options = []
    if TABLE.exists():
        table = per_gram(TABLE)
        for name, row in table.iterrows():
            if query and query not in str(name).casefold():
                continue
            options.append({"ref": f"ingredient:{name}", "name": str(name), "unit": "g",
                            "source": "Nutrition5k per-gram data"})
            if len(options) >= 30:
                break
    seen = set()
    for meal in db.meals():
        names = ", ".join(meal["result"].get("ingredients", [])) or meal["filename"]
        if names in seen or (query and query not in names.casefold()):
            continue
        seen.add(names)
        options.append({"ref": f"meal:{meal['id']}", "name": names, "unit": "portion",
                        "source": "Estimate based on servings of a previously logged meal"})
        if len(seen) >= 15:
            break
    return options


def calculate_items(items):
    if not isinstance(items, list) or not 1 <= len(items) <= 20:
        raise ValueError("Choose between 1 and 20 foods per meal.")
    totals = dict.fromkeys(db.KEYS, 0.)
    foods = []
    records = {str(m["id"]): m for m in db.meals()}
    table = per_gram(TABLE) if TABLE.exists() else None
    for item in items:
        if not isinstance(item, dict) or set(item) != {"ref", "quantity"}:
            raise ValueError("Each food must include a ref and a quantity.")
        ref, quantity = item["ref"], item["quantity"]
        if not isinstance(ref, str) or isinstance(quantity, bool) or not isinstance(quantity, (int, float)):
            raise ValueError("The food reference or quantity is invalid.")
        if not math.isfinite(quantity) or not 0 < quantity <= 10000:
            raise ValueError("Quantity must be finite, greater than zero and at most 10,000.")
        if ref.startswith("ingredient:"):
            name = ref.removeprefix("ingredient:")
            if table is None or name not in table.index:
                raise ValueError("Nutrition data is unavailable for this ingredient.")
            row = table.loc[name]
            base = [1., row["cal/g"], row["protein(g)"], row["fat(g)"], row["carb(g)"]]
            unit, source = "g", "Nutrition5k per-gram data"
        elif ref.startswith("meal:") and ref[5:] in records:
            meal = records[ref[5:]]
            name = ", ".join(meal["result"].get("ingredients", [])) or meal["filename"]
            base = [meal["values"][k] for k in db.KEYS]
            unit, source = "portion", "Previously logged meal"
        else:
            raise ValueError("Unknown food reference. Look up available foods first.")
        for key, value in zip(db.KEYS, base):
            if not math.isfinite(float(value)) or value < 0:
                raise ValueError("The nutrition table contains an invalid value.")
            totals[key] += float(value) * quantity
        foods.append({"ref": ref, "name": name, "quantity": quantity, "unit": unit, "source": source})
    avoid = db.get_profile()["avoid"]
    terms = [s.strip().casefold() for s in re.split(r"[,，、;；\n]", avoid) if s.strip()]
    if any(term in food["name"].casefold() for term in terms for food in foods):
        raise ValueError("This meal includes a food the user avoids. Choose a different option.")
    return {"foods": foods, "values": totals, "source": "Calculated from the listed foods and quantities",
            "avoid": avoid, "note": "Check ingredients, aliases and mixed dishes against dietary restrictions. Calculations require known ingredients."}


class DietTools:
    def __init__(self, context=None):
        self.context = context or {}
        self.calculations = {}
        self.drafts = []

    def call(self, name, args):
        if name == "get_profile":
            return db.get_profile()
        if name == "get_daily_intake":
            date.fromisoformat(args["date"])
            return db.daily_intake(args["date"])
        if name == "get_nutrition_budget":
            return budget(args["date"], args["remaining_meals"])
        if name == "get_food_options":
            return food_options(args["query"])
        if name == "calculate_meal":
            calculation = calculate_items(args["items"])
            key = uuid4().hex
            self.calculations[key] = calculation
            return {"calculation_id": key, **calculation}
        if name == "propose_goal_update":
            targets = dict(zip(db.KEYS[1:], [args[k] for k in ("calories", "protein", "fat", "carb")]))
            draft = {"id": uuid4().hex, "kind": "goal", "targets": db.validate_values(targets, targets=True),
                     "reason": args["reason"][:2000]}
        elif name == "propose_meal_plan":
            if sum(d["kind"] == "meal" for d in self.drafts) >= 3:
                raise ValueError("Suggest up to three meal plans per turn.")
            date.fromisoformat(args["date"])
            meal_type = db.meal_type_label(args["meal_type"])
            if meal_type not in db.MEAL_TYPES[:-1]:
                raise ValueError("Choose a valid meal type.")
            calculation = self.calculations.get(args["calculation_id"])
            if args["calculation_id"] and calculation is None:
                raise ValueError("Calculate this meal in the current turn before referencing the result.")
            reference = (budget(args["date"], args["remaining_meals"]) if args["remaining_meals"] is not None
                         else {"per_meal": None, "intake": db.daily_intake(args["date"])})
            draft = {"id": uuid4().hex, "kind": "meal", "date": args["date"],
                     "meal_type": meal_type, "title": args["title"][:200],
                     "description": args["description"][:3000], "calculation": calculation,
                     "budget": reference["per_meal"], "based_on_count": reference["intake"]["count"],
                     "avoid": db.get_profile()["avoid"]}
        else:
            raise ValueError("Unsupported tool.")
        if draft["kind"] == "meal" and draft["calculation"] and draft["budget"]:
            draft["budget_distance"] = sum(
                abs(draft["calculation"]["values"][key] - target) / max(target, 1.)
                for key, target in draft["budget"].items())
        self.drafts.append(draft)
        return {"draft_id": draft["id"], "status": "Draft awaiting confirmation in the app", "draft": draft}
