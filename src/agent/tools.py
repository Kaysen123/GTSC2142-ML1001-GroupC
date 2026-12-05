"""Schemas and validation for the small, explicitly allowed tool surface."""

def string(description):
    return {"type": "string", "description": description}


def tool(name, description, properties):
    return {"type": "function", "name": name, "description": description, "strict": True,
            "parameters": {"type": "object", "properties": properties,
                           "required": list(properties), "additionalProperties": False}}


TOOLS = [
    tool("get_profile", "Read the user's confirmed targets, preferences and foods to avoid.", {}),
    tool("get_daily_intake", "Read confirmed intake for a date. Targets and a remaining meal count are optional.", {
        "date": string("YYYY-MM-DD")}),
    tool("get_nutrition_budget", "Use only when the user explicitly requests an allocation against a target or remaining allowance. Use the meal count supplied by the user.", {
        "date": string("YYYY-MM-DD"), "remaining_meals": {"type": "integer", "minimum": 1, "maximum": 6}}),
    tool("get_food_options", "Look up local ingredients by English name or search previously confirmed meals. Availability on the current menu is unknown.", {
        "query": string("Search by name. An empty string returns a sample. Try a different English keyword if needed.")}),
    tool("calculate_meal", "Calculate nutrition from known ingredient weights or servings of a logged meal. Do not substitute a similar food for an unknown recipe.", {
        "items": {"type": "array", "minItems": 1, "maxItems": 20, "items": {
            "type": "object", "properties": {"ref": string("Food reference returned by get_food_options"),
                "quantity": {"type": "number", "exclusiveMinimum": 0, "maximum": 10000}},
            "required": ["ref", "quantity"], "additionalProperties": False}}}),
    tool("propose_meal_plan", "Draft a meal plan for user confirmation, up to three per turn. Drafts do not count toward intake.", {
        "date": string("YYYY-MM-DD"), "meal_type": {"type": "string", "enum": ["Breakfast", "Lunch", "Dinner", "Snack"]},
        "remaining_meals": {"type": ["integer", "null"], "minimum": 1, "maximum": 6,
                            "description": "Use null for ordinary pairings. Supply an integer only for an explicit budget request with a user-provided remaining meal count."},
        "title": string("Plan title"), "description": string("Describe the meal and tradeoffs. Give numerical nutrition estimates only when backed by a calculation."),
        "calculation_id": string("ID returned by calculate_meal in this turn, or an empty string if unavailable")}),
    tool("propose_goal_update", "Draft a user-requested change to manually set targets for confirmation. Never estimate targets automatically from body measurements.", {
        "calories": {"type": "number", "exclusiveMinimum": 0},
        "protein": {"type": "number", "minimum": 0}, "fat": {"type": "number", "minimum": 0},
        "carb": {"type": "number", "minimum": 0}, "reason": string("Reason for the change and the basis explicitly provided by the user")}),
]
