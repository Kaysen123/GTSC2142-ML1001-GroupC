# Using NutriVision

1. Choose a JPG or PNG on Home. Include the whole plate and use even lighting.
2. Select **Analyze photo**. The model scores 100 ingredient classes. Review confidence scores on the ingredient screen and correct or add names as needed.
3. On the nutrition screen, review weight, energy, protein, fat and carbohydrates. To recalculate from the food table, supply the measured quantity of each listed ingredient. Save to record the values you confirmed.
4. Filter meal history by date to view daily energy and nutrient trends. Data is stored locally in data/nutrivision.sqlite3.

Confidence and feature-distance checks use Nutrition5k validation samples. The app also skips nearly uniform images. Enter the meal manually when an estimate is unavailable. New photos go in data/uploads. The database stores their relative paths, meal times and types, original estimates, confirmed values and sources.

## Meal diary and AI assistant

Photos persist locally under `data/uploads/`. SQLite stores relative paths. Photos that older versions never saved cannot be recovered.

Use the diary, settings and assistant to confirm meal types, add missed entries, edit or delete meals, compare intake with targets and draft next-meal suggestions. Accepting a plan leaves actual intake unchanged. Targets and plans are saved after confirmation. See the [assistant guide](agent.md) for setup, limits and the full workflow.
