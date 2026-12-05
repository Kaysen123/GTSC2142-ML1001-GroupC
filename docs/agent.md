# Meal diary and AI meal assistant

## Launch

```powershell
.\.venv\Scripts\python.exe -s -m streamlit run app/main.py --server.address 127.0.0.1 --server.port 8502
```

This single-user application runs locally. Dates and times default to Asia/Shanghai. Photos are analyzed on the host.

## Workflow

1. In Settings, enter daily energy and macronutrient targets, preferences and foods to avoid. The app applies a calorie budget only if you set one.
2. Take or upload a photo on Home, review the nutrition values, choose the date, time and meal type, then confirm and save.
3. The daily diary shows confirmed intake and the difference from your targets. Change dates, log a missed meal, edit an entry or confirm a deletion.
4. Type a request in the AI meal assistant, such as “Help me plan dinner.” It can ask about dates, meal types, remaining meals, available foods or a budget as needed.
5. The assistant can ask for missing details, read records, look up local foods, calculate nutrition and suggest up to three drafts. Select the action to accept a plan before it is saved.
6. After eating, take a photo or log the actual meal manually. Accepted plans remain visible in the diary and do not automatically count toward intake.
7. Ask for help interpreting a target you set. Proposed changes need confirmation. The assistant does not derive targets automatically from body measurements.

Previously logged meals are available for lookup as familiar foods. Their values depend on the accuracy of the saved record. A lookup result does not establish current availability.

## Cloud configuration

Install dependencies and create the local settings file:

```powershell
.\.venv\Scripts\python.exe -s -m pip install -r requirements.txt
Copy-Item .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Edit `.streamlit/secrets.toml` on the host and supply a new `NUTRIVISION_API_KEY`. Keep the key out of chat, logs and version control. Environment variables of the same name take precedence.

The supplied third-party configuration uses `https://uuapi.io/v1`, model `gpt-6-astra` and header `x-openai-actor-authorization: local-image-extension`. Compatibility requires a live check. This endpoint is separate from the official OpenAI service. To change providers, edit `NUTRIVISION_BASE_URL`, `NUTRIVISION_MODEL` and `NUTRIVISION_ACTOR`.

The app uses the Responses API, strict tool parameters, local conversation context and `store=false`. The provider controls its own retention policy. Photos stay local. Relevant text, food names, goals and nutrition summaries go to the configured service. Codex settings for web search, review_model and image generation do not apply to the app.

Run the following check with synthetic data to verify authentication and two rounds of tool calls without reading real meal records:

```powershell
.\.venv\Scripts\python.exe -s scripts/check_agent_api.py
```

If the key is missing, the network fails or the protocol is incompatible, the assistant reports the error and leaves the draft unsaved. Meal logging remains available. Retry manually from the page. Each turn allows up to five model requests, with a 10-second connection timeout and a 90-second read timeout. Requests are not resent automatically.

## Storage and limits

- SQLite stores records in `data/nutrivision.sqlite3`. Before the first migration of an older database, the app creates `data/nutrivision.sqlite3.pre-agent.bak`. Existing meals keep their original dates and receive the Unspecified type.
- Photos use generated filenames under `data/uploads/`. Older unsaved photos cannot be recovered. Confirming deletion removes the corresponding local photo.
- Repeatedly saving one draft creates one meal. To log the same photo as another meal, analyze it again or select **Log another meal**. Edit existing meals in the diary.
- Chat history lasts for the current session. Goals, preferences, confirmed meals and accepted plans persist. Starting a conversation preserves the diary.
- The remaining reference budget is divided equally among the number of meals the user confirms. The app displays any excess and floors the reference budget at zero. It does not suggest skipping meals.
- Calculations use known ingredient weights or serving counts for previously recorded whole meals. Without those data, the assistant provides qualitative suggestions.
- A whole-plate photo cannot determine the nutrients in half of one ingredient. Supply its actual weight or adjust the record manually.
- The app blocks exact matches for foods to avoid. Check mixed dishes, aliases and hidden ingredients yourself. When exclusions are set, confirm the review checkbox before accepting a plan.
- Plans retain the budget snapshot from generation. Request a new plan after adding or editing meals. Suggestions use confirmed records.

## Verification

```powershell
.\.venv\Scripts\python.exe -s -m pytest tests -q
```

Tests use temporary databases and a mock API. They leave actual meal records untouched and incur no cloud charges. Use the separate connectivity script to test the live provider.

### Conversation and budget allocation

For ordinary meal questions, the assistant draws on preferences, exclusions and today's confirmed meals. No target, meal type, remaining-meal count or menu is required, and there is no routine allergy questionnaire. Qualitative suggestions are available without targets.

The budget tool is used only when the user asks to allocate a daily target, remaining energy or daily allowance. It asks for missing targets or meal counts as needed. Ordinary plans omit a budget but can include nutrition values calculated from known food data. Saving a plan or adjusting a target still requires confirmation.
