import json
import sqlite3
from types import SimpleNamespace
from datetime import date

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from app import database as db
from src.agent.service import AssistantError, run_assistant
from src.nutrition import planner


@pytest.fixture
def storage(monkeypatch, tmp_path):
    monkeypatch.setattr(db, 'DB', tmp_path / 'meals.sqlite3')
    return tmp_path


def values(calories=400):
    return dict(zip(db.KEYS, [300., float(calories), 20., 10., 50.]))


def targets():
    return dict(zip(db.KEYS[1:], [1800., 90., 60., 220.]))


def test_history_combines_legacy_and_confirmed_values_without_plans(storage):
    day = "2026-11-20"
    with sqlite3.connect(db.DB) as con:
        con.execute("CREATE TABLE meals(id INTEGER PRIMARY KEY,created_at TEXT,filename TEXT,result TEXT)")
        legacy = {k.replace(" ", ""): v for k, v in values(350).items()}
        con.execute("INSERT INTO meals VALUES(1,?,?,?)", (day + "T08:00:00", "old.jpg", json.dumps(legacy)))
    db.add("lunch", {"values": values(450)}, eaten_at=day + "T12:00:00", meal_type="午餐")
    db.save_plan("dinner", {"date": day, "meal_type": "晚餐", "title": "计划"})
    records, daily = db.meal_history()
    diary = db.daily_diary(day)
    assert len(records) == len(diary["meals"]) == 2
    assert daily[day][db.KEYS[1]] == diary["totals"][db.KEYS[1]] == 800
    assert len(diary["plans"]) == 1


def test_preferences_without_nutrition_targets(storage):
    db.save_profile(None, "清淡", "花生")
    assert db.get_profile() == {"targets": None, "preferences": "清淡", "avoid": "花生"}


def test_legacy_migration_backup_and_idempotence(storage):
    original = {'values': values(), 'original_values': [300, 400, 20, 10, 50]}
    with sqlite3.connect(db.DB) as con:
        con.execute('CREATE TABLE meals(id INTEGER PRIMARY KEY,created_at TEXT,filename TEXT,result TEXT)')
        con.execute('INSERT INTO meals VALUES(1,?,?,?)', ('2026-11-20T12:00:00', 'old.jpg', json.dumps(original)))
    assert db.meals()[0]['meal_type'] == '未分类'
    assert db.meals()[0]['result'] == original
    assert db.daily_intake('2026-11-20')['totals'][db.KEYS[1]] == 400
    assert len(db.meals()) == 1
    with sqlite3.connect(str(db.DB) + '.pre-agent.bak') as backup:
        assert backup.execute('SELECT result FROM meals').fetchone()[0] == json.dumps(original)
        assert len(backup.execute('PRAGMA table_info(meals)').fetchall()) == 4


def test_photo_idempotence_edit_delete_and_date(storage):
    image = Image.new('RGB', (16, 16), 'green')
    ident = db.add('meal.png', {'values': values()}, eaten_at='2026-11-20T12:00:00', meal_type='午餐', draft_id='one', image=image)
    assert db.add('meal.png', {'values': values()}, draft_id='one', image=image) == ident
    assert len(list((storage / 'uploads').glob('*.jpg'))) == 1
    record = db.meals()[0]
    assert db.photo_file(record['photo_path']).exists()
    db.update_meal(ident, values(600), '2026-11-21T12:00:00', '午餐', ['rice'])
    assert db.daily_intake('2026-11-20')['count'] == 0
    assert db.daily_intake('2026-11-21')['totals'][db.KEYS[1]] == 600
    db.add('meal.png', {'values': values()}, draft_id='two', image=image)
    assert len(db.meals()) == 2
    db.delete_meal(ident)
    assert db.photo_file(record['photo_path']) is None
    assert len(db.meals()) == 1
    assert db.photo_file('../outside.jpg') is None


def test_budget_no_goal_and_excess(storage):
    assert planner.budget('2026-11-21', 1)['per_meal'] is None
    db.save_profile(targets())
    db.add('x', {'values': values(2000)}, eaten_at='2026-11-21T12:00:00')
    result = planner.budget('2026-11-21', 2)
    assert result['difference'][db.KEYS[1]] == -200
    assert result['per_meal'][db.KEYS[1]] == 0
    assert result['per_meal'][db.KEYS[2]] == 35
    with pytest.raises(ValueError):
        planner.budget('2026-11-21', 0)


def test_calculation_and_drafts_do_not_write(storage):
    db.save_profile(targets())
    ident = db.add('rice', {'values': values(), 'ingredients': ['rice']}, eaten_at='2026-11-21T12:00:00')
    tools = planner.DietTools()
    result = tools.call('calculate_meal', {'items': [{'ref': f'meal:{ident}', 'quantity': .5}]})
    assert result['values'][db.KEYS[1]] == 200
    proposal = tools.call('propose_meal_plan', {'date': '2026-11-21', 'meal_type': '晚餐',
        'remaining_meals': 1, 'title': 'half rice', 'description': 'a meal', 'calculation_id': result['calculation_id']})
    assert db.plans('2026-11-21') == []
    db.save_plan(proposal['draft_id'], proposal['draft'])
    db.save_plan(proposal['draft_id'], proposal['draft'])
    assert len(db.plans('2026-11-21')) == 1
    assert db.daily_intake('2026-11-21')['count'] == 1
    tools.call('propose_goal_update', {'calories': 1900, 'protein': 100, 'fat': 60, 'carb': 230, 'reason': 'requested'})
    assert db.get_profile()['targets'] == targets()
    db.save_profile(targets(), avoid='rice')
    with pytest.raises(ValueError):
        planner.calculate_items([{'ref': f'meal:{ident}', 'quantity': 1}])
    with pytest.raises(ValueError):
        planner.calculate_items([{'ref': 'ingredient:nonexistent-food-xyz', 'quantity': 100}])
    with pytest.raises(ValueError):
        db.save_profile({**targets(), db.KEYS[1]: float('nan')})


class Item:
    def __init__(self, **data):
        self.__dict__.update(data)
    def model_dump(self, **kwargs):
        return self.__dict__.copy()


def response(*items, text='完成'):
    return SimpleNamespace(output=list(items), output_text=text, status='completed')


class FakeClient:
    def __init__(self, responses):
        self.responses = self
        self.results = iter(responses)
        self.calls = []
    def create(self, **kwargs):
        self.calls.append({**kwargs, 'input': list(kwargs['input'])})
        result = next(self.results)
        if isinstance(result, Exception):
            raise result
        return result


def call(name, args, ident='call_1'):
    return Item(type='function_call', name=name, arguments=json.dumps(args), call_id=ident)


def test_responses_tool_round_trip_and_invalid_args(storage):
    client = FakeClient([response(call('get_profile', {})),
        response(call('get_daily_intake', {'date': 'bad', 'remaining_meals': -2}, 'call_2')),
        response(text='请确认日期和剩余餐数')])
    history = []
    result = run_assistant('晚餐怎么吃', history, {'model': 'test'}, context={'date': '2026-11-21'}, client=client)
    assert history == []
    assert all(c['store'] is False for c in client.calls)
    outputs = [i for i in result['history'] if i.get('type') == 'function_call_output']
    assert outputs[0]['call_id'] == 'call_1'
    assert json.loads(outputs[0]['output'])['targets'] is None
    assert 'error' in json.loads(outputs[1]['output'])
    assert result['drafts'] == []


def test_api_failure_and_limit_preserve_history(storage):
    history = [{'role': 'user', 'content': 'old'}]
    client = FakeClient([RuntimeError('sensitive provider details')])
    with pytest.raises(AssistantError) as exc:
        run_assistant('hello', history, {'model': 'test'}, context={'date': '2026-11-21'}, client=client)
    assert 'sensitive' not in str(exc.value)
    assert len(history) == 1
    client = FakeClient([response(call('get_profile', {})) for _ in range(5)])
    with pytest.raises(AssistantError, match='five-round'):
        run_assistant('hello', [], {'model': 'test'}, context={'date': '2026-11-21'}, client=client)
    assert len(client.calls) == 5


def test_new_pages_and_manual_record(storage):
    app = AppTest.from_file('app/main.py', default_timeout=30).run()
    app.radio[0].set_value('Food diary').run()
    assert not app.exception
    app.number_input(key='manual_重量 (g)').set_value(300)
    app.number_input(key='manual_热量 (kcal)').set_value(400)
    next(b for b in app.button if b.label == 'Save manual entry').click().run()
    assert not app.exception
    assert len(db.meals()) == 1
    next(b for b in app.button if b.label == 'Save manual entry').click().run()
    assert len(db.meals()) == 1
    app.radio[0].set_value('Settings').run()
    assert not app.exception
    app.number_input(key='target_热量 (kcal)').set_value(1800)
    next(b for b in app.button if b.label == 'Save targets and preferences').click().run()
    assert db.get_profile()['targets'][db.KEYS[1]] == 1800
    app.radio[0].set_value('AI meal assistant').run()
    assert not app.exception


def test_english_diary_and_history_show_existing_meal(storage):
    db.add('手动记录', {'values': values(), 'ingredients': ['番茄']}, meal_type='午餐')
    app = AppTest.from_file('app/main.py', default_timeout=30).run()
    app.radio[0].set_value('Food diary').run()
    assert not app.exception
    assert app.selectbox(key='manual_kind').options == ['Breakfast', 'Lunch', 'Dinner', 'Snack']
    assert any('Lunch' in item.label for item in app.expander)
    assert any(item.value == '番茄' for item in app.text)
    assert app.metric[0].label == 'Energy (kcal)'

    app.radio[0].set_value('Meal history').run()
    assert not app.exception
    row = app.dataframe[0].value.iloc[0]
    assert row['Meal type'] == 'Lunch' and row['Photo'] == 'Manual entry'
    assert row['Energy (kcal)'] == 400
    assert db.meals()[0]['meal_type'] == '午餐'


def test_lunch_plan_confirm_then_actual_dinner(storage, monkeypatch):
    from app import diet_pages
    db.save_profile(targets())
    db.add('lunch', {'values': values(), 'ingredients': ['rice']}, eaten_at='2026-11-21T12:00:00', meal_type='午餐')
    draft = {'id': 'dinner-plan', 'kind': 'meal', 'date': '2026-11-21', 'meal_type': '晚餐',
             'title': '晚餐搭配', 'description': '根据可选菜单安排', 'calculation': None,
             'budget': None, 'based_on_count': 1, 'avoid': ''}
    monkeypatch.setattr(diet_pages, 'configuration', lambda _: {'api_key': 'test'})
    monkeypatch.setattr(diet_pages, 'run_assistant', lambda *a, **k:
        {'text': '请确认方案', 'drafts': [draft], 'history': []})
    app = AppTest.from_file('app/main.py', default_timeout=30).run()
    app.radio[0].set_value('AI meal assistant').run()
    app.chat_input[0].set_value('晚餐怎么吃').run()
    assert not app.exception
    assert db.plans('2026-11-21') == []
    next(b for b in app.button if b.label == 'Save this plan').click().run()
    assert not app.exception
    assert len(db.plans('2026-11-21')) == 1
    assert db.daily_intake('2026-11-21')['count'] == 1
    app.radio[0].set_value('Food diary').run()
    app.date_input(key='manual_date').set_value(date(2026, 11, 21))
    app.selectbox(key='manual_kind').set_value('晚餐')
    app.number_input(key='manual_重量 (g)').set_value(400)
    app.number_input(key='manual_热量 (kcal)').set_value(500)
    next(b for b in app.button if b.label == 'Save manual entry').click().run()
    assert not app.exception
    assert db.daily_intake('2026-11-21')['totals'][db.KEYS[1]] == 900


def test_goal_confirmation_and_history_photos(storage, monkeypatch):
    from app import diet_pages
    db.save_profile(targets())
    db.add('photo.jpg', {'values': values()}, image=Image.new('RGB', (16, 16), 'green'))
    draft = {'id': 'goal-change', 'kind': 'goal', 'targets': {**targets(), db.KEYS[1]: 1900}, 'reason': '用户要求调整'}
    monkeypatch.setattr(diet_pages, 'configuration', lambda _: {'api_key': 'test'})
    monkeypatch.setattr(diet_pages, 'run_assistant', lambda *a, **k:
        {'text': '请确认目标', 'drafts': [draft], 'history': []})
    app = AppTest.from_file('app/main.py', default_timeout=30).run()
    app.radio[0].set_value('Meal history').run()
    assert not app.exception
    assert any('Photo' in exp.label for exp in app.expander)
    app.radio[0].set_value('AI meal assistant').run()
    app.chat_input[0].set_value('晚餐怎么吃').run()
    assert db.get_profile()['targets'][db.KEYS[1]] == 1800
    next(b for b in app.button if b.label == 'Apply these targets').click().run()
    assert not app.exception
    assert db.get_profile()['targets'][db.KEYS[1]] == 1900


def test_timeout_auth_and_incomplete_response(storage):
    import httpx
    from openai import APITimeoutError, AuthenticationError
    request = httpx.Request('POST', 'https://example.invalid/responses')
    errors = [(APITimeoutError(request), 'timed out'),
              (AuthenticationError('secret must not leak', response=httpx.Response(401, request=request), body=None), 'authentication failed')]
    for error, expected in errors:
        with pytest.raises(AssistantError, match=expected):
            run_assistant('hello', [], {'model': 'test'}, context={'date': '2026-11-21'}, client=FakeClient([error]))
    unfinished = response()
    unfinished.status = 'incomplete'
    with pytest.raises(AssistantError, match='incomplete'):
        run_assistant('hello', [], {'model': 'test'}, context={'date': '2026-11-21'}, client=FakeClient([unfinished]))


def test_timeout_shows_retry_and_recovers(storage, monkeypatch):
    from app import diet_pages
    attempts = []

    def reply(prompt, history, config, *, context):
        attempts.append(prompt)
        if len(attempts) == 1:
            raise AssistantError('The request timed out. Try again.')
        return {'text': 'Try rice and vegetables.', 'drafts': [], 'history': []}

    monkeypatch.setattr(diet_pages, 'configuration', lambda _: {'api_key': 'test'})
    monkeypatch.setattr(diet_pages, 'run_assistant', reply)
    app = AppTest.from_file('app/main.py', default_timeout=30).run()
    app.radio[0].set_value('AI meal assistant').run()
    app.chat_input[0].set_value('What goes with fish?').run()
    assert app.error and attempts == ['What goes with fish?']
    next(b for b in app.button if b.label == 'Retry last message').click().run()
    assert not app.error and not app.exception
    assert attempts == ['What goes with fish?'] * 2
    assert len(app.session_state['agent_turns']) == 1


def test_table_calculation(storage, monkeypatch):
    table = storage / 'ingredients.csv'
    table.write_text('ingr,cal/g,protein(g),fat(g),carb(g)\nrice,2,0.03,0.01,0.4\n', encoding='utf-8')
    monkeypatch.setattr(planner, 'TABLE', table)
    result = planner.calculate_items([{'ref': 'ingredient:rice', 'quantity': 100}])
    assert result['values'] == dict(zip(db.KEYS, [100, 200, 3, 1, 40]))
    assert planner.food_options('rice')[0]['ref'] == 'ingredient:rice'


def test_chat_only_assistant_uses_conversation(storage, monkeypatch):
    from app import diet_pages
    received = []
    monkeypatch.setattr(diet_pages, 'configuration', lambda _: {'api_key': 'test'})
    def respond(prompt, history, config, *, context):
        received.append((prompt, context))
        return {'text': '请告诉我有哪些可选食物。', 'drafts': [], 'history': []}
    monkeypatch.setattr(diet_pages, 'run_assistant', respond)
    app = AppTest.from_file('app/main.py', default_timeout=30).run()
    app.radio[0].set_value('AI meal assistant').run()
    assert not app.exception
    assert not app.selectbox and not app.date_input and not app.text_area
    app.chat_input[0].set_value('帮我安排晚餐').run()
    assert not app.exception
    assert received[0][0] == '帮我安排晚餐'
    assert set(received[0][1]) == {'date', 'timezone'}
    tools = planner.DietTools(received[0][1])
    assert tools.call('get_daily_intake', {'date': '2026-11-21'})['count'] == 0


def test_ordinary_suggestion_needs_no_goal_or_meal_count(storage):
    from jsonschema import validate
    from src.agent.tools import TOOLS
    tools = planner.DietTools()
    schemas = {t['name']: t['parameters'] for t in TOOLS}
    validate({'date': '2026-11-21'}, schemas['get_daily_intake'])
    assert tools.call('get_daily_intake', {'date': '2026-11-21'})['count'] == 0
    args = {'date': '2026-11-21', 'meal_type': '晚餐', 'remaining_meals': None,
            'title': '龙虾晚餐', 'description': '龙虾配青菜和米饭', 'calculation_id': ''}
    validate(args, schemas['propose_meal_plan'])
    draft = tools.call('propose_meal_plan', args)['draft']
    assert draft['budget'] is None and draft['calculation'] is None
    assert db.plans('2026-11-21') == []
    db.save_profile(targets())
    assert tools.call('propose_meal_plan', args)['draft']['budget'] is None
    assert tools.call('get_nutrition_budget', {'date': '2026-11-21', 'remaining_meals': 2})['per_meal'][db.KEYS[1]] == 900


def test_reply_has_existing_records_without_budget_tool(storage):
    db.save_profile(targets(), preferences='清淡', avoid='花生')
    db.add('lunch', {'values': values()}, eaten_at='2026-11-21T12:00:00')
    client = FakeClient([response(text='龙虾可以搭配青菜和米饭。')])
    result = run_assistant('我想吃龙虾', [], {'model': 'test'}, context={'date': '2026-11-21'}, client=client)
    assert len(client.calls) == 1
    instructions = client.calls[0]['instructions']
    assert '花生' in instructions and '400.0' in instructions
    assert result['drafts'] == []


def test_connection_diagnostics_do_not_leak_secrets(caplog):
    import socket
    import ssl
    from src.agent.service import connection_error_message
    for cause, expected in [(PermissionError(13, 'private-token'), 'permissions'),
                            (socket.gaierror(-2, 'private-token'), 'DNS'),
                            (ssl.SSLError('private-token'), 'secure connection')]:
        error = RuntimeError('private-token')
        error.__cause__ = cause
        assert expected in connection_error_message(error)
    assert 'private-token' not in caplog.text
