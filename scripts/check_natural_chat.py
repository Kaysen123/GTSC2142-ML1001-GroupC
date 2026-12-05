"""Check a natural meal request against synthetic empty diary data."""
import sys
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import database as db
from src.agent.service import configuration, run_assistant

if __name__ == '__main__':
    config = configuration(tomllib.loads(Path('.streamlit/secrets.toml').read_text(encoding='utf-8-sig')))
    with TemporaryDirectory() as directory:
        db.DB = Path(directory) / 'synthetic.sqlite3'
        result = run_assistant('I would like lobster. What could I serve with it?', [], config,
                               context={'date': '2026-11-21', 'timezone': 'Asia/Shanghai'})
        print(result['text'])
        print('Draft count:', len(result['drafts']))
