"""Non-mutating provider check using synthetic data; never loads the user's diary."""
import json
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agent.service import configuration, make_client


def main():
    path = Path('.streamlit/secrets.toml')
    secrets = tomllib.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else {}
    config = configuration(secrets)
    if not config['api_key']:
        print('NOT VERIFIED: configure NUTRIVISION_API_KEY locally first.')
        return 2
    try:
        client = make_client(config)
        inputs = [{'role': 'user', 'content': 'Synthetic connectivity test. Call check_budget with consumed=400 and target=1800, then report the tool result.'}]
        tool = {'type': 'function', 'name': 'check_budget', 'description': 'Synthetic arithmetic test', 'strict': True,
                'parameters': {'type': 'object', 'properties': {'consumed': {'type': 'number'}, 'target': {'type': 'number'}},
                               'required': ['consumed', 'target'], 'additionalProperties': False}}
        first = client.responses.create(model=config['model'], input=inputs, tools=[tool],
            tool_choice={'type': 'function', 'name': 'check_budget'}, store=False,
            include=['reasoning.encrypted_content'], max_output_tokens=1500)
        if first.status != 'completed':
            raise ValueError('Incomplete response')
        calls = [item for item in first.output if item.type == 'function_call']
        if not calls or any(c.name != 'check_budget' for c in calls):
            raise ValueError('No valid tool call')
        inputs.extend(i.model_dump(exclude_none=True) for i in first.output)
        for call in calls:
            args = json.loads(call.arguments)
            if args != {'consumed': 400, 'target': 1800}:
                raise ValueError('Unexpected arguments')
            inputs.append({'type': 'function_call_output', 'call_id': call.call_id,
                           'output': json.dumps({'remaining': 1400})})
        second = client.responses.create(model=config['model'], input=inputs, tools=[tool], tool_choice='none',
            store=False, include=['reasoning.encrypted_content'], max_output_tokens=1500)
        if second.status != 'completed' or '1400' not in second.output_text.replace(',', ''):
            raise ValueError('Final result not verified')
        print('PASS: Responses authentication, tool arguments, call_id round trip and synthetic result verified.')
        return 0
    except Exception as exc:
        print('NOT VERIFIED: provider request failed (' + type(exc).__name__ + '). No credentials or response body printed.')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
