"""Measure a chat completion and verify retrieval across a long Qwen prompt."""

import argparse
import json
import random
import time
from urllib.request import Request, urlopen


MODEL = 'qwen4-35b-a3b-abliterated'
KEYS = {'Amber': 'NZP-4821', 'Cedar': 'QVX-6379', 'Iris': 'KTW-9053'}


def post(base, path, payload):
    data = json.dumps(payload).encode('utf-8')
    request = Request(f'{base}{path}', data=data, headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=1800) as response:
        return json.load(response)


def build_messages(records):
    randomizer = random.Random(1087)
    locations = {records // 13: 'Amber', records // 2: 'Cedar', records * 9 // 10: 'Iris'}
    colors = ('scarlet', 'violet', 'yellow', 'teal', 'brown', 'silver', 'navy')
    objects = ('tools', 'crates', 'boards', 'notebooks', 'cartons', 'samples', 'labels')
    entries = []
    for index in range(records):
        if index in locations:
            name = locations[index]
            entries.append(f'AUTHORIZED RECORD: {name} verification code is {KEYS[name]}.')
        color = randomizer.choice(colors)
        thing = randomizer.choice(objects)
        entries.append(f'Entry {index}: counted {randomizer.randrange(10, 9900)} {color} {thing} on rack {randomizer.randrange(10, 9900)}.')
    question = 'Read the log. Return only the three verification codes for Amber, Cedar, and Iris, in that order.'
    return [{'role': 'user', 'content': '\n'.join([*entries, question])}]


def main(base, tokens):
    records = max(50, tokens // 17)
    for _ in range(4):
        messages = build_messages(records)
        count = len(post(base, '/tokenize', {'content': messages[0]['content']})['tokens'])
        if tokens - 256 <= count <= tokens:
            break
        records = int(records * (tokens - 128) / count)
    else:
        raise RuntimeError(f'Could not produce a prompt close to {tokens:,} tokens.')

    print(f'Sending {count:,} content tokens.', flush=True)
    started = time.monotonic()
    result = post(base, '/v1/chat/completions', {
        'model': MODEL, 'messages': messages, 'temperature': 0, 'max_tokens': 64,
        'chat_template_kwargs': {'enable_thinking': False},
    })
    choice = result['choices'][0]
    content = choice['message'].get('content') or ''
    observed = [content.find(code) for code in KEYS.values()]
    passed = min(observed) >= 0 and observed == sorted(observed)
    prompt_tokens = result['usage']['prompt_tokens']
    print(json.dumps({
        'passed': passed and prompt_tokens >= count, 'answer': content,
        'prompt_tokens': prompt_tokens, 'finish_reason': choice['finish_reason'],
        'elapsed_seconds': round(time.monotonic() - started, 2),
        'timings': result.get('timings'),
    }), flush=True)
    if not passed or prompt_tokens < count:
        raise SystemExit('Long-context retrieval failed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='http://127.0.0.1:8091')
    parser.add_argument('--tokens', type=int, default=250000)
    args = parser.parse_args()
    main(args.base, args.tokens)
