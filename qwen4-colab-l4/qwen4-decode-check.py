"""Compare single-user Qwen decode speed on six fixed long-context chat tasks."""

import argparse
import hashlib
import json
import random
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


MODEL = 'qwen4-35b-a3b-abliterated'
SEED = 1087
CASES = (
    ('python-edit', """Revise the Python function below and return the complete revised
function. Preserve the original order and spelling of each first occurrence. Strip
leading and trailing whitespace, skip blank strings, and deduplicate case-insensitively.
The input may be any iterable of strings. Add type hints and a docstring with an example.

def unique_labels(labels):
    result = []
    for label in labels:
        if label not in result:
            result.append(label)
    return result"""),
    ('copy-checklist', """Transcribe the handbook's seven RELEASE lines into a Markdown
checklist, keeping every word and punctuation mark after the tag. Keep the given order
and omit the tags. Below the checklist, explain in two sentences which checks happen
before the staged rollout and which checks happen afterward.

RELEASE | Confirm the signed package matches the checksum recorded in the release manifest.
ARCHIVE | Save a screenshot of the welcome page for the design folder.
RELEASE | Install the package on a clean workstation without administrator privileges.
RELEASE | Verify that a returning user can open and export a project created last year.
ARCHIVE | Add the previous quarter's build notes to the archive index.
RELEASE | Record the expected service health checks before opening the staged rollout.
RELEASE | Open the staged rollout to the internal pilot group in two separate time zones.
RELEASE | Compare error and restart counts after the pilot group has used the build.
RELEASE | Write down the person who can pause the rollout and the channel they monitor."""),
    ('support-prose', """Write a help-center answer of roughly 160 words for someone
whose offline edits did not appear on their other device. In this fictional product,
edits stay on the device until the sync icon says Up to date. Both devices must use
the same account and workspace. A local copy can be exported without a connection.
Explain how to preserve the edits first, identify the most likely cause, and give the
reader a concrete way to verify that sync worked. Use plain language and short paragraphs."""),
    ('structured-json', """Extract four inventory records into JSON. Output a JSON array,
without a code fence. Each object must have exactly these keys: item, count, location,
action. Preserve item and location wording, use an integer for count, and use the
stated next action as a complete sentence of no more than 12 words. Keep source order.

There are 14 amber clamps in the North Store. Reserve four for the morning crew.
The Receiving Cart has 6 cable reels. Move all six to the dry cabinet after inspection.
Count 21 blue trays in the South Store. Leave those trays available for order picking.
The Repair Bench holds 3 travel cases. Verify each latch before returning the cases."""),
    ('schedule-reasoning', """Find the earliest possible completion time for jobs A
through E using two identical workstations. All jobs are available at minute 0, run
without interruption, and occupy one workstation. A takes 4 minutes, B takes 7,
C takes 3 and follows A, D takes 5 and follows B, and E takes 2 and follows C and D.
Give start and end times for all jobs and explain why a faster schedule is impossible.
Then describe what changes if a third workstation becomes available at minute 4."""),
    ('sql-edit', """Write a PostgreSQL query for active products showing the total
number of units shipped in October 2026. Include active products with zero units,
returning zero for them. Sort by total units descending and break ties by product ID.
Use a half-open date range, and explain why putting the shipping filters in the
outer WHERE clause changes the result.

products(id integer, label text, active boolean)
shipment_lines(product_id integer, shipped_on date, units integer, status text)
Only records with status = 'shipped' count. Return id, label, and shipped_units."""),
)


def post(base, path, payload):
    data = json.dumps(payload).encode('utf-8')
    request = Request(f'{base}{path}', data=data, headers={'Content-Type': 'application/json'})
    try:
        with urlopen(request, timeout=600) as response:
            return json.load(response)
    except HTTPError as error:
        detail = error.read(600).decode('utf-8', errors='replace')
        raise RuntimeError(f'HTTP {error.code} from {path}: {detail}') from error


def build_prompt(base, case, assignment, target):
    randomizer = random.Random(SEED)
    colors = ('scarlet', 'violet', 'yellow', 'teal', 'brown', 'silver', 'navy')
    items = ('tools', 'crates', 'boards', 'notebooks', 'cartons', 'samples', 'labels')
    notes = [
        f'Note {index}: counted {randomizer.randrange(10, 9900)} '
        f'{randomizer.choice(colors)} {randomizer.choice(items)} '
        f'on rack {randomizer.randrange(10, 9900)}.'
        for index in range(target // 6)
    ]
    header = f'Assignment {case}\n\n{assignment}\n\nReference log for another department:'
    footer = 'End of reference log. Complete the assignment using the task details above.'
    rows = min(len(notes), target // 17)
    for _ in range(8):
        prompt = '\n'.join([header, *notes[:rows], footer])
        count = len(post(base, '/tokenize', {'content': prompt, 'add_special': False})['tokens'])
        if abs(target - count) <= 16:
            return prompt, count
        adjustment = round((target - count) / 17)
        next_rows = max(0, min(len(notes), rows + adjustment))
        if next_rows == rows:
            break
        rows = next_rows
    raise RuntimeError(f'Could not get within 16 tokens of target {target} for {case}: got {count}')


def output_warnings(case, content, completion_tokens, output_tokens, finish_reason):
    warnings = []
    words = re.findall(r'\b\w+\b', content.lower())
    if not words:
        warnings.append('empty_answer')
    elif len(words) < 20 or completion_tokens < output_tokens * 0.60:
        warnings.append('short_answer')
    if words:
        phrases = Counter(zip(*(words[offset:] for offset in range(12))))
        if max(phrases.values(), default=0) >= 4:
            warnings.append('repeated_phrase')
    if case == 'structured-json':
        try:
            records = json.loads(content)
            if not isinstance(records, list) or len(records) != 4:
                warnings.append('unexpected_json_shape')
        except json.JSONDecodeError:
            warnings.append('invalid_json')
    if finish_reason not in ('length', 'stop'):
        warnings.append('unexpected_finish_reason')
    return warnings


def run_case(base, name, case, assignment, target, output_tokens):
    prompt, input_tokens = build_prompt(base, case, assignment, target)
    started = time.monotonic()
    result = post(base, '/v1/chat/completions', {
        'model': MODEL,
        'messages': [{'role': 'user', 'content': prompt}],
        'temperature': 0,
        'seed': SEED,
        'max_tokens': output_tokens,
        'stream': False,
        'cache_prompt': False,
        'chat_template_kwargs': {'enable_thinking': False},
    })
    elapsed = time.monotonic() - started
    choice = result['choices'][0]
    content = choice['message'].get('content') or ''
    reasoning = choice['message'].get('reasoning_content') or ''
    usage = result['usage']
    timings = result.get('timings') or {}
    completion_tokens = usage['completion_tokens']
    finish_reason = choice.get('finish_reason')
    warnings = output_warnings(case, content, completion_tokens, output_tokens, finish_reason)
    if reasoning.strip():
        warnings.append('reasoning_output')
    problem = None
    if usage['prompt_tokens'] < input_tokens:
        problem = 'reported_prompt_shorter_than_tokenized_input'
    rate = timings.get('predicted_per_second')
    if not isinstance(rate, (int, float)) or rate <= 0:
        problem = problem or 'missing_decode_rate'
    return {
        'type': 'case',
        'name': name,
        'case': case,
        'status': 'error' if problem else 'warning' if warnings else 'ok',
        'problem': problem,
        'warnings': warnings,
        'input_tokens': input_tokens,
        'prompt_tokens': usage['prompt_tokens'],
        'completion_tokens': completion_tokens,
        'finish_reason': finish_reason,
        'elapsed_seconds': round(elapsed, 4),
        'timings': timings,
        'response_sha256': hashlib.sha256(content.encode('utf-8')).hexdigest(),
        'response_preview': content[:160],
    }


def run(args, emit):
    cases = []
    for case, assignment in CASES:
        try:
            row = run_case(args.base, args.name, case, assignment, args.tokens, args.output_tokens)
        except (KeyError, IndexError, TypeError, ValueError, OSError, RuntimeError) as error:
            row = {
                'type': 'case', 'name': args.name, 'case': case, 'status': 'error',
                'problem': str(error),
            }
        emit(row)
        cases.append(row)
    rates = [
        row['timings']['predicted_per_second']
        for row in cases if row['status'] != 'error'
    ]
    statuses = Counter(row['status'] for row in cases)
    emit({
        'type': 'summary',
        'name': args.name,
        'target_input_tokens': args.tokens,
        'target_output_tokens': args.output_tokens,
        'cases': len(cases),
        'successful_cases': statuses['ok'],
        'warning_cases': statuses['warning'],
        'error_cases': statuses['error'],
        'median_decode_tokens_per_second': round(statistics.median(rates), 3) if rates else None,
    })
    return int(statuses['error'] > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='http://127.0.0.1:8091')
    parser.add_argument('--tokens', type=int, default=5000, help='Target number of user-text tokens')
    parser.add_argument('--output-tokens', type=int, default=192)
    parser.add_argument('--name', default='decode', help='Configuration label in the results')
    parser.add_argument('--ledger', type=Path, help='Append results to this JSONL file')
    args = parser.parse_args()
    if args.tokens <= 1000:
        parser.error('--tokens must exceed 1000')
    if args.output_tokens <= 0:
        parser.error('--output-tokens must be positive')
    args.base = args.base.rstrip('/')

    def emit(row):
        line = json.dumps(row, ensure_ascii=True)
        print(line, flush=True)
        if args.ledger:
            with args.ledger.open('a', encoding='utf-8') as ledger:
                ledger.write(line + '\n')

    return run(args, emit)


if __name__ == '__main__':
    raise SystemExit(main())
