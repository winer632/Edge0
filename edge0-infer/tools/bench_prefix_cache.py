#!/usr/bin/env python3
"""Measure document-prefix reuse and cross-document isolation on a delegated server.

Reports contain hashes, timing and correctness flags, never credentials or document/answer text.
Use the same --cases file for paired server configurations. Cold-input benchmarking remains separate.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time

from bench_ttft import BenchmarkError, Client, PARAGRAPH, isolation_errors, now


def document(client, target, seed, identity):
    rng = random.Random(seed + target * 1009 + identity)
    code = f'REF-{rng.randrange(100000, 999999)}'
    head = f'{rng.getrandbits(96):024x}\n参考文档。下面是已审核的技术资料。\n'
    archive = '\n'.join(f'资料段落{i}：{PARAGRAPH}' for i in range(1, max(100, target // 64)))
    question = '问题编号0。只输出文档中的参考码，格式为 REF-六位数字。'
    def messages(cut, padding=0):
        text = archive[:cut]
        middle = len(text) // 2
        text = head + text[:middle] + f'\n本文件唯一参考码：{code}。\n' + text[middle:] + ' x' * padding
        return [{'role': 'user', 'content': text}, {'role': 'user', 'content': question}]
    lo, hi = 0, len(archive)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if client.count(messages(mid), 64) <= target - 12:
            lo = mid
        else:
            hi = mid
    for cut in range(max(0, lo - 20), lo + 21):
        have = client.count(messages(cut), 64)
        for pad in range(max(0, target - have - 2), max(0, target - have) + 5):
            value = messages(cut, pad)
            if client.count(value, 64) == target:
                return {'messages': value, 'expected_code': code}
    raise BenchmarkError('cannot construct document fixture')


def cached_tokens(sample):
    return sample['usage'].get('prompt_tokens_details', {}).get('cached_tokens', sample['timings'].get('cache_n'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default=os.environ.get('EDGE0_BASE_URL', 'http://127.0.0.1:8000/v1'))
    parser.add_argument('--api-key-file', type=Path)
    parser.add_argument('--model', default='edge0_145b')
    parser.add_argument('--sizes', default='32768,65536')
    parser.add_argument('--seed', type=int, default=20261210)
    parser.add_argument('--label', default='prefix-cache')
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', action='store_true', help='keep accepted steps and retry only a missing step')
    parser.add_argument('--require-hit', action='store_true', help='require at least 90%% reuse on each warm step')
    args = parser.parse_args()
    sizes = list(dict.fromkeys(int(n) for n in args.sizes.split(',')))
    if not sizes or min(sizes) < 8192:
        parser.error('--sizes must contain document lengths of at least 8192 tokens')
    key = args.api_key_file.read_text().strip() if args.api_key_file else os.environ.get('EDGE0_API_KEY', '')
    if not key:
        parser.error('set EDGE0_API_KEY or --api-key-file')
    client = Client(args.base_url, key, args.model, 1800)
    health = client.get('/health')
    if not health.get('loaded') or max(sizes) + 256 > health['max_context']:
        parser.error('model not loaded or document exceeds context')
    cases = json.loads(args.cases.read_text()) if args.cases.exists() else {}
    report = json.loads(args.out.read_text()) if args.resume and args.out.exists() else {
        'schema_version': 1, 'label': args.label, 'started_at': now(), 'sizes': sizes,
        'seed': args.seed, 'samples': [], 'discarded': [], 'max_output_tokens': 64}
    if report['label'] != args.label or report['sizes'] != sizes or report['seed'] != args.seed:
        parser.error('resume report parameters do not match')
    def save():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        temp = args.out.with_suffix(args.out.suffix + '.tmp')
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        temp.replace(args.out)
    def run(case, size, phase, question, *, measured=True):
        messages = [case['messages'][0], {'role': 'user', 'content':
            f'问题编号{question}。只输出文档中的参考码，格式为 REF-六位数字。'}]
        before = client.idle(3, time.monotonic() + 1800)
        answer = []
        start = time.time_ns()
        sample = client.chat(messages, 64, on_content=answer.append)
        after = client.get('/status')
        deadline = time.monotonic() + 2
        while after['totals']['requests'] == before['totals']['requests'] and time.monotonic() < deadline:
            time.sleep(.05)
            after = client.get('/status')
        errors = isolation_errors(before, after, sample, sample['usage']['prompt_tokens'],
            sample['usage']['completion_tokens'], allow_prefix_reuse=True)
        sample.update(input_size=size, phase=phase, started_epoch_ns=start, finished_epoch_ns=time.time_ns(),
            input_sha256=hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest(),
            document_sha256=hashlib.sha256(case['messages'][0]['content'].encode()).hexdigest(),
            correct_code=set(re.findall(r'REF-\d{6}', ''.join(answer))) == {case['expected_code']},
            cached_tokens=cached_tokens(sample))
        if not sample['correct_code']:
            errors.append('reference-code retrieval failed')
        if phase.startswith('cold') and sample['cached_tokens'] > 64:
            errors.append('cold document already cached; preserve accepted samples and use a fresh case')
        if measured and args.require_hit and not phase.startswith('cold'):
            if sample['cached_tokens'] < sample['usage']['prompt_tokens'] * .9:
                errors.append('warm step reused less than 90% of its input')
        if errors:
            report['discarded'].append(dict(sample, reasons=errors))
            save()
            raise BenchmarkError('step rejected; accepted steps preserved: ' + '; '.join(errors))
        if measured:
            report['samples'].append(sample)
            save()
            print(json.dumps({'label': args.label, 'size': size, 'phase': phase, 'ttft_s': sample['ttft_s'],
                'cached_tokens': sample['cached_tokens'], 'prompt_tokens': sample['usage']['prompt_tokens'],
                'correct_code': sample['correct_code']}), flush=True)
    for size in sizes:
        for identity in (0, 1):
            name = f'{size}:{args.seed}:{identity}'
            if name not in cases:
                cases[name] = document(client, size, args.seed, identity)
                args.cases.parent.mkdir(parents=True, exist_ok=True)
                args.cases.write_text(json.dumps(cases, ensure_ascii=False))
        a, b = (cases[f'{size}:{args.seed}:{i}'] for i in (0, 1))
        sequence = [(a, 'cold-a', 0), (a, 'repeat-a', 1), (b, 'cold-b', 2), (a, 'return-a', 3)]
        accepted = {(s['input_size'], s['phase']) for s in report['samples']}
        for index, (case, phase, question) in enumerate(sequence):
            if (size, phase) in accepted:
                continue
            # On resume, establish only the predecessor needed by this missing warm step.
            if args.resume and not phase.startswith('cold') and index:
                previous, _, q = sequence[index - 1]
                run(previous, size, 'prepare-cache', q, measured=False)
            run(case, size, phase, question)
    report['phase'] = 'completed'
    report['finished_at'] = now()
    save()
    print('PREFIX_BENCHMARK_COMPLETE ' + args.label, flush=True)


if __name__ == '__main__':
    try:
        main()
    except BenchmarkError as error:
        raise SystemExit(str(error)) from error
