#!/usr/bin/env python3
"""Measure cold text TTFT without mixing queue wait or prefix reuse into a profile.

Uses the delegated server's Chat Completions, Messages count_tokens, and /status.
Only Python's standard library is required. Credentials and prompt/answer text are
not written to reports. Reuse --cases and --seed for paired configuration runs.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request


class BenchmarkError(RuntimeError):
    pass


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def isolation_errors(before, after, sample, target, output_tokens, *, allow_prefix_reuse=False):
    errors = []
    delta = after['totals']['requests'] - before['totals']['requests']
    if before.get('current') is not None or after.get('current') is not None:
        errors.append('another request is active or queued')
    if delta != 1:
        errors.append(f'inference counter increased by {delta}, expected one')
    # Count rejected/cancelled inference requests too: they may not enter totals.
    def signature(record):
        return (record.get('time'), record.get('endpoint'), record.get('source'), record.get('http_status'))
    previous = {signature(r) for r in before.get('recent_requests', [])}
    recent = [r for r in after.get('recent_requests', []) if signature(r) not in previous
              and r.get('endpoint') in ('/v1/chat/completions', '/v1/messages', '/v1/responses')]
    if len(recent) != 1:
        errors.append(f'{len(recent)} new inference records, expected one')
    if sample['usage']['prompt_tokens'] != target:
        errors.append('input token count mismatch')
    cached = sample['usage'].get('prompt_tokens_details', {}).get('cached_tokens')
    if cached is None:
        cached = sample['timings'].get('cache_n')
    if (not isinstance(cached, int) or isinstance(cached, bool) or cached < 0 or
            (not allow_prefix_reuse and cached != 0)):
        errors.append('prefix reuse is nonzero or unavailable')
    if sample['usage']['completion_tokens'] != output_tokens:
        errors.append('output token count mismatch')
    return errors


class Client:
    def __init__(self, base_url, key, model, timeout):
        parsed = urllib.parse.urlsplit(base_url)
        if parsed.scheme not in ('http', 'https') or not parsed.netloc or parsed.username or parsed.password:
            raise BenchmarkError('base URL must be HTTP(S) without embedded credentials')
        if not base_url.rstrip('/').endswith('/v1'):
            raise BenchmarkError('base URL must end in /v1')
        self.root = base_url.rstrip('/')[:-3]
        self.model, self.timeout = model, timeout
        self.headers = {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key}
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, path, body=None):
        return urllib.request.Request(self.root + path, headers=self.headers,
            data=None if body is None else json.dumps(body, ensure_ascii=False).encode())

    def get(self, path, body=None):
        with self.http.open(self.request(path, body), timeout=self.timeout) as response:
            return json.load(response)

    def count(self, messages, output_tokens):
        return self.get('/v1/messages/count_tokens', {'model': self.model,
            'messages': messages, 'max_tokens': output_tokens})['input_tokens']

    def idle(self, seconds, deadline):
        stable, previous = None, None
        while time.monotonic() < deadline:
            status = self.get('/status')
            total = status['totals']['requests']
            if status.get('current') is None:
                if stable is None or total != previous:
                    stable = time.monotonic()
                if time.monotonic() - stable >= seconds:
                    return status
            else:
                stable = None
            previous = total
            time.sleep(0.5)
        raise BenchmarkError('timed out waiting for an idle model')

    def chat(self, messages, output_tokens, *, strata_prefix=None, on_content=None):
        body = {'model': self.model, 'messages': messages, 'stream': True,
            'stream_options': {'include_usage': True}, 'max_tokens': output_tokens,
            'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False}}
        if strata_prefix is not None:
            body['strata_prefix'] = strata_prefix
        start = time.perf_counter()
        first, usage, timings, finish, complete = None, None, None, None, False
        with self.http.open(self.request('/v1/chat/completions', body), timeout=self.timeout) as response:
            for raw in response:
                if not raw.startswith(b'data:'):
                    continue
                payload = raw[5:].strip()
                if payload == b'[DONE]':
                    complete = True
                    break
                event = json.loads(payload)
                if event.get('error'):
                    raise BenchmarkError(str(event['error']))
                for choice in event.get('choices', []):
                    delta = choice.get('delta') or {}
                    if delta.get('reasoning_content'):
                        raise BenchmarkError('thinking was not disabled')
                    if delta.get('content') and first is None:
                        first = time.perf_counter() - start
                    if delta.get('content') and on_content is not None:
                        on_content(delta['content'])
                    finish = choice.get('finish_reason') or finish
                usage = event.get('usage') or usage
                timings = event.get('timings') or timings
        elapsed = time.perf_counter() - start
        if not complete or first is None or not usage or not timings:
            raise BenchmarkError('incomplete SSE response or missing timing/usage data')
        return {'ttft_s': first, 'total_s': elapsed, 'usage': usage, 'timings': timings,
            'decode_tps': timings['predicted_per_second'], 'finish_reason': finish,
            'end_to_end_tps': usage['completion_tokens'] / elapsed}


PARAGRAPH = ('哈希表通过哈希函数把键映射到桶位置，使查找、插入和删除在平均情况下具有较低时间开销。'
    '当不同的键映射到同一位置时，可用链地址法或开放寻址法处理冲突。负载因子上升时，需要考虑扩容和重新分配。'
    '缓存、索引、去重和配置查询都是常见应用。实际工程还需兼顾内存使用、并发访问与最坏情况性能。')


def prepare(client, target, output_tokens, seed, run, offset):
    rng = random.Random(seed + target * 1009 + run)
    head = f'{rng.getrandbits(96):024x}\n性能测试资料。请阅读以下参考文本：\n'
    tail = '\n资料结束。请用中文详细解释哈希表的原理、冲突处理、扩容、性能和适用场景，至少写1000个汉字，不要简略回答。'
    archive = '\n'.join(f'资料段落{i}：{PARAGRAPH}' for i in range(1, max(100, target // 64)))
    message = lambda n, pad=0: [{'role': 'user', 'content': head + archive[:n] + ' x' * pad + tail}]
    desired = target - offset
    if client.count(message(0), output_tokens) > desired:
        raise BenchmarkError('requested input is shorter than the benchmark template')
    lo, hi = 0, len(archive)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if client.count(message(mid), output_tokens) <= desired - 12:
            lo = mid
        else:
            hi = mid
    for cut in range(max(0, lo - 16), lo + 17):
        have = client.count(message(cut), output_tokens)
        for padding in range(max(0, desired - have - 2), max(0, desired - have) + 4):
            candidate = message(cut, padding)
            if client.count(candidate, output_tokens) == desired:
                return candidate
    raise BenchmarkError('cannot construct the exact requested input length')


def summarize(samples, sizes):
    rows = []
    for size in sizes:
        group = [s for s in samples if s['input_tokens'] == size]
        row = {'input_tokens': size, 'runs': len(group)}
        for field in ('ttft_s', 'decode_tps', 'total_s', 'end_to_end_tps'):
            values = [s[field] for s in group]
            row[field] = {'median': statistics.median(values), 'min': min(values), 'max': max(values)}
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default=os.environ.get('EDGE0_BASE_URL', 'http://127.0.0.1:8000/v1'))
    parser.add_argument('--api-key-file', type=Path)
    parser.add_argument('--model', default='edge0_145b')
    parser.add_argument('--sizes', default='1024,2048,3072,32768,65536')
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--max-tokens', type=int, default=256)
    parser.add_argument('--seed', type=int, default=20261126)
    parser.add_argument('--idle-seconds', type=float, default=3)
    parser.add_argument('--wait-idle', type=float, default=1800)
    parser.add_argument('--timeout', type=float, default=1800)
    parser.add_argument('--max-attempts', type=int, default=10)
    parser.add_argument('--cases', type=Path, help='save/reuse synthetic requests for paired configuration runs')
    parser.add_argument('--label', default='baseline')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    try:
        sizes = list(dict.fromkeys(int(v) for v in args.sizes.split(',')))
    except ValueError:
        parser.error('--sizes must be comma-separated integers')
    if (min(sizes) < 256 or args.runs < 1 or args.max_tokens < 32 or args.max_attempts < 1
            or not all(math.isfinite(v) for v in (args.idle_seconds, args.timeout, args.wait_idle))
            or args.idle_seconds < 0 or args.timeout <= 0 or args.wait_idle <= 0):
        parser.error('invalid sizes, runs, output tokens, idle seconds or attempts')
    key = args.api_key_file.read_text().strip() if args.api_key_file else os.environ.get('EDGE0_API_KEY', '')
    if not key:
        parser.error('set EDGE0_API_KEY or --api-key-file')
    client = Client(args.base_url, key, args.model, args.timeout)
    health = client.get('/health')
    if not health.get('loaded') or max(sizes) + args.max_tokens + 8 > health['max_context']:
        parser.error('model not loaded or input/output exceeds the configured context')
    report = {'schema_version': 1, 'label': args.label, 'started_at': now(), 'model': args.model,
        'sizes': sizes, 'runs_per_size': args.runs, 'output_tokens': args.max_tokens, 'seed': args.seed,
        'thinking': False, 'temperature': 0, 'idle_seconds': args.idle_seconds,
        'samples': [], 'discarded': [], 'phase': 'warming'}
    def save():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        partial = args.out.with_suffix(args.out.suffix + '.tmp')
        partial.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        partial.replace(args.out)
    def say(phase, **values):
        report['phase'] = phase
        save()
        print(json.dumps({'phase': phase, 'label': args.label, **values}, ensure_ascii=False), flush=True)
    save()
    client.idle(args.idle_seconds, time.monotonic() + args.wait_idle)
    warm = [{'role': 'user', 'content': '暖机。请用中文详细解释哈希表，至少写500个汉字。'}]
    counted = client.count(warm, args.max_tokens)
    report['warmup'] = client.chat(warm, 64)
    offset = report['warmup']['usage']['prompt_tokens'] - counted
    report['count_to_chat_offset'] = offset
    cases = json.loads(args.cases.read_text()) if args.cases and args.cases.exists() else {}
    for size in sizes:
        for run in range(1, args.runs + 1):
            case_key = f'{size}:{run}:{args.seed}:{args.max_tokens}'
            if case_key not in cases:
                cases[case_key] = prepare(client, size, args.max_tokens, args.seed, run, offset)
                if args.cases:
                    args.cases.parent.mkdir(parents=True, exist_ok=True)
                    args.cases.write_text(json.dumps(cases, ensure_ascii=False))
            messages = cases[case_key]
            for attempt in range(1, args.max_attempts + 1):
                if attempt > 1:
                    # A completed but rejected trial may have cached this prompt.
                    # Use a new nonce instead of accidentally benchmarking a cache hit.
                    messages = prepare(client, size, args.max_tokens, args.seed + attempt * 104729, run, offset)
                    cases[case_key] = messages
                    if args.cases:
                        args.cases.write_text(json.dumps(cases, ensure_ascii=False))
                say('waiting_idle', input_tokens=size, run=run, attempt=attempt)
                before = client.idle(args.idle_seconds, time.monotonic() + args.wait_idle)
                say('measuring', input_tokens=size, run=run, attempt=attempt)
                try:
                    sample = client.chat(messages, args.max_tokens)
                except (BenchmarkError, urllib.error.URLError) as error:
                    report['discarded'].append({'input_tokens': size, 'run': run, 'error': str(error)})
                    continue
                after = client.get('/status')
                deadline = time.monotonic() + 2
                while after['totals']['requests'] == before['totals']['requests'] and time.monotonic() < deadline:
                    time.sleep(0.05)
                    after = client.get('/status')
                reasons = isolation_errors(before, after, sample, size, args.max_tokens)
                sample.update(input_tokens=size, run=run, attempt=attempt, measured_at=now(),
                    input_sha256=hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest())
                if reasons:
                    report['discarded'].append(dict(sample, reasons=reasons))
                    say('discarded', input_tokens=size, run=run, reasons=reasons)
                    continue
                report['samples'].append(sample)
                say('accepted', input_tokens=size, run=run, ttft_s=sample['ttft_s'], decode_tps=sample['decode_tps'])
                break
            else:
                raise BenchmarkError('cannot obtain an isolated sample; accepted samples were preserved')
    report['summary'] = summarize(report['samples'], sizes)
    report['finished_at'] = now()
    say('completed', accepted=len(report['samples']), discarded=len(report['discarded']))


if __name__ == '__main__':
    try:
        main()
    except (BenchmarkError, urllib.error.URLError) as error:
        raise SystemExit(str(error)) from error
