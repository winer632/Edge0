"""No GPU: verify queue/cancellation exclusion and the streaming timing contract."""
import importlib.util
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import unittest

path = Path(__file__).resolve().parents[2] / 'tools/bench_ttft.py'
spec = importlib.util.spec_from_file_location('bench_ttft', path)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def record(time='one', status=200):
    return {'time': time, 'endpoint': '/v1/chat/completions', 'source': 'fixture', 'http_status': status}


class IsolationTests(unittest.TestCase):
    def setUp(self):
        self.before = {'totals': {'requests': 10}, 'current': None, 'recent_requests': [record('old')]}
        self.after = {'totals': {'requests': 11}, 'current': None, 'recent_requests': [record(), record('old')]}
        self.sample = {'usage': {'prompt_tokens': 1024, 'completion_tokens': 256,
            'prompt_tokens_details': {'cached_tokens': 0}}, 'timings': {'cache_n': 0}}

    def errors(self):
        return bench.isolation_errors(self.before, self.after, self.sample, 1024, 256)

    def test_single_request_is_accepted(self):
        self.assertEqual(self.errors(), [])

    def test_completed_other_request_is_rejected(self):
        self.after['totals']['requests'] = 12
        self.after['recent_requests'].insert(0, record('other'))
        self.assertTrue(self.errors())

    def test_queue_timeout_is_rejected_even_if_not_counted(self):
        self.after['recent_requests'].insert(0, record('queued-other', 429))
        self.assertTrue(any('inference records' in e for e in self.errors()))

    def test_active_other_request_is_rejected(self):
        self.after['current'] = {'endpoint': '/v1/chat/completions'}
        self.assertTrue(any('active' in e for e in self.errors()))

    def test_prefix_reuse_and_length_mismatch_are_rejected(self):
        self.sample['usage']['prompt_tokens_details']['cached_tokens'] = 12
        self.sample['usage']['completion_tokens'] = 128
        self.sample['usage']['prompt_tokens'] = 1023
        self.assertEqual(len(self.errors()), 3)

    def test_missing_cache_statistics_is_rejected(self):
        self.sample['usage']['prompt_tokens_details'] = {}
        self.sample['timings'] = {}
        self.assertTrue(any('reuse' in e for e in self.errors()))

    def test_prefix_benchmark_accepts_valid_reuse_but_still_checks_isolation(self):
        self.sample['usage']['prompt_tokens_details']['cached_tokens'] = 900
        self.assertEqual(bench.isolation_errors(self.before, self.after, self.sample, 1024, 256,
            allow_prefix_reuse=True), [])
        self.after['recent_requests'].insert(0, record('other', 429))
        self.assertTrue(bench.isolation_errors(self.before, self.after, self.sample, 1024, 256,
            allow_prefix_reuse=True))


class StreamingTests(unittest.TestCase):
    def test_empty_deltas_keepalives_usage_and_done(self):
        seen = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                seen.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                events = [': keep-alive\n\n',
                    'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n\n',
                    'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n',
                    'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":32},'
                    '"timings":{"predicted_per_second":25.0,"cache_n":0}}\n\n',
                    'data: [DONE]\n\n']
                for event in events:
                    self.wfile.write(event.encode())
                    self.wfile.flush()
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            client = bench.Client(f'http://127.0.0.1:{server.server_port}/v1', 'fixture-token', 'fixture', 10)
            content = []
            result = client.chat([{'role': 'user', 'content': 'hi'}], 32,
                                strata_prefix={'messages': 1}, on_content=content.append)
            self.assertIsNotNone(result['ttft_s'])
            self.assertEqual(result['decode_tps'], 25.0)
            self.assertNotIn('text', result)
            self.assertEqual(content, ['hello'])
            self.assertEqual(seen[0]['strata_prefix'], {'messages': 1})
            self.assertFalse(seen[0]['chat_template_kwargs']['enable_thinking'])
            self.assertTrue(seen[0]['stream_options']['include_usage'])
        finally:
            server.shutdown()
            server.server_close()
            worker.join(10)

    def test_credentials_cannot_be_embedded_in_endpoint(self):
        with self.assertRaises(bench.BenchmarkError):
            bench.Client('http://user:password@localhost/v1', 'fixture', 'fixture', 10)


if __name__ == '__main__':
    unittest.main()
