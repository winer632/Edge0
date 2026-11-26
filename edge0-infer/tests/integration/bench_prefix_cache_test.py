"""No GPU: verify prefix benchmark correctness, isolation and keeping accepted steps on resume."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

TOOLS = Path(__file__).resolve().parents[2] / 'tools'
sys.path.insert(0, str(TOOLS))
spec = importlib.util.spec_from_file_location('bench_prefix_cache', TOOLS / 'bench_prefix_cache.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class FakeClient:
    def __init__(self, *args):
        self.requests = 0
        self.records = []
        self.documents = set()
        self.wrong_on = None

    def get(self, path):
        if path == '/health':
            return {'loaded': True, 'max_context': 262144}
        return {'current': None, 'totals': {'requests': self.requests}, 'recent_requests': list(self.records)}

    def idle(self, *args):
        return self.get('/status')

    def count(self, messages, n):
        return sum(len(m['content']) for m in messages)

    def chat(self, messages, n, *, on_content):
        text = messages[0]['content']
        cached = len(text) if text in self.documents else 0
        self.documents.add(text)
        self.requests += 1
        self.records.insert(0, {'time': str(self.requests), 'endpoint': '/v1/chat/completions',
            'source': 'fixture', 'http_status': 200})
        code = re.search(r'REF-\d{6}', text).group()
        on_content('REF-000000' if self.requests == self.wrong_on else code)
        return {'usage': {'prompt_tokens': self.count(messages, n), 'completion_tokens': 8,
            'prompt_tokens_details': {'cached_tokens': cached}}, 'timings': {'cache_n': cached},
            'ttft_s': .01 if cached else 1.0, 'total_s': 1.1, 'decode_tps': 25.0, 'finish_reason': 'stop'}


class PrefixBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.out, self.cases = root / 'report.json', root / 'cases.json'
        self.client = FakeClient()
        self.argv = ['bench', '--sizes', '8192', '--label', 'test', '--cases', str(self.cases), '--out', str(self.out), '--require-hit']

    def run_tool(self, *extra):
        with mock.patch.object(bench, 'Client', return_value=self.client), mock.patch.dict('os.environ', {'EDGE0_API_KEY': 'test-private-token'}), \
             mock.patch.object(sys, 'argv', self.argv + list(extra)), contextlib.redirect_stdout(io.StringIO()):
            bench.main()

    def test_reuse_and_cross_document_sequence_are_measured_without_text_or_key(self):
        self.run_tool()
        report = json.loads(self.out.read_text())
        self.assertEqual([s['phase'] for s in report['samples']], ['cold-a', 'repeat-a', 'cold-b', 'return-a'])
        self.assertTrue(all(s['correct_code'] for s in report['samples']))
        self.assertEqual([s['cached_tokens'] > 0 for s in report['samples']], [False, True, False, True])
        self.assertNotIn('test-private-token', self.out.read_text())
        self.assertNotIn('参考文档', self.out.read_text())

    def test_failed_warm_step_preserves_accepted_sample_and_resume_does_not_repeat_it(self):
        self.client.wrong_on = 2
        with self.assertRaises(bench.BenchmarkError):
            self.run_tool()
        saved = json.loads(self.out.read_text())
        self.assertEqual(len(saved['samples']), 1)
        first = saved['samples'][0]
        self.client.wrong_on = None
        self.run_tool('--resume')
        report = json.loads(self.out.read_text())
        self.assertEqual(len(report['samples']), 4)
        self.assertEqual(report['samples'][0], first)
        self.assertEqual(len(report['discarded']), 1)


if __name__ == '__main__':
    unittest.main()
