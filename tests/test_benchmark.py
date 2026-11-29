"""Unit tests for llama-bench output parsing and OOM detection."""

import json
import unittest

from engine.benchmark import parse_llama_bench_output
from engine.llama_runner import detect_oom


class TestBenchmarkParsing(unittest.TestCase):
    def test_parse_json_output(self) -> None:
        payload = json.dumps(
            [
                {"n_prompt": 512, "n_gen": 0, "avg_ts": 184.42},
                {"n_prompt": 0, "n_gen": 128, "avg_ts": 31.76},
            ]
        )
        pp, tg = parse_llama_bench_output(payload)
        self.assertEqual(pp, 184.42)
        self.assertEqual(tg, 31.76)

    def test_parse_markdown_table_output(self) -> None:
        table = (
            "| model | size | params | backend | ngl | test | t/s |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n"
            "| qwen2 | 1.8 GiB | 3.0 B | CUDA | 16 | pp512 | 175.10 ± 1.2 |\n"
            "| qwen2 | 1.8 GiB | 3.0 B | CUDA | 16 | tg128 | 29.45 ± 0.4 |\n"
        )
        pp, tg = parse_llama_bench_output(table)
        self.assertEqual(pp, 175.10)
        self.assertEqual(tg, 29.45)

    def test_detect_oom(self) -> None:
        self.assertTrue(detect_oom("CUDA error: out of memory at ggml-cuda.cu"))
        self.assertFalse(detect_oom("llama_model_load: loaded meta data"))


if __name__ == "__main__":
    unittest.main()
