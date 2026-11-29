"""Unit tests for Phase 2 KV policy, contention handling, and server command builder."""

import unittest

from engine.server_manager import build_server_command
from scheduler.gpu_scheduler import GPUScheduler, ScheduleDecision, choose_kv_policy


class TestPhase2Features(unittest.TestCase):
    def test_kv_policy_switches_to_q8_under_pressure(self) -> None:
        self.assertEqual(choose_kv_policy(context_size=2048, free_vram_mb=3800, model_size_mb=1900), ("f16", False))
        self.assertEqual(choose_kv_policy(context_size=4096, free_vram_mb=3800, model_size_mb=1900), ("q8_0", True))
        self.assertEqual(choose_kv_policy(context_size=2048, free_vram_mb=2500, model_size_mb=1900), ("q8_0", True))

    def test_ram_pressure_warning_triggers_at_80_pct(self) -> None:
        scheduler = GPUScheduler(safety_margin_mb=600.0)
        d_ok = scheduler.recommend(free_vram_mb=3500.0, free_ram_mb=6000.0, total_ram_mb=16000.0)
        d_warn = scheduler.recommend(free_vram_mb=3500.0, free_ram_mb=2000.0, total_ram_mb=16000.0)
        self.assertFalse(d_ok.ram_pressure_warning)
        self.assertTrue(d_warn.ram_pressure_warning)
        self.assertIn("RAM pressure", d_warn.reason)

    def test_build_server_command_includes_kv_and_fa(self) -> None:
        decision = ScheduleDecision(
            gpu_layers=22,
            strategy="gpu-heavy",
            usable_vram_mb=3200.0,
            reason="test",
            kv_type="q8_0",
            flash_attn=True,
        )
        cmd = build_server_command(
            server_exe="C:/LaptopLLM/llama.cpp/build-cuda/bin/Release/llama-server.exe",
            model_path="C:/LaptopLLM/models/qwen2.5-7b-q4.gguf",
            decision=decision,
            context_size=4096,
            port=8080,
        )
        self.assertIn("-ngl", cmd)
        self.assertIn("22", cmd)
        self.assertIn("-ctk", cmd)
        self.assertIn("q8_0", cmd)
        self.assertIn("-fa", cmd)


if __name__ == "__main__":
    unittest.main()
