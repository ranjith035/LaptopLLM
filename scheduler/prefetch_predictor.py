"""Phase 1 placeholder for predictive layer/KV resource estimation (Week 5 research)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ResourceForecast:
    """Predicted memory requirement for an upcoming inference request."""

    estimated_kv_cache_mb: float
    estimated_compute_buffer_mb: float
    recommended_context_size: int


class PrefetchPredictor:
    """Estimates KV-cache and buffer requirements from prompt length and context."""

    def forecast(
        self,
        prompt_tokens: int,
        gen_tokens: int,
        context_size: int = 2048,
        kv_bytes_per_token_kb: float = 144.0,
    ) -> ResourceForecast:
        """Estimate KV cache footprint in MiB for a given token budget."""
        active_tokens = min(context_size, max(1, prompt_tokens + gen_tokens))
        kv_mb = (active_tokens * kv_bytes_per_token_kb) / 1024.0
        compute_mb = 256.0
        return ResourceForecast(
            estimated_kv_cache_mb=round(kv_mb, 2),
            estimated_compute_buffer_mb=compute_mb,
            recommended_context_size=context_size,
        )
