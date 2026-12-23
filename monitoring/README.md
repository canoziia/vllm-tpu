# TPU vLLM Monitoring Stack (Prometheus + Grafana)

Lightweight Prometheus + Grafana monitoring stack for `vllm-tpu` on Google TPU v6e-1, adapted from `vllm-sm80`'s observability layout.

## What Is Scraped

- **vLLM `/metrics`** (`:8000/metrics`):
  - Generation & prompt throughput (`vllm:generation_tokens_total`, `vllm:prompt_tokens_total`)
  - TTFT / ITL / TPOT latency histograms
  - Speculative decoding (DFlash2 / Tree-DFlash2) draft acceptance rate & mean accepted tokens per step (`vllm:spec_decode_num_accepted_tokens_total`, `vllm:spec_decode_num_draft_tokens_total`)
  - Prefix cache & Raiden Host-RAM KV Offload hit rate (`vllm:prefix_cache_hits_total`, `vllm:kv_cache_usage_perc`)
  - Running / waiting queue depth

## Usage

```bash
cd monitoring
cp .env.example .env
chmod 600 .env
# Edit GRAFANA_ADMIN_PASSWORD and VLLM_METRICS_TARGETS
docker compose up -d   # or: podman compose up -d
```

Grafana listens on `http://127.0.0.1:13000` by default (override via `GRAFANA_LISTEN` / `GRAFANA_PORT` or forward over SSH from Colab).
