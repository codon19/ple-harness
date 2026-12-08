# codon-ple-harness

Agent harness for Google's Physical-Engineering's Last Exam (PLE) Kaggle
competition. Planner -> worker -> verifier, evidence ledger,
deliverable-first, MCP tool discovery, per-stage time budgets.
See `serve.py` header for design notes.

## Setup (home Mac, M4 Pro 24GB)

1. Install Docker Desktop; in Settings > Resources give it at least
   6 CPUs and 16.25 GB memory. Close heavy apps while eval runs.
2. Install uv: `curl -LsSf https://astral.sh/uv/install.sh | sh`
3. Clone the competition kit and this harness side by side:
   `git clone https://github.com/google-research/ple.git`
4. Hugging Face: accept the gated dataset terms at
   https://huggingface.co/datasets/google/physical-engineerings-last-exam
   then create a read token.
5. Harbor: `uv tool install harbor==0.20.0 --with websockets`
6. Model access for local runs (pick one, keep keys in `local.env`
   OUTSIDE this repo, never commit them):
   - AI Studio paid API key: set `model_api: gemini/gemini-4-hydrogen`
     in a local copy of submission.yaml and `GEMINI_API_KEY=...`
   - Relay / any OpenAI-compatible endpoint:
     `model_api: openai-compatible/<model>` + `model_base_url: https://...`
     and `MODEL_API_KEY=...`
   - Vertex proxy for the exact sponsored models: follow
     `ple/docs/models.md` (kit/model_proxy), keep
     `model_api: google-cloud/gemini-4-neon`.
7. Smoke check from the ple repo:
   `uv run python -m kit check ../ple-harness --env-file local.env`
8. Run a 3-task subset first (one checks, one rubric, one checks-judge):
   `uv run python eval/run.py ../ple-harness --env-file local.env --tasks data-center-site-model,fire-test-validation-memo,lv-cable-sizing`
9. Full dev set (overnight, plugged in):
   `uv run python eval/run.py ../ple-harness --env-file local.env`

## Env knobs (submission.yaml `env:`)

- `HARNESS_MODE`: `full` (default) or `worker-only` (ablation baseline)
- `REASONING_EFFORT`, `MAX_OUTPUT_TOKENS`, `COMPACT_AT_TOKENS`

## License

MIT
