# Cyber Defense Benchmark

An open-source benchmark for **LLM threat-hunting agents**. Run the Docker container and you'll get a sample result on a small bundled payload.

Built by [Simbian AI](https://simbian.ai).

## Results

*Money plots dropped in here — cost efficiency, radar coverage, leaderboard snapshot. Coming with the next update.*

## Quickstart

```bash
git clone https://github.com/simbianai/cyber_defense_benchmark.git
cd cyber_defense_benchmark
cp .env.example .env   # fill in at least one API key

docker compose build
docker compose run --rm benchmark
```

That runs the harness against `datasets/sample.json` and prints a result.

### Local Python

```bash
pip install -e .
cp .env.example .env
cdb-run --data datasets/sample.json --model openai/gpt-5
```

### Picking a model

Any [LiteLLM](https://docs.litellm.ai/)-supported model:

```bash
docker compose run --rm benchmark --model anthropic/claude-sonnet-4-6
docker compose run --rm benchmark --model vertex_ai/gemini-3.1-pro-preview
```

## Full dataset

The repo ships a small sample payload so the pipeline is runnable out of the box. The full benchmark dataset is distributed separately.

- **Download:** `[DRIVE LINK TBD]`
- **Access / questions:** email `contact@simbian.ai` or see [simbian.ai](https://simbian.ai).

Once you have the full file, drop it in `datasets/` and run:

```bash
docker compose run --rm benchmark --data datasets/<your-file>.json
```

## Swapping your own harness

The benchmark is a thin wrapper. If you want to evaluate a different agent, replace [`benchmark/harness.py`](benchmark/harness.py) with your own implementation. The only contract is:

```python
def run(env: ThreatHuntEnv, model: str) -> dict: ...
```

Your harness drives `env` via `env.reset()` / `env.step(action)`, where `action` is a SQL query string and the observation is the query result.

## Citing

```bibtex
@misc{chona2026cyberdefensebenchmarkagentic,
      title={Cyber Defense Benchmark: Agentic Threat Hunting Evaluation for LLMs in SecOps}, 
      author={Alankrit Chona and Igor Kozlov and Ambuj Kumar},
      year={2026},
      eprint={2604.19533},
      archivePrefix={arXiv},
      primaryClass={cs.CR},
      url={https://arxiv.org/abs/2604.19533}, 
}
```

## License

MIT. See [`LICENSE`](LICENSE).
