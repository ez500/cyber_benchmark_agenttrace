.PHONY: install run docker-build docker-run clean

MODEL ?= openai/gpt-5
DATA  ?= datasets/sample.json

install:
	pip install -e ".[dev]"

run:
	python -m benchmark.run --data $(DATA) --model $(MODEL)

docker-build:
	docker build -t cyber-defense-benchmark:latest .

docker-run:
	docker compose run --rm benchmark --data $(DATA) --model $(MODEL)

clean:
	rm -rf results/ build/ dist/ *.egg-info
