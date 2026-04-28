.PHONY: install run hunts plots all docker-build docker-run clean

MODEL ?= openai/gpt-5
DATA  ?= datasets/sample.json

install:
	pip install -e ".[dev]"

run:
	python -m benchmark.run --data $(DATA) --model $(MODEL)

hunts:
	python -m benchmark.runner --yes

plots:
	python -m benchmark.make_plots

all: hunts plots

docker-build:
	docker build -t cyber-defense-benchmark:latest .

docker-run:
	docker compose run --rm benchmark cdb-runner --yes

clean:
	rm -rf build/ dist/ *.egg-info benchmark/hunts/*.json outputs/*.png outputs/*.json
