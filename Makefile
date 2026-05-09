# Video processing rules
INPUT_VIDEOS := $(wildcard data/input/*.mp4)
OUTPUT_VIDEOS := $(patsubst data/input/%.mp4,data/output/%.mp4,$(INPUT_VIDEOS))
STATIC := bandogram/static/index.html
WHEEL := build/$(shell uv version | tr ' ' '-')-py3-none-any.whl

all: serve

process: $(OUTPUT_VIDEOS)

data/output/%.mp4: data/input/%.mp4 $(wildcard bandogram/*.py)
	@mkdir -p data/output
	uv run bandogram track $< -b

viewer:
	npm run dev

serve:
	uv run bandogram serve

$(STATIC): $(wildcard viewer/*.jsx) $(wildcard viewer/*.css) $(wildcard viewer/*.html) package.json vite.config.js
	npm run build

build: $(WHEEL)

$(WHEEL): $(STATIC) $(wildcard bandogram/*.py)
	uv build --wheel -o build

clean:
	rm -rf .pytest_cache
	rm -rf __pycache__
	rm -rf bandogram/**/__pycache__
	rm -rf bandogram/static
	rm -rf data/output/*
	rm -rf data/cache/*
	rm -rf build/*

.PHONY: clean viewer process serve build
