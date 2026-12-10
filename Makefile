PY ?= .venv/bin/python

.PHONY: all setup data estimate run report

all: data run report

setup:
	uv venv -p 3.12 .venv
	uv pip install -p .venv -r requirements.txt

data:
	"$(PY)" src/data.py

estimate:
	"$(PY)" src/sweep.py --dry-run

run:
	"$(PY)" src/sweep.py

report:
	"$(PY)" src/report.py
