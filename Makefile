PY ?= .venv/bin/python

.PHONY: all setup data estimate run report flights-data flights triage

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

flights-data:
	"$(PY)" src/flights_data.py

flights:
	"$(PY)" src/flights.py --effort mini

triage:
	"$(PY)" src/triage.py evaluate --effort micro
