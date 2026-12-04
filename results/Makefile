# Rebuild or verify everything in this folder from the run logs. Standard library only.
.PHONY: all check test

all:
	python3 summarize.py > /dev/null
	python3 tables.py
	python3 plots.py

check:
	python3 summarize.py --check
	python3 tables.py --check
	python3 plots.py --check

test:
	python3 -m unittest discover -s tests
