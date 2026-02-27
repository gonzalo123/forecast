.PHONY: test run build

test:
	poetry run pytest -v

run:
	cd src && poetry run python cli.py forecast

build:
	docker build -t forecast .
