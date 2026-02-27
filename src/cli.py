import logging

import click

from commands.forecast import run as forecast

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)


@click.group()
def cli():
    pass


cli.add_command(cmd=forecast, name="forecast")

if __name__ == "__main__":
    cli()
