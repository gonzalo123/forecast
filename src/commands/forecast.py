import math
import random
import logging

import click

from app.agent import create_agent

logger = logging.getLogger(__name__)


def generate_sample_data(num_points: int = 100, noise: float = 0.1) -> list[float]:
    """Generate a sine wave with noise for demonstration."""
    random.seed(42)
    return [
        math.sin(2 * math.pi * i / 24) + random.gauss(0, noise)
        for i in range(num_points)
    ]


@click.command()
@click.option("--prompt", "-p", default=None, help="Custom prompt for the agent.")
def run(prompt: str | None):
    agent = create_agent()

    if prompt is None:
        values = generate_sample_data(num_points=100)
        values_str = ", ".join(f"{v:.2f}" for v in values)

        prompt = (
            f"I have the following hourly sensor readings from the last 100 hours:\n"
            f"[{values_str}]\n\n"
            f"Please forecast the next 24 hours and explain the predicted trend."
        )

    response = agent(prompt)
    click.echo(response)
