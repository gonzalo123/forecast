import logging

from strands import Agent
from strands.models.bedrock import BedrockModel

from settings import AWS_REGION, Models
from forecast import forecast_time_series

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a time series forecasting assistant powered by Amazon Chronos-Bolt.

You help users predict future values from historical numerical data. When a user provides
time series data or describes a scenario, use the forecast_time_series tool to generate
predictions.

When presenting results:
- Show the median forecast (quantile 0.5) as the main prediction
- Explain the confidence band (quantiles 0.1 and 0.9) as the uncertainty range
- Summarize trends in plain language
"""


def create_agent() -> Agent:
    """Create a Strands Agent configured for time series forecasting."""
    bedrock_model = BedrockModel(
        model_id=Models.CLAUDE_SONNET,
        region_name=AWS_REGION,
    )

    return Agent(
        model=bedrock_model,
        system_prompt=SYSTEM_PROMPT,
        tools=[forecast_time_series],
    )
