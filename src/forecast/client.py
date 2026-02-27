import json
import logging

import boto3
from botocore.config import Config

from settings import AWS_REGION, CHRONOS_ENDPOINT_ARN
from forecast.models import ForecastResult

logger = logging.getLogger(__name__)

DEFAULT_QUANTILE_LEVELS = [0.1, 0.5, 0.9]


def _get_bedrock_runtime_client():
    return boto3.client(
        "bedrock-runtime",
        region_name=AWS_REGION,
        config=Config(
            read_timeout=120,
            connect_timeout=30,
            retries={"max_attempts": 3},
        ),
    )


def invoke_chronos(
    values: list[float],
    prediction_length: int,
    quantile_levels: list[float] | None = None,
) -> ForecastResult:
    """Invoke Chronos-Bolt on Bedrock Marketplace.

    Args:
        values: Historical time series values in chronological order.
        prediction_length: Number of future steps to predict.
        quantile_levels: Quantile levels for confidence intervals.

    Returns:
        ForecastResult with predicted quantiles.

    Raises:
        ValueError: If CHRONOS_ENDPOINT_ARN is not configured.
        RuntimeError: If the Bedrock invocation fails.
    """
    if not CHRONOS_ENDPOINT_ARN:
        raise ValueError(
            "CHRONOS_ENDPOINT_ARN is not configured. "
            "Set it in your .env file with the Bedrock Marketplace endpoint ARN."
        )

    quantiles = quantile_levels or DEFAULT_QUANTILE_LEVELS

    payload = {
        "inputs": [{"target": values}],
        "parameters": {
            "prediction_length": prediction_length,
            "quantile_levels": quantiles,
        },
    }

    logger.info(
        f"Invoking Chronos-Bolt: "
        f"history_length={len(values)}, prediction_length={prediction_length}, "
        f"quantiles={quantiles}"
    )

    client = _get_bedrock_runtime_client()

    try:
        response = client.invoke_model(
            modelId=CHRONOS_ENDPOINT_ARN,
            body=json.dumps(payload),
            contentType="application/json",
            accept="application/json",
        )

        response_body = json.loads(response["body"].read())
        predictions = response_body["predictions"][0]

        quantile_data = {}
        for key, vals in predictions.items():
            level = key.replace("quantile_", "")
            quantile_data[level] = vals

        logger.info(
            f"Forecast complete: "
            f"{prediction_length} steps, {len(quantile_data)} quantiles"
        )

        return ForecastResult(
            quantiles=quantile_data,
            prediction_length=prediction_length,
            history_length=len(values),
        )

    except client.exceptions.ValidationException as e:
        raise RuntimeError(f"Chronos-Bolt validation error: {e}")
    except client.exceptions.ModelTimeoutException as e:
        raise RuntimeError(f"Chronos-Bolt timeout: {e}")
    except Exception as e:
        logger.error(f"Chronos-Bolt invocation error: {e}", exc_info=True)
        raise RuntimeError(f"Chronos-Bolt invocation failed: {e}")
