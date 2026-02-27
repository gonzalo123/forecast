import logging
from typing import Annotated, Optional

from strands import tool

from forecast.client import invoke_chronos

logger = logging.getLogger(__name__)

MIN_HISTORY_LENGTH = 10
MAX_HISTORY_LENGTH = 50_000
MAX_PREDICTION_LENGTH = 1_000


@tool
def forecast_time_series(
    values: Annotated[
        list[float],
        "Historical time series values in chronological order. "
        "Values should be evenly spaced (e.g., hourly, daily). Minimum 10 values.",
    ],
    prediction_length: Annotated[
        int,
        "Number of future steps to predict. "
        "Uses the same time unit as the input data (e.g., if input is hourly, prediction_length=24 means 24 hours).",
    ],
    quantile_levels: Annotated[
        Optional[list[float]],
        "Quantile levels for confidence intervals. Default: [0.1, 0.5, 0.9]. "
        "0.5 is the median forecast, 0.1 and 0.9 define the 80% confidence band.",
    ] = None,
) -> dict:
    """Forecast future values of a time series using Chronos-Bolt (Amazon Bedrock).

    Use this tool when you need to predict future values based on historical numerical data.
    Works with any evenly-spaced time series: energy consumption, production metrics,
    temperatures, counts, sensor readings, etc.

    The tool returns predicted values at different quantile levels (default: 10th, 50th, 90th percentiles),
    providing both a median forecast and confidence bands.
    """
    try:
        if not values or len(values) < MIN_HISTORY_LENGTH:
            return {
                "status": "error",
                "content": [
                    {
                        "text": f"At least {MIN_HISTORY_LENGTH} historical values are required. Got {len(values) if values else 0}."
                    }
                ],
            }

        if len(values) > MAX_HISTORY_LENGTH:
            return {
                "status": "error",
                "content": [
                    {
                        "text": f"Maximum {MAX_HISTORY_LENGTH} historical values allowed. Got {len(values)}."
                    }
                ],
            }

        if prediction_length < 1 or prediction_length > MAX_PREDICTION_LENGTH:
            return {
                "status": "error",
                "content": [
                    {
                        "text": f"prediction_length must be between 1 and {MAX_PREDICTION_LENGTH}. Got {prediction_length}."
                    }
                ],
            }

        if quantile_levels:
            for q in quantile_levels:
                if not (0.0 < q < 1.0):
                    return {
                        "status": "error",
                        "content": [
                            {
                                "text": f"Quantile levels must be between 0 and 1 (exclusive). Got {q}."
                            }
                        ],
                    }

        # Filter NaN/None values
        clean_values = [v for v in values if v is not None and v == v]
        if len(clean_values) < MIN_HISTORY_LENGTH:
            return {
                "status": "error",
                "content": [
                    {
                        "text": f"After removing null/NaN values, only {len(clean_values)} values remain. Need at least {MIN_HISTORY_LENGTH}."
                    }
                ],
            }

        logger.info(
            f"Starting forecast: "
            f"history={len(clean_values)}, prediction_length={prediction_length}"
        )

        result = invoke_chronos(
            values=clean_values,
            prediction_length=prediction_length,
            quantile_levels=quantile_levels,
        )

        median_key = "0.5"
        median_values = result.quantiles.get(median_key, [])

        summary_lines = [
            f"Forecast generated: {result.prediction_length} steps predicted from {result.history_length} historical values.",
        ]

        if median_values:
            summary_lines.append(
                f"Median forecast range: {min(median_values):.2f} to {max(median_values):.2f}"
            )

        return {
            "status": "success",
            "content": [{"text": "\n".join(summary_lines)}],
            "metadata": {
                "quantiles": result.quantiles,
                "prediction_length": result.prediction_length,
                "history_length": result.history_length,
            },
        }

    except ValueError as e:
        return {
            "status": "error",
            "content": [{"text": f"Configuration error: {e}"}],
        }
    except RuntimeError as e:
        return {
            "status": "error",
            "content": [{"text": f"Forecast error: {e}"}],
        }
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return {
            "status": "error",
            "content": [{"text": f"Unexpected error during forecast: {e}"}],
        }
