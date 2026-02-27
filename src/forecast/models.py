from pydantic import BaseModel, Field


class ForecastResult(BaseModel):
    """Result from Chronos-Bolt time series forecast."""

    quantiles: dict[str, list[float]] = Field(
        ..., description="Predicted values per quantile level (e.g. {'0.1': [...], '0.5': [...], '0.9': [...]})"
    )
    prediction_length: int = Field(..., description="Number of predicted steps")
    history_length: int = Field(..., description="Number of historical values used")
