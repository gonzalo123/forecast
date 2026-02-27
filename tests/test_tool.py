from unittest.mock import patch

from forecast.models import ForecastResult
from forecast.tool import forecast_time_series


VALID_VALUES = [float(i) for i in range(20)]


def test_too_few_values():
    result = forecast_time_series._tool_func(
values=[1.0, 2.0], prediction_length=5
    )
    assert result["status"] == "error"
    assert "At least 10" in result["content"][0]["text"]


def test_empty_values():
    result = forecast_time_series._tool_func(
values=[], prediction_length=5
    )
    assert result["status"] == "error"


def test_too_many_values():
    values = [1.0] * 50_001
    result = forecast_time_series._tool_func(
values=values, prediction_length=5
    )
    assert result["status"] == "error"
    assert "Maximum" in result["content"][0]["text"]


def test_prediction_length_zero():
    result = forecast_time_series._tool_func(
values=VALID_VALUES, prediction_length=0
    )
    assert result["status"] == "error"
    assert "prediction_length" in result["content"][0]["text"]


def test_prediction_length_too_large():
    result = forecast_time_series._tool_func(
values=VALID_VALUES, prediction_length=1001
    )
    assert result["status"] == "error"


def test_invalid_quantile_levels():
    result = forecast_time_series._tool_func(
values=VALID_VALUES, prediction_length=5, quantile_levels=[1.5]
    )
    assert result["status"] == "error"
    assert "Quantile" in result["content"][0]["text"]


def test_quantile_zero():
    result = forecast_time_series._tool_func(
values=VALID_VALUES, prediction_length=5, quantile_levels=[0.0]
    )
    assert result["status"] == "error"


def test_nan_filtering_leaves_too_few():
    values = [float("nan")] * 15 + [1.0] * 5
    result = forecast_time_series._tool_func(
values=values, prediction_length=5
    )
    assert result["status"] == "error"
    assert "removing null/NaN" in result["content"][0]["text"]


@patch("forecast.tool.invoke_chronos")
def test_success(mock_chronos):
    mock_chronos.return_value = ForecastResult(
        quantiles={"0.1": [1.0, 2.0], "0.5": [3.0, 4.0], "0.9": [5.0, 6.0]},
        prediction_length=2,
        history_length=20,
    )
    result = forecast_time_series._tool_func(
values=VALID_VALUES, prediction_length=2
    )
    assert result["status"] == "success"
    assert result["metadata"]["prediction_length"] == 2
    assert "0.5" in result["metadata"]["quantiles"]
    mock_chronos.assert_called_once()


@patch("forecast.tool.invoke_chronos")
def test_success_with_custom_quantiles(mock_chronos):
    mock_chronos.return_value = ForecastResult(
        quantiles={"0.25": [1.0], "0.75": [2.0]},
        prediction_length=1,
        history_length=20,
    )
    result = forecast_time_series._tool_func(
values=VALID_VALUES, prediction_length=1, quantile_levels=[0.25, 0.75]
    )
    assert result["status"] == "success"
    mock_chronos.assert_called_once_with(
        values=VALID_VALUES, prediction_length=1, quantile_levels=[0.25, 0.75]
    )


@patch("forecast.tool.invoke_chronos", side_effect=RuntimeError("Timeout"))
def test_runtime_error(mock_chronos):
    result = forecast_time_series._tool_func(
values=VALID_VALUES, prediction_length=5
    )
    assert result["status"] == "error"
    assert "Forecast error" in result["content"][0]["text"]
