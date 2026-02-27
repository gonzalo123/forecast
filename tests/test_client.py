import io
import json
from unittest.mock import patch, MagicMock

import pytest

from forecast.client import invoke_chronos, DEFAULT_QUANTILE_LEVELS


CHRONOS_RESPONSE = {
    "predictions": [
        {
            "quantile_0.1": [1.0, 2.0, 3.0],
            "quantile_0.5": [4.0, 5.0, 6.0],
            "quantile_0.9": [7.0, 8.0, 9.0],
        }
    ]
}


@patch("forecast.client.CHRONOS_ENDPOINT_ARN", "")
def test_missing_endpoint_arn():
    with pytest.raises(ValueError, match="CHRONOS_ENDPOINT_ARN"):
        invoke_chronos([1.0] * 10, prediction_length=3)


@patch("forecast.client.CHRONOS_ENDPOINT_ARN", "arn:aws:sagemaker:eu-central-1:123:endpoint/test")
@patch("forecast.client._get_bedrock_runtime_client")
def test_invoke_chronos_success(mock_get_client):
    mock_client = MagicMock()
    mock_client.invoke_model.return_value = {
        "body": io.BytesIO(json.dumps(CHRONOS_RESPONSE).encode())
    }
    mock_get_client.return_value = mock_client

    result = invoke_chronos([1.0, 2.0, 3.0], prediction_length=3)

    assert result.prediction_length == 3
    assert result.history_length == 3
    assert result.quantiles["0.5"] == [4.0, 5.0, 6.0]
    assert result.quantiles["0.1"] == [1.0, 2.0, 3.0]
    assert result.quantiles["0.9"] == [7.0, 8.0, 9.0]

    call_args = mock_client.invoke_model.call_args
    payload = json.loads(call_args.kwargs["body"])
    assert payload["inputs"][0]["target"] == [1.0, 2.0, 3.0]
    assert payload["parameters"]["prediction_length"] == 3
    assert payload["parameters"]["quantile_levels"] == DEFAULT_QUANTILE_LEVELS


@patch("forecast.client.CHRONOS_ENDPOINT_ARN", "arn:aws:sagemaker:eu-central-1:123:endpoint/test")
@patch("forecast.client._get_bedrock_runtime_client")
def test_invoke_chronos_custom_quantiles(mock_get_client):
    mock_client = MagicMock()
    mock_client.invoke_model.return_value = {
        "body": io.BytesIO(json.dumps(CHRONOS_RESPONSE).encode())
    }
    mock_get_client.return_value = mock_client

    invoke_chronos([1.0] * 10, prediction_length=3, quantile_levels=[0.25, 0.75])

    call_args = mock_client.invoke_model.call_args
    payload = json.loads(call_args.kwargs["body"])
    assert payload["parameters"]["quantile_levels"] == [0.25, 0.75]


@patch("forecast.client.CHRONOS_ENDPOINT_ARN", "arn:aws:sagemaker:eu-central-1:123:endpoint/test")
@patch("forecast.client._get_bedrock_runtime_client")
def test_invoke_chronos_api_error(mock_get_client):
    mock_client = MagicMock()
    mock_client.invoke_model.side_effect = Exception("Connection refused")
    mock_client.exceptions = MagicMock()
    mock_client.exceptions.ValidationException = type("ValidationException", (Exception,), {})
    mock_client.exceptions.ModelTimeoutException = type("ModelTimeoutException", (Exception,), {})
    mock_get_client.return_value = mock_client

    with pytest.raises(RuntimeError, match="Connection refused"):
        invoke_chronos([1.0] * 10, prediction_length=3)
