import os
from enum import StrEnum
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

ENVIRONMENT = os.getenv("ENVIRONMENT", "local")

load_dotenv(dotenv_path=BASE_DIR / "env" / ENVIRONMENT / ".env")

AWS_REGION = os.getenv("AWS_REGION", "eu-central-1")
CHRONOS_ENDPOINT_ARN = os.getenv("CHRONOS_ENDPOINT_ARN", "")


class Models(StrEnum):
    CLAUDE_SONNET = "global.anthropic.claude-sonnet-4-6"
