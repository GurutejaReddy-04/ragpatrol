"""
RAGPatrol configuration management using pydantic-settings.

Loads baseline parameters from config.yaml while strictly injecting credentials
(such as API keys) via environment variables to guarantee zero secret leakage.
"""

import logging
import math
import os
import threading
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from harness.exceptions import ConfigValidationError

logger = logging.getLogger(__name__)


def load_env_file(dotenv_path: str | None = None) -> None:
    """Explicitly load environment variables from .env without overriding OS env."""
    load_dotenv(dotenv_path=dotenv_path, override=False)


class TargetAPIConfig(BaseModel):
    """Network connection parameters for the target RAG API under test."""

    base_url: str = Field(default="http://127.0.0.1:8000", description="Base URL of the RAG service.")
    timeout_seconds: float = Field(default=30.0, gt=0.0, description="Network request timeout in seconds.")
    max_retries: int = Field(default=3, ge=0, description="Max retry attempts on transient network errors.")
    retry_backoff_factor: float = Field(default=1.5, ge=1.0, description="Exponential backoff factor for retries.")
    cache_flush_endpoint: str | None = Field(
        default=None,
        description="Optional HTTP POST endpoint on target API for cold-pass cache invalidation.",
    )
    send_no_cache_on_cold: bool = Field(
        default=False,
        description="Send Cache-Control: no-cache header during cold-cache evaluation passes.",
    )


class TestsetConfig(BaseModel):
    """Location and metadata for the evaluation question dataset."""

    __test__ = False
    path: str = Field(default="testset/questions.yaml", description="Path to versioned test questions YAML.")


class StorageConfig(BaseModel):
    """Persistence configuration for benchmark runs and metric history."""

    database_url: str = Field(
        default="sqlite:///eval_runs.db",
        description="SQLAlchemy database URL (SQLite, PostgreSQL).",
    )


class RetrievalMetricConfig(BaseModel):
    """Regression thresholds for retrieval quality."""

    min_precision: float = Field(default=0.70, ge=0.0, le=1.0)
    min_recall: float = Field(default=0.70, ge=0.0, le=1.0)
    min_f1: float = Field(default=0.70, ge=0.0, le=1.0)


class FaithfulnessMetricConfig(BaseModel):
    """Regression thresholds and weighting for answer groundedness."""

    min_score: float = Field(default=0.75, ge=0.0, le=1.0)
    embedding_weight: float = Field(default=0.40, ge=0.0, le=1.0)
    llm_judge_weight: float = Field(default=0.60, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_weights(self) -> "FaithfulnessMetricConfig":
        if not (math.isfinite(self.embedding_weight) and math.isfinite(self.llm_judge_weight)):
            raise ValueError("embedding_weight and llm_judge_weight must be finite numbers.")
        if self.embedding_weight < 0.0 or self.llm_judge_weight < 0.0:
            raise ValueError("embedding_weight and llm_judge_weight must be non-negative.")
        total = self.embedding_weight + self.llm_judge_weight
        if total <= 0.0 or total > 1.0 + 1e-9:
            raise ValueError(f"embedding_weight + llm_judge_weight must be in (0.0, 1.0], got {total}.")
        return self


class LatencyMetricConfig(BaseModel):
    """Performance SLA ceilings in milliseconds."""

    max_p95_ms: float = Field(default=2500.0, gt=0.0)
    max_p99_ms: float = Field(default=5000.0, gt=0.0)


class MetricsConfig(BaseModel):
    """Collection of evaluation metric targets and thresholds."""

    retrieval: RetrievalMetricConfig = Field(default_factory=RetrievalMetricConfig)
    faithfulness: FaithfulnessMetricConfig = Field(default_factory=FaithfulnessMetricConfig)
    latency: LatencyMetricConfig = Field(default_factory=LatencyMetricConfig)


class JudgeConfig(BaseModel):
    """LLM-as-a-judge provider and generation settings."""

    provider: str = Field(default="gemini", description="LLM provider: gemini, openai, etc.")
    model: str = Field(default="gemini-2.5-flash", description="Model identifier for judge scoring.")
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)


class NamedConfig(BaseModel):
    """Named configuration profile with target URL and per-query parameter overrides."""

    base_url: str = Field(default="http://127.0.0.1:8000", description="Target base URL.")
    env_overrides: dict[str, str] = Field(
        default_factory=dict, description="Environment-style overrides mapped to query params."
    )
    query_params: dict[str, Any] = Field(
        default_factory=dict, description="Explicit request payload overrides for target /query."
    )

    def to_query_payload(self) -> dict[str, Any]:
        """Translate named config overrides into a deterministic /query payload dict without mutating os.environ."""
        payload: dict[str, Any] = {}
        enable_rerank = self.env_overrides.get("ENABLE_RERANKER")
        if enable_rerank is not None:
            payload["enable_rerank"] = str(enable_rerank).strip().lower() in ("true", "1", "yes")

        web_thresh = self.env_overrides.get("WEB_SEARCH_FALLBACK_THRESHOLD")
        if web_thresh is not None:
            try:
                val = float(web_thresh)
            except ValueError:
                logger.warning("Invalid WEB_SEARCH_FALLBACK_THRESHOLD value %r in config; ignoring.", web_thresh)
            else:
                if not math.isfinite(val):
                    raise ConfigValidationError(
                        f"WEB_SEARCH_FALLBACK_THRESHOLD must be a finite float, got {web_thresh!r}."
                    )
                payload["web_search_threshold"] = val

        payload.update(self.query_params)
        return payload


class HarnessSettings(BaseSettings):
    """
    RAGPatrol evaluation harness configuration settings.

    Reads baseline parameters from `config.yaml` and overlays sensitive secrets
    directly from system environment variables.
    """

    model_config = SettingsConfigDict(
        env_file=None,
        extra="ignore",
    )

    # Core sections
    target_api: TargetAPIConfig = Field(default_factory=TargetAPIConfig)
    testset: TestsetConfig = Field(default_factory=TestsetConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    configs: dict[str, NamedConfig] = Field(default_factory=dict)

    # Secrets strictly mapped via environment variables
    citebase_api_key: str | None = Field(
        default=None,
        description="Tenant API key injected via CITEBASE_API_KEY or BOOTSTRAP_API_KEY.",
    )
    judge_api_key: str | None = Field(
        default=None,
        description="LLM Judge API key injected via JUDGE_API_KEY or GEMINI_API_KEY.",
    )

    @classmethod
    def load_from_yaml(cls, config_path: str = "config.yaml") -> "HarnessSettings":
        """
        Load configuration from YAML file, layering in environment variable overrides.

        Prevents secrets from being hardcoded into configuration files.
        """
        data: dict[str, Any] = {}
        path = Path(config_path)

        if path.exists():
            try:
                with open(path, encoding="utf-8") as f:
                    raw_data = yaml.safe_load(f)
            except Exception as e:
                logger.error("Failed to parse config file at %s: %s", config_path, e)
                raise ConfigValidationError(f"Invalid YAML config file: {e}") from e

            if raw_data is not None:
                if not isinstance(raw_data, dict):
                    raise ConfigValidationError(
                        f"Invalid YAML config root in {config_path}: expected a mapping/dict, "
                        f"got {type(raw_data).__name__}."
                    )
                data = raw_data
            logger.info("Loaded baseline configuration from %s", config_path)
        else:
            logger.warning("Config file %s not found. Falling back to default settings.", config_path)

        # Environment variable overrides for target API and storage
        env_base_url = os.getenv("TARGET_BASE_URL") or os.getenv("CITEBASE_BASE_URL")
        if env_base_url:
            if not isinstance(data.get("target_api"), dict):
                data["target_api"] = {}
            data["target_api"]["base_url"] = env_base_url

        env_flush_endpoint = os.getenv("CACHE_FLUSH_ENDPOINT")
        if env_flush_endpoint:
            if not isinstance(data.get("target_api"), dict):
                data["target_api"] = {}
            data["target_api"]["cache_flush_endpoint"] = env_flush_endpoint

        env_db_url = os.getenv("DATABASE_URL")
        if env_db_url:
            if not isinstance(data.get("storage"), dict):
                data["storage"] = {}
            data["storage"]["database_url"] = env_db_url

        # Inject sensitive secrets directly from OS environment
        citebase_key = os.getenv("CITEBASE_API_KEY") or os.getenv("BOOTSTRAP_API_KEY")
        judge_key = os.getenv("JUDGE_API_KEY") or os.getenv("GEMINI_API_KEY")

        settings = cls(
            **data,
            citebase_api_key=citebase_key,
            judge_api_key=judge_key,
        )
        return settings

    def validate_env(self, require_judge_key: bool = False, require_target_key: bool = False) -> None:
        """
        Verify that necessary environment variables are set before starting an eval run.

        Raises ConfigValidationError early so we fail loudly instead of mid-benchmark.
        """
        missing: list[str] = []

        if require_target_key and not self.citebase_api_key:
            missing.append("CITEBASE_API_KEY (or BOOTSTRAP_API_KEY)")

        if require_judge_key and not self.judge_api_key:
            missing.append("JUDGE_API_KEY (or GEMINI_API_KEY)")

        if missing:
            msg = f"Missing required environment credentials: {', '.join(missing)}"
            logger.error(msg)
            raise ConfigValidationError(msg)

        logger.info("Environment credentials validation passed.")


# Global configuration cache (thread-safe, keyed by resolved config path)
_SETTINGS_CACHE: dict[str, HarnessSettings] = {}
_SETTINGS_LOCK = threading.RLock()


def reset_settings() -> None:
    """Clear the cached configuration instances (intended for tests or config reload)."""
    with _SETTINGS_LOCK:
        _SETTINGS_CACHE.clear()


def get_settings(config_path: str = "config.yaml") -> HarnessSettings:
    """Return thread-safe configuration instance initialized from config_path and environment."""
    resolved = str(Path(config_path).resolve())
    with _SETTINGS_LOCK:
        cached = _SETTINGS_CACHE.get(resolved)
        if cached is None:
            cached = HarnessSettings.load_from_yaml(config_path)
            _SETTINGS_CACHE[resolved] = cached
        return cached
