from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any


CONFIG_ENV_VAR = "CAPE_DEMO_CONFIG"
PASSWORD_ENV_VAR = "CAPE_DEMO_PASSWORD"
# Admin is for the demo team. Without an admin password, Admin-only routes are disabled.
ADMIN_PASSWORD_ENV_VAR = "CAPE_DEMO_ADMIN_PASSWORD"
ADMIN_PASSWORD_HEADER = "x-admin-password"
# Where each backend appends its workspace's event log (see event_log.py). Unset, nothing is logged.
EVENT_LOG_DIR_ENV_VAR = "CAPE_DEMO_EVENT_LOG_DIR"
# start_multi_demo.sh gives each backend its workspace ID; a single backend logs as DEFAULT_WORKSPACE_ID.
WORKSPACE_ID_ENV_VAR = "CAPE_DEMO_WORKSPACE_ID"
DEFAULT_WORKSPACE_ID = "default"
DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.json")
DEFAULT_CORS_ALLOW_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
)
DEFAULT_DISCOVERY_METHOD_OPTIONS = ("linear", "arrowfm")

def _require_int(name: str, value: Any, min_value: int | None = None) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be at least {min_value}")


def _require_number(
    name: str,
    value: Any,
    min_value: float | None = None,
    max_value: float | None = None,
) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be at least {min_value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be at most {max_value}")


@dataclass(frozen=True)
class DemoConfig:
    particles: int = 500
    budget: int = 40
    screen_k: int = 200
    beta_edge: float = 10.0
    beta_dir: float = 10.0
    ess_threshold: float = 0.5
    rejuvenate_steps: int = 2
    max_parents: int = 3
    corr_screen_k: int = 6
    ridge: float = 1.0e-3
    bootstrap_n: int | None = None
    seed: int = 123
    discovery_method: str = "linear"

    def __post_init__(self) -> None:
        _require_int("particles", self.particles, min_value=1)
        _require_int("budget", self.budget, min_value=0)
        _require_int("screen_k", self.screen_k, min_value=1)
        _require_number("beta_edge", self.beta_edge, min_value=0)
        _require_number("beta_dir", self.beta_dir, min_value=0)
        _require_number("ess_threshold", self.ess_threshold, min_value=0, max_value=1)
        _require_int("rejuvenate_steps", self.rejuvenate_steps, min_value=0)
        _require_int("max_parents", self.max_parents, min_value=0)
        _require_int("corr_screen_k", self.corr_screen_k, min_value=1)
        _require_number("ridge", self.ridge, min_value=0)
        if self.bootstrap_n is not None:
            _require_int("bootstrap_n", self.bootstrap_n, min_value=1)
        _require_int("seed", self.seed)
        if not isinstance(self.discovery_method, str) or not self.discovery_method.strip():
            raise ValueError("discovery_method must be a non-empty string")


@dataclass(frozen=True)
class HighlightingConfig:
    min_link_probability: float = 0.04

    def __post_init__(self) -> None:
        _require_number("min_link_probability", self.min_link_probability, min_value=0, max_value=1)


@dataclass(frozen=True)
class BackendConfig:
    config_path: str = str(DEFAULT_CONFIG_PATH)
    demo_password: str = "cape-demo"
    admin_password: str | None = None
    password_header: str = "x-demo-password"
    cors_allow_origins: tuple[str, ...] = DEFAULT_CORS_ALLOW_ORIGINS
    cors_allow_credentials: bool = True
    cors_allow_methods: tuple[str, ...] = ("*",)
    cors_allow_headers: tuple[str, ...] = ("*",)
    discovery_method_options: tuple[str, ...] = DEFAULT_DISCOVERY_METHOD_OPTIONS
    event_log_dir: str | None = None
    workspace_id: str = DEFAULT_WORKSPACE_ID
    session: DemoConfig = DemoConfig()
    highlighting: HighlightingConfig = HighlightingConfig()


def load_backend_config(path: str | Path | None = None) -> BackendConfig:
    config_path = Path(path or os.environ.get(CONFIG_ENV_VAR, DEFAULT_CONFIG_PATH))
    raw = _load_json_object(config_path) if config_path.exists() else {}
    config = BackendConfig(
        config_path=str(config_path),
        demo_password=str(raw.get("demo_password", BackendConfig.demo_password)),
        admin_password=raw.get("admin_password") or None,
        password_header=str(raw.get("password_header", BackendConfig.password_header)).lower(),
        cors_allow_origins=_tuple_of_str(raw.get("cors_allow_origins", DEFAULT_CORS_ALLOW_ORIGINS)),
        cors_allow_credentials=bool(raw.get("cors_allow_credentials", BackendConfig.cors_allow_credentials)),
        cors_allow_methods=_tuple_of_str(raw.get("cors_allow_methods", BackendConfig.cors_allow_methods)),
        cors_allow_headers=_tuple_of_str(raw.get("cors_allow_headers", BackendConfig.cors_allow_headers)),
        discovery_method_options=_tuple_of_str(
            raw.get("discovery_method_options", DEFAULT_DISCOVERY_METHOD_OPTIONS)
        ),
        session=dataclass_from_mapping(DemoConfig, raw.get("session", {}), "session"),
        highlighting=dataclass_from_mapping(
            HighlightingConfig,
            raw.get("highlighting", {}),
            "highlighting",
        ),
    )

    env_password = os.environ.get(PASSWORD_ENV_VAR)
    if env_password is not None:
        config = replace(config, demo_password=env_password)
    env_admin_password = os.environ.get(ADMIN_PASSWORD_ENV_VAR)
    if env_admin_password:
        config = replace(config, admin_password=env_admin_password)
    config = replace(
        config,
        event_log_dir=os.environ.get(EVENT_LOG_DIR_ENV_VAR) or None,
        workspace_id=os.environ.get(WORKSPACE_ID_ENV_VAR) or DEFAULT_WORKSPACE_ID,
    )
    validate_discovery_method(config.session.discovery_method, config.discovery_method_options)
    return config


def validate_discovery_method(
    discovery_method: str, discovery_method_options: tuple[str, ...]
) -> None:
    if discovery_method not in discovery_method_options:
        allowed = ", ".join(discovery_method_options)
        raise ValueError(f"discovery_method must be one of: {allowed}")


def _load_json_object(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Backend config must be a JSON object: {path}")
    return data


def dataclass_from_mapping(cls, data: Any, field_name: str):
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise ValueError(f"Backend config field '{field_name}' must be an object")

    allowed = {field.name for field in fields(cls)}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"Unknown {field_name} config field(s): {', '.join(unknown)}")
    return cls(**data)


def _tuple_of_str(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, (list, tuple)):
        raise ValueError("Expected a string or list of strings")
    return tuple(str(item) for item in value)
