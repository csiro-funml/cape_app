from __future__ import annotations

import hmac
import json
from dataclasses import asdict, replace
from typing import Literal

from fastapi import File, Form, Query, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from demo_app_backend.config import (
    ADMIN_PASSWORD_HEADER,
    DemoConfig,
    HighlightingConfig,
    dataclass_from_mapping,
    load_backend_config,
    validate_discovery_method,
)
from demo_app_backend.session import CapeDemoSession, DiscoveryInProgressError, StaleFeedbackError
from demo_app_backend.csv_upload import MAX_CSV_BYTES, load_csv_dataset
from demo_app_backend.column_metadata import apply_column_metadata
from demo_app_backend.dataset_preview import dataset_preview
from demo_app_backend.constraints import ConstraintConflictError
from demo_app_backend.event_log import EventLog


backend_config = load_backend_config()
session = CapeDemoSession(backend_config.session)  # No data, so no run, until Setup's first upload.
DEMO_PASSWORD = backend_config.demo_password
event_log = EventLog(backend_config.event_log_dir, backend_config.workspace_id)


def _logged_feedback(payload: BaseModel | None, state: dict) -> dict:
    # An answer with no question left returns the state alone; nothing was recorded.
    result = state.get("feedback_result") or {"changed": False}
    entry = next((item for item in state["history"] if item["event_id"] == result["event_id"]), None) if result["changed"] else None
    event_log.write("feedback", run_id=state["run_id"], submitted=payload.model_dump() if payload else None,
                    changed=result["changed"], duplicate=result.get("duplicate", False), entry=entry,
                    revision=state["revision"], next_query=state["current_query"])
    return state


def _logged_run(state: dict) -> dict:
    # Feedback names its run only by run_id; this records which data and settings that run used.
    event_log.write("run_started", run_id=state["run_id"], dataset=state["dataset"], settings=state["settings"],
                    discovery=state["discovery"], metrics=state["metrics"], first_query=state["current_query"])
    return state


def _password_is_valid(value: str | None) -> bool:
    return bool(value) and hmac.compare_digest(value, backend_config.demo_password)


def _unauthorized_payload() -> dict[str, str]:
    return {"detail": "Invalid demo password."}


def _require_admin(value: str | None) -> None:
    """Admin-only routes need the admin password as well as the demo password.

    403 rather than 401, so a wrong admin password never signs anyone out of the demo.
    """
    from fastapi import HTTPException

    if not backend_config.admin_password:
        raise HTTPException(status_code=403, detail="Admin is not enabled on this server. Set CAPE_DEMO_ADMIN_PASSWORD to enable it.")
    if not value or not hmac.compare_digest(value, backend_config.admin_password):
        raise HTTPException(status_code=403, detail="Invalid admin password.")


def _state_with_backend_config(state: dict) -> dict:
    session_config = state["settings"]
    highlighting_config = asdict(backend_config.highlighting)
    return {
        **state,
        "settings": session_config,
        "highlighting": highlighting_config,
        "config": {
            "source": backend_config.config_path,
            "discovery_method_options": list(backend_config.discovery_method_options),
            "session": session_config,
            "highlighting": highlighting_config,
        },
    }


class FeedbackGuard(BaseModel):
    run_id: str | None = None
    revision: int | None = Field(default=None, ge=0)
    request_id: str | None = Field(default=None, min_length=1, max_length=128)


class AnswerRequest(FeedbackGuard):
    answer: Literal[-1, 0, 1, 2, 5]  # 5: linked, direction unsure


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    target: str
    answer: Literal[0, 1, 2, 3, 4, 5] | None = None
    mode: Literal["soft", "hard"] = "soft"
    action: Literal["set", "remove"] = "set"
    run_id: str = Field(min_length=1)
    revision: int = Field(ge=0)
    request_id: str = Field(min_length=1, max_length=128)


class ConfigUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session: dict | None = None
    highlighting: dict | None = None


class ResetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session: dict | None = None


def _validated_session_config(values: dict) -> DemoConfig:
    if not isinstance(values, dict):
        raise ValueError("session must be a JSON object")
    config = dataclass_from_mapping(DemoConfig, values, "session")
    validate_discovery_method(config.discovery_method, backend_config.discovery_method_options)
    return config


def _apply_config_update(payload: ConfigUpdateRequest) -> dict:
    global backend_config

    state = None
    session_config = _validated_session_config(payload.session) if payload.session is not None else None
    highlighting_config = backend_config.highlighting
    if payload.highlighting is not None:
        highlighting_config = dataclass_from_mapping(
            HighlightingConfig,
            payload.highlighting,
            "highlighting",
        )
    if session_config is not None:
        state = _logged_run(session.reconfigure(session_config))
    backend_config = replace(backend_config, highlighting=highlighting_config)
    return _state_with_backend_config(state or session.state())


def create_app():
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse

    app = FastAPI(title="CaPE Demo API")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            *backend_config.cors_allow_origins,
        ],
        allow_credentials=backend_config.cors_allow_credentials,
        allow_methods=list(backend_config.cors_allow_methods),
        allow_headers=list(backend_config.cors_allow_headers),
    )

    @app.middleware("http")
    async def require_demo_password(request: Request, call_next):
        path = request.url.path
        if (
            path.startswith("/api/")
            and path != "/api/health"
            and request.method != "OPTIONS"
            and not _password_is_valid(request.headers.get(backend_config.password_header))
        ):
            return JSONResponse(_unauthorized_payload(), status_code=401)
        return await call_next(request)

    @app.get("/api/admin")
    def get_admin(request: Request):
        _require_admin(request.headers.get(ADMIN_PASSWORD_HEADER))
        return {"ok": True}

    @app.get("/api/state")
    def get_state():
        return _state_with_backend_config(session.state())

    @app.get("/api/export/representative-dag")
    def get_representative_dag(run_id: str = Query(min_length=1), revision: int = Query(ge=0)):
        try:
            return JSONResponse(session.export_representative_dag(run_id, revision),
                                headers={"Cache-Control": "no-store"})
        except StaleFeedbackError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/answer")
    def post_answer(payload: AnswerRequest):
        try:
            return _state_with_backend_config(_logged_feedback(payload, session.answer(**payload.model_dump())))
        except StaleFeedbackError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/feedback")
    def post_feedback(payload: FeedbackRequest):
        try:
            return _state_with_backend_config(_logged_feedback(payload, session.feedback(**payload.model_dump())))
        except StaleFeedbackError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ConstraintConflictError as exc:
            return JSONResponse({"detail": str(exc), "conflict": {
                "path": exc.path, "run_id": payload.run_id, "revision": payload.revision,
            }}, status_code=400)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def read_upload_bundle(file: UploadFile, metadata: UploadFile | None):
        # Preview and discovery must use exactly the same validation/preprocessing.
        if file.size is not None and file.size > MAX_CSV_BYTES:
            raise HTTPException(status_code=413, detail="CSV files must be at most 10 MiB.")
        content = file.file.read(MAX_CSV_BYTES + 1)
        if len(content) > MAX_CSV_BYTES:
            raise HTTPException(status_code=413, detail="CSV files must be at most 10 MiB.")
        bundle = load_csv_dataset(content, file.filename or "observations.csv")
        if metadata is not None:
            if metadata.size is not None and metadata.size > MAX_CSV_BYTES:
                raise HTTPException(status_code=413, detail="Metadata CSV files must be at most 10 MiB.")
            metadata_content = metadata.file.read(MAX_CSV_BYTES + 1)
            if len(metadata_content) > MAX_CSV_BYTES:
                raise HTTPException(status_code=413, detail="Metadata CSV files must be at most 10 MiB.")
            bundle = apply_column_metadata(bundle, metadata_content, metadata.filename or "")
        return bundle

    @app.post("/api/datasets/preview")
    def post_dataset_preview(file: UploadFile = File(...), metadata: UploadFile | None = File(None)):
        try:
            return JSONResponse(dataset_preview(read_upload_bundle(file, metadata)),
                                headers={"Cache-Control": "no-store"})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            file.file.close()
            if metadata is not None:
                metadata.file.close()

    @app.post("/api/datasets/upload")
    def post_upload(
        file: UploadFile = File(...),
        session_json: str = Form(..., alias="session"),
        metadata: UploadFile | None = File(None),
    ):
        try:
            config = _validated_session_config(json.loads(session_json))
            bundle = read_upload_bundle(file, metadata)
            return _state_with_backend_config(_logged_run(session.reset(config=config, bundle=bundle)))
        except DiscoveryInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            file.file.close()
            if metadata is not None:
                metadata.file.close()

    @app.post("/api/config")
    def post_config(payload: ConfigUpdateRequest, request: Request):
        # Display defaults are an Admin control; Setup may still apply session settings.
        if payload.highlighting is not None:
            _require_admin(request.headers.get(ADMIN_PASSWORD_HEADER))
        try:
            return _apply_config_update(payload)
        except DiscoveryInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/reset")
    def post_reset(_payload: ResetRequest | None = None):
        try:
            payload = _payload or ResetRequest()
            config = _validated_session_config(payload.session) if payload.session is not None else None
            return _state_with_backend_config(_logged_run(session.reset(config=config)))
        except DiscoveryInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/health")
    def health():
        return {"ok": True}

    return app


app = create_app()
