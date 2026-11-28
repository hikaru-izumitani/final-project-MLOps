"""FastAPI application.

    uv run fastapi dev src/final_project_mlops/main.py     # http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request

from final_project_mlops.adapters.api.errors import install_error_handlers
from final_project_mlops.adapters.api.routes import router
from final_project_mlops.bootstrap import monitoring_status, warm_up

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Runs once when the server starts: load models and explainers before the
    first request (set WARM_UP_MODELS=false to skip, e.g. when MLflow is not up)."""
    app.state.warm_up = warm_up()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        lifespan=lifespan,
        title="SBA Loan Default API",
        description="Probability that an SBA 7(a) loan is charged off, served from the MLflow Model Registry.",
        version="0.3.0",
    )
    install_error_handlers(app)
    app.include_router(router)

    @app.get("/")
    def read_root() -> dict[str, str]:
        return {"Hello": "World"}

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        """Liveness, which models were loaded at startup, and whether Arize is on
        (with the number of records waiting to be resent)."""
        return {
            "status": "ok",
            "warm_up": getattr(request.app.state, "warm_up", []),
            "monitoring": monitoring_status(),
        }

    return app


app = create_app()
