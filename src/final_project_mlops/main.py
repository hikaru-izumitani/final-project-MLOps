"""FastAPI application.

    uv run fastapi dev src/final_project_mlops/main.py     # http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import logging

from fastapi import FastAPI

from final_project_mlops.adapters.api.errors import install_error_handlers
from final_project_mlops.adapters.api.routes import router

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app() -> FastAPI:
    app = FastAPI(
        title="SBA Loan Default API",
        description="Probability that an SBA 7(a) loan is charged off, served from the MLflow Model Registry.",
        version="0.2.0",
    )
    install_error_handlers(app)
    app.include_router(router)

    @app.get("/")
    def read_root() -> dict[str, str]:
        return {"Hello": "World"}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
