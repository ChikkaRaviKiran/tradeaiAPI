"""``GET /api/vol-concepts`` — Home-page volatility checklist for NIFTY and SENSEX."""

from __future__ import annotations

from fastapi import FastAPI

from app.vol_concepts.service import checklist


def register_routes(app: FastAPI) -> None:
    @app.get("/api/vol-concepts")
    async def vol_concepts():
        return await checklist()
