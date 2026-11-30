"""API route modules for FasalDrishti."""

from src.api.routes.anomaly_routes import router as anomaly_router
from src.api.routes.village_routes import router as village_router
from src.api.routes.yield_routes import router as yield_router

__all__ = ["yield_router", "anomaly_router", "village_router"]
