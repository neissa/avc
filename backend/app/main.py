from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.database import init_db
from app.routers import analysis, cases, viewer
from app.schemas import SystemCapabilities
from app.services.analysis_pipeline import get_engine_capabilities
from app.services.llm_report_service import CLINICAL_DISCLAIMER, get_configured_llm_providers


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Plateforme d'analyse des AVC hémorragiques sur séries DICOM Scanner (CT) et IRM.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"detail": f"Erreur interne lors du traitement : {exc}"},
    )

app.include_router(cases.router)
app.include_router(viewer.router)
app.include_router(analysis.router)


@app.get("/api/health")
def health_check():
    return {"status": "ok", "app": settings.app_name, "version": settings.app_version}


@app.get("/api/capabilities", response_model=SystemCapabilities)
def system_capabilities():
    eng = get_engine_capabilities()
    return SystemCapabilities(
        app_name=settings.app_name,
        version=settings.app_version,
        ai_engine_mode=eng["ai_engine_mode"],
        pytorch_available=eng["pytorch_available"],
        cuda_available=eng["cuda_available"],
        weights_loaded=eng["weights_loaded"],
        llm_default_provider=settings.llm_provider,
        configured_llm_providers=get_configured_llm_providers(),
        disclaimer=CLINICAL_DISCLAIMER,
    )
