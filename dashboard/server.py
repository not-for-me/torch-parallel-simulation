"""Dashboard API server."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from models.simple_cnn import SimpleCNN
from simulator.config import SimConfig
from simulator.timing import TimingConfig
from simulator.engine import SimulationEngine
from dashboard.transforms import (
    build_timeline,
    build_step_breakdown,
    calc_utilization,
    build_memory_comparison,
)

STATIC_DIR = Path(__file__).parent / "static"

# Map profile names to TimingConfig constructors
PROFILE_MAP: dict[str, Callable[[], TimingConfig]] = {
    "default": TimingConfig,
    "nvlink": TimingConfig.nvlink_profile,
    "ethernet": TimingConfig.ethernet_profile,
    "slow_disk": TimingConfig.slow_disk_profile,
}


class SimRequest(BaseModel):
    """User-configurable simulation parameters."""

    num_gpus: int = Field(default=4, ge=1, le=8)
    profile: str = Field(default="nvlink")
    num_steps: int = Field(default=3, ge=1, le=10)
    batch_size_per_gpu: int = Field(default=4, ge=1, le=32)
    bucket_size_mb: float = Field(default=25.0)


app = FastAPI(title="Distributed Training Simulator Dashboard")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/profiles")
async def get_profiles() -> dict:
    return {"profiles": list(PROFILE_MAP.keys())}


@app.post("/api/simulate")
async def simulate(req: SimRequest) -> dict:
    """Run DDP and FSDP simulations, return chart-ready data."""
    timing_factory = PROFILE_MAP.get(req.profile, TimingConfig)
    timing = timing_factory()
    model = SimpleCNN()

    memory = build_memory_comparison(model, req.num_gpus, req.bucket_size_mb)

    combined: dict[str, dict] = {}
    for strategy in ("ddp", "fsdp"):
        cfg = SimConfig(
            num_gpus=req.num_gpus,
            strategy=strategy,
            batch_size_per_gpu=req.batch_size_per_gpu,
            num_epochs=1,
            num_steps_per_epoch=req.num_steps,
            bucket_size_mb=req.bucket_size_mb,
            timing=timing,
        )
        engine = SimulationEngine(model, cfg)
        results = engine.run()
        util = calc_utilization(results, strategy)

        combined[strategy] = {
            "timeline": build_timeline(
                engine.event_log, strategy, results["steps"],
            ),
            "steps": build_step_breakdown(results, strategy),
            "utilization": util["utilization"],
            "comm_overhead": util["comm_overhead"],
            "memory": memory[strategy],
        }

    return {"config": req.model_dump(), **combined}


# Static files mounted AFTER routes so /api/* isn't shadowed
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
