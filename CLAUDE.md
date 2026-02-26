# Distributed Training Simulator

## Project Purpose
PyTorch 분산 학습(DDP/FSDP)의 동작 원리를 GPU 없이 로컬에서 시뮬레이션하고 시각화하는 교육용 프로젝트.
42dot ML Platform Engineer 면접 준비 + 분산 학습 개념 체화.

## Architecture

```
sim_torch/          # PyTorch mock library (no real tensor ops)
  tensor.py         # SimTensor: metadata-only (shape, dtype, device, nbytes)
  nn/               # SimModule, SimLinear, SimConv2d, SimBatchNorm2d, SimCrossEntropyLoss
  distributed/      # SimDDP (bucketed+overlapped AllReduce), SimFSDP (sharded params)
  optim/            # SimSGD, SimAdam (track state memory, no real updates)
  data/             # DataLoader simulation (Phase 2)
  cuda/             # Device simulation (Phase 2)
simulator/          # Training loop orchestration
  engine.py         # SimulationEngine: runs N GPUs sequentially in one process
  timing.py         # TimingConfig: configurable latencies per phase (nvlink/ethernet/slow_disk profiles)
  events.py         # EventLog + TrainingEvent: timeline event collection
  config.py         # SimConfig: top-level run configuration
models/             # Pre-built model architectures (SimpleCNN)
datasets/           # Synthetic AD dataset metadata
scenarios/          # Pre-built experiments (ddp_basic, etc.)
dashboard/          # FastAPI + Chart.js web dashboard (Phase 3)
tests/              # pytest tests
```

## Key Data Flow

```
SimConfig + TimingConfig
  → SimulationEngine.run()
    → for each epoch/step/gpu:
      → SimDDP.simulate_step() or SimFSDP.simulate_step()
        → returns timing dict (phase_ms keys)
      → logs TrainingEvent to EventLog
    → returns {config, steps[], event_summary}
```

### DDP timing keys: forward_ms, backward_ms, allreduce_ms, overlap_savings_ms, optimizer_ms, step_wall_ms
### FSDP timing keys: forward_compute_ms, forward_allgather_ms, backward_compute_ms, backward_allgather_ms, backward_reduce_scatter_ms, optimizer_ms, step_wall_ms

## Code Conventions
- Python 3.12+, uv package manager
- Type hints on all function signatures
- Comments in English
- Docstrings explaining "why" not just "what"
- Keep files under 200 lines
- Use dataclasses over plain dicts
- No real tensor computation — metadata only
- `time.sleep()` for timing simulation (Phase 2)

## Development Commands
```bash
uv sync                           # Install dependencies
uv run pytest tests/ -v           # Run tests
uv run python -m scenarios.ddp_basic  # Run DDP scenario
uv run python main.py --dashboard     # Launch dashboard (Phase 3)
```

## Implementation Phases
- Phase 1: Core simulation engine (DONE) — single-process DDP/FSDP timing simulation
- Phase 2: Multi-process GPU simulation — multiprocessing-based, real inter-process comm
- Phase 3: Dashboard — FastAPI + Chart.js 4-panel visualization
- Phase 4: Scenarios & Polish — 6 scenarios, CLI, README

## Handoff Document
Full specification: `docs/distributed-training-simulator-handoff.md`
