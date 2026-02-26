"""Scenario 1: Basic DDP with 4 GPUs.

Expected: High GPU utilization, minimal sync overhead.
Learning: DDP works well when model fits in memory and interconnect is fast.

Usage:
    python -m scenarios.ddp_basic
"""

from models.simple_cnn import SimpleCNN
from simulator.config import SimConfig
from simulator.timing import TimingConfig
from simulator.engine import SimulationEngine


def run() -> None:
    model = SimpleCNN(num_classes=10)
    print(f"Model: SimpleCNN")
    print(f"  Parameters: {model.num_parameters():,}")
    print(f"  Parameter memory: {model.total_param_bytes() / 1024**2:.2f} MB")
    print()

    config = SimConfig(
        num_gpus=4,
        strategy="ddp",
        batch_size_per_gpu=4,
        num_epochs=1,
        num_steps_per_epoch=3,
        timing=TimingConfig.nvlink_profile(),
    )

    engine = SimulationEngine(model, config)
    results = engine.run()

    print(f"Strategy: {config.strategy.upper()}")
    print(f"GPUs: {config.num_gpus}")
    print(f"Timing profile: NVLink")
    print("=" * 60)

    for step_result in results["steps"]:
        step = step_result["step"]
        gpu0 = step_result["gpu_results"][0]
        print(f"\nStep {step}:")
        for key, value in gpu0.items():
            print(f"  {key:30s}: {value:8.2f} ms")

    print("\n" + "=" * 60)
    summary = results["event_summary"]
    print(f"Total events logged: {summary.get('num_events', 0)}")


if __name__ == "__main__":
    run()
