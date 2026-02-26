"""CLI entry point for the Distributed Training Simulator."""

from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Distributed Training Simulator — DDP/FSDP simulation"
    )
    parser.add_argument(
        "--scenario",
        choices=["ddp_basic", "fsdp_basic", "ddp_vs_fsdp"],
        default="ddp_basic",
        help="Simulation scenario to run (default: ddp_basic)",
    )
    parser.add_argument(
        "--gpus",
        type=int,
        default=4,
        help="Number of simulated GPUs (default: 4)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of training epochs (default: 1)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=3,
        help="Steps per epoch (default: 3)",
    )
    parser.add_argument(
        "--profile",
        choices=["default", "nvlink", "ethernet", "slow_disk"],
        default="nvlink",
        help="Timing profile (default: nvlink)",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Launch the web dashboard instead of running a scenario",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Dashboard server port (default: 8000)",
    )

    args = parser.parse_args()

    if args.dashboard:
        import uvicorn
        from dashboard.server import app

        print(f"Dashboard: http://localhost:{args.port}")
        uvicorn.run(app, host="0.0.0.0", port=args.port)
        return

    if args.scenario == "ddp_basic":
        from scenarios.ddp_basic import run
        run()
    else:
        print(f"Scenario '{args.scenario}' not yet implemented.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
