"""Event logging system for tracking and visualizing training simulation."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field, asdict


@dataclass
class TrainingEvent:
    """Single event in the training timeline."""

    timestamp_ms: float        # simulation time
    gpu_id: int
    phase: str                 # "data_load", "forward", "backward", "allreduce", "optimizer", "idle"
    duration_ms: float
    metadata: dict = field(default_factory=dict)


class EventLog:
    """Collects events from all GPUs for visualization."""

    def __init__(self) -> None:
        self.events: list[TrainingEvent] = []
        self._lock = threading.Lock()

    def log(self, event: TrainingEvent) -> None:
        with self._lock:
            self.events.append(event)

    def get_events(self, gpu_id: int | None = None) -> list[TrainingEvent]:
        """Get events, optionally filtered by GPU."""
        if gpu_id is None:
            return list(self.events)
        return [e for e in self.events if e.gpu_id == gpu_id]

    def to_dicts(self) -> list[dict]:
        """Export as list of dicts."""
        return [asdict(e) for e in self.events]

    def to_json(self) -> str:
        """Export for websocket streaming to dashboard."""
        return json.dumps(self.to_dicts(), indent=2)

    def summary(self) -> dict:
        """Compute aggregate statistics across all events."""
        if not self.events:
            return {}

        total_time = max(e.timestamp_ms + e.duration_ms for e in self.events)
        gpu_ids = sorted(set(e.gpu_id for e in self.events))

        phase_totals: dict[str, float] = {}
        for event in self.events:
            phase_totals[event.phase] = (
                phase_totals.get(event.phase, 0) + event.duration_ms
            )

        return {
            "total_wall_ms": total_time,
            "num_gpus": len(gpu_ids),
            "num_events": len(self.events),
            "phase_totals_ms": phase_totals,
        }

    def clear(self) -> None:
        with self._lock:
            self.events.clear()
