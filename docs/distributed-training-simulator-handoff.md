# Distributed Training Simulator — Claude Code Handoff Document

> **Purpose**: PyTorch 분산 학습(DDP/FSDP)의 동작 원리를 로컬 환경에서 시뮬레이션하고 시각화하는 교육용 프로젝트
> **Author**: 조우진 (Woojin Joe)
> **Target**: 42dot ML Platform Engineer 면접 준비 + 분산 학습 개념 체화
> **Date**: 2026-02-26

---

## 1. Project Overview

### 1.1 What & Why

자율주행 ML 플랫폼에서 분산 학습이 어떻게 동작하는지를 **GPU 없이 로컬 머신에서 시뮬레이션**하는 프로젝트.

핵심 가치:
- 이론을 코드로 체화 (hands-on understanding)
- 각 phase(data loading → forward → backward → grad sync → optimizer step)의 **시간 비용을 시뮬레이션**하여 병목을 시각적으로 확인
- DDP vs FSDP의 동작 차이를 눈으로 비교
- 면접에서 "직접 시뮬레이션을 만들어 실험해봤다"는 시그널

### 1.2 Design Philosophy

- **PyTorch 인터페이스 유지**: 실제 `torch.nn`, `torch.distributed` API와 동일한 인터페이스의 mock 구현
- **프로세스 기반 GPU 시뮬레이션**: 각 "GPU"를 별도 Python 프로세스로 표현
- **시간 시뮬레이션**: 실제 연산 대신 `time.sleep()`으로 각 phase의 비용을 시뮬레이션
- **Observability 내장**: 모든 이벤트를 로깅하고 실시간 대시보드로 시각화

### 1.3 Non-Goals

- 실제 텐서 연산을 수행하지 않음 (수학적 정확성은 목표가 아님)
- 실제 GPU 메모리 관리를 구현하지 않음 (메모리 사용량은 추정치로 시뮬레이션)
- 프로덕션 수준의 코드 품질이 아닌 **학습/데모 목적**

---

## 2. Architecture

### 2.1 High-Level Structure

```
distributed-training-sim/
|
|-- sim_torch/                    # PyTorch mock library
|   |-- __init__.py
|   |-- tensor.py                 # SimTensor (metadata only, no real computation)
|   |-- nn/
|   |   |-- __init__.py
|   |   |-- module.py             # SimModule (base class)
|   |   |-- layers.py             # SimLinear, SimConv2d, etc.
|   |   |-- loss.py               # SimCrossEntropyLoss, etc.
|   |-- optim/
|   |   |-- __init__.py
|   |   |-- optimizer.py          # SimSGD, SimAdam
|   |-- distributed/
|   |   |-- __init__.py
|   |   |-- backend.py            # Process group, init_process_group
|   |   |-- ddp.py                # SimDistributedDataParallel
|   |   |-- fsdp.py               # SimFullyShardedDataParallel
|   |   |-- comm.py               # AllReduce, AllGather, ReduceScatter simulation
|   |-- data/
|   |   |-- __init__.py
|   |   |-- dataset.py            # SimDataset
|   |   |-- dataloader.py         # SimDataLoader with prefetch simulation
|   |   |-- sampler.py            # SimDistributedSampler
|   |-- cuda/
|   |   |-- __init__.py
|   |   |-- device.py             # SimDevice, SimCUDA (memory tracking)
|   |-- amp.py                    # Mixed precision simulation
|
|-- models/
|   |-- __init__.py
|   |-- simple_cnn.py             # Toy CNN model (small)
|   |-- bevformer_mock.py         # BEVFormer-like model (large, for FSDP demo)
|
|-- datasets/
|   |-- __init__.py
|   |-- ad_dataset.py             # Autonomous Driving dataset generator
|                                 #   (synthetic: multi-cam images + point cloud + labels)
|
|-- simulator/
|   |-- __init__.py
|   |-- engine.py                 # Main training loop orchestrator
|   |-- timing.py                 # Time cost model (configurable latencies)
|   |-- events.py                 # Event logging system
|   |-- config.py                 # Simulation configuration
|
|-- dashboard/
|   |-- __init__.py
|   |-- server.py                 # Flask/FastAPI lightweight server
|   |-- static/
|   |   |-- index.html            # Single-page dashboard
|   |   |-- dashboard.js          # Real-time visualization (Chart.js or similar)
|   |   |-- style.css
|
|-- scenarios/
|   |-- ddp_basic.py              # Scenario 1: Basic DDP, 4 GPUs
|   |-- fsdp_basic.py             # Scenario 2: Basic FSDP, 4 GPUs
|   |-- ddp_vs_fsdp.py            # Scenario 3: Side-by-side comparison
|   |-- data_bottleneck.py        # Scenario 4: Slow data loading → GPU idle
|   |-- comm_bottleneck.py        # Scenario 5: Slow interconnect → sync delay
|   |-- mixed_precision.py        # Scenario 6: AMP effect on throughput
|
|-- tests/
|   |-- test_ddp.py
|   |-- test_fsdp.py
|   |-- test_dataloader.py
|   |-- test_timing.py
|
|-- main.py                       # CLI entry point
|-- requirements.txt
|-- README.md
```

### 2.2 Component Diagram

```
+------------------------------------------------------------------+
|                        main.py (CLI)                             |
|  --scenario ddp_basic --gpus 4 --epochs 3 --dashboard            |
+------------------------------------------------------------------+
         |                                        |
         v                                        v
+-------------------+                  +---------------------+
|    Simulator      |                  |     Dashboard       |
|    Engine         |  -- events -->   |     Server          |
|                   |  (websocket)     |  (Flask + Chart.js) |
+-------------------+                  +---------------------+
         |
         | spawns N processes (one per "GPU")
         v
+-------------------+  +-------------------+  +-------------------+
|   GPU Process 0   |  |   GPU Process 1   |  |   GPU Process 2   |
|                   |  |                   |  |                   |
| +---------------+ |  | +---------------+ |  | +---------------+ |
| | SimDataLoader | |  | | SimDataLoader | |  | | SimDataLoader | |
| +-------+-------+ |  | +-------+-------+ |  | +-------+-------+ |
|         |          |  |         |          |  |         |          |
| +-------v-------+ |  | +-------v-------+ |  | +-------v-------+ |
| |   SimModel    | |  | |   SimModel    | |  | |   SimModel    | |
| | (DDP or FSDP) | |  | | (DDP or FSDP) | |  | | (DDP or FSDP) | |
| +-------+-------+ |  | +-------+-------+ |  | +-------+-------+ |
|         |          |  |         |          |  |         |          |
| +-------v-------+ |  | +-------v-------+ |  | +-------v-------+ |
| | SimOptimizer  | |  | | SimOptimizer  | |  | | SimOptimizer  | |
| +---------------+ |  | +---------------+ |  | +---------------+ |
+-------------------+  +-------------------+  +-------------------+
         |                      |                      |
         +----------+-----------+----------+-----------+
                    |                      |
           +--------v--------+    +--------v--------+
           | Shared Memory / |    |   Event Queue   |
           | mp.Queue (comm) |    | (for dashboard) |
           +-----------------+    +-----------------+
```

---

## 3. Core Components — Detailed Specification

### 3.1 SimTensor

실제 연산 없이 **shape, dtype, device 메타데이터**만 추적하는 텐서.

```python
class SimTensor:
    """Tracks metadata only. No actual computation."""
    def __init__(self, shape: tuple, dtype: str = "float32", device: str = "cpu"):
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.nbytes = self._calc_bytes()  # for memory tracking

    def _calc_bytes(self) -> int:
        elements = 1
        for s in self.shape:
            elements *= s
        dtype_sizes = {"float32": 4, "float16": 2, "bfloat16": 2, "int64": 8}
        return elements * dtype_sizes.get(self.dtype, 4)

    def to(self, device: str) -> "SimTensor":
        """Simulate H2D / D2H transfer."""
        new = SimTensor(self.shape, self.dtype, device)
        return new

    def size(self) -> tuple:
        return self.shape
```

### 3.2 SimModule (nn.Module mock)

```python
class SimModule:
    """Base class mirroring torch.nn.Module interface."""
    def __init__(self):
        self._parameters: Dict[str, SimTensor] = {}
        self._modules: Dict[str, SimModule] = {}
        self.training = True

    def parameters(self) -> Iterator[SimTensor]:
        for p in self._parameters.values():
            yield p
        for m in self._modules.values():
            yield from m.parameters()

    def num_parameters(self) -> int:
        return sum(p.shape[0] * (p.shape[1] if len(p.shape) > 1 else 1)
                   for p in self.parameters())

    def forward(self, x: SimTensor) -> SimTensor:
        raise NotImplementedError

    def __call__(self, x: SimTensor) -> SimTensor:
        return self.forward(x)

    def to(self, device: str) -> "SimModule":
        for name, p in self._parameters.items():
            self._parameters[name] = p.to(device)
        for m in self._modules.values():
            m.to(device)
        return self
```

### 3.3 Timing Model — 시뮬레이션의 핵심

각 phase의 소요 시간을 설정 가능한 파라미터로 모델링. 이것이 시뮬레이션의 핵심 엔진.

```python
@dataclass
class TimingConfig:
    """Configurable latencies for each phase of training."""

    # --- Data Loading ---
    disk_read_ms_per_mb: float = 2.0         # SSD read speed
    cpu_preprocess_ms_per_sample: float = 5.0 # decode + augment
    h2d_transfer_ms_per_mb: float = 0.5       # PCIe bandwidth

    # --- Compute ---
    forward_ms_per_gflop: float = 0.1         # GPU compute speed
    backward_ms_per_gflop: float = 0.15       # ~1.5x forward

    # --- Communication ---
    allreduce_latency_ms: float = 1.0         # fixed overhead per op
    allreduce_ms_per_mb: float = 0.2          # bandwidth-dependent
    allgather_ms_per_mb: float = 0.25         # FSDP: slightly more expensive
    reduce_scatter_ms_per_mb: float = 0.25

    # --- Interconnect profiles ---
    @staticmethod
    def nvlink_profile() -> "TimingConfig":
        """High-bandwidth intra-node (NVLink)."""
        return TimingConfig(
            allreduce_latency_ms=0.5,
            allreduce_ms_per_mb=0.05,
        )

    @staticmethod
    def ethernet_profile() -> "TimingConfig":
        """Low-bandwidth inter-node (10GbE)."""
        return TimingConfig(
            allreduce_latency_ms=5.0,
            allreduce_ms_per_mb=2.0,
        )

    @staticmethod
    def slow_disk_profile() -> "TimingConfig":
        """HDD or network storage — shows data loading bottleneck."""
        return TimingConfig(
            disk_read_ms_per_mb=20.0,  # 10x slower
            cpu_preprocess_ms_per_sample=15.0,
        )
```

### 3.4 DDP Simulation

DDP의 핵심 동작: 모든 GPU에 모델 full copy → forward/backward 독립 → gradient AllReduce → sync update.

```python
class SimDDP:
    """
    Simulates DistributedDataParallel behavior.

    Key behaviors to simulate:
    1. Each process has a FULL copy of the model
    2. Forward pass: independent per GPU
    3. Backward pass: gradients computed independently
    4. Gradient sync: AllReduce across all GPUs
       - Bucketed: gradients grouped into buckets
       - Overlapped: AllReduce starts while backward is still running
    5. All GPUs end up with identical parameters after optimizer step
    """

    def __init__(self, module: SimModule, process_group, bucket_size_mb: float = 25.0):
        self.module = module
        self.process_group = process_group
        self.bucket_size_mb = bucket_size_mb
        self.buckets = self._create_buckets()

    def _create_buckets(self) -> List[List[SimTensor]]:
        """Group parameters into communication buckets (reverse order)."""
        # DDP iterates parameters in reverse (last layer first)
        # and groups them into buckets of ~bucket_size_mb
        buckets = []
        current_bucket = []
        current_size = 0
        for param in reversed(list(self.module.parameters())):
            current_bucket.append(param)
            current_size += param.nbytes / (1024 * 1024)
            if current_size >= self.bucket_size_mb:
                buckets.append(current_bucket)
                current_bucket = []
                current_size = 0
        if current_bucket:
            buckets.append(current_bucket)
        return buckets

    def simulate_step(self, input_tensor: SimTensor, timing: TimingConfig) -> dict:
        """
        Simulate one complete training step.
        Returns timing breakdown as dict.
        """
        events = {}

        # Phase 1: Forward (independent)
        forward_time = self._sim_forward(input_tensor, timing)
        events["forward_ms"] = forward_time

        # Phase 2+3: Backward + overlapped AllReduce
        backward_time, allreduce_time, overlap_savings = \
            self._sim_backward_with_overlap(timing)
        events["backward_ms"] = backward_time
        events["allreduce_ms"] = allreduce_time
        events["overlap_savings_ms"] = overlap_savings

        # Phase 4: Optimizer step
        optim_time = self._sim_optimizer(timing)
        events["optimizer_ms"] = optim_time

        # Wall clock = forward + max(backward, allreduce) + optimizer
        # (simplified: overlap means they partially run together)
        events["step_wall_ms"] = (
            forward_time
            + backward_time
            + max(0, allreduce_time - overlap_savings)
            + optim_time
        )

        return events

    def _sim_backward_with_overlap(self, timing: TimingConfig):
        """
        Simulate backward pass with overlapped AllReduce.

        In real DDP:
        - Backward computes gradients layer by layer (last → first)
        - As each bucket fills, AllReduce starts for that bucket
        - Later buckets' AllReduce runs while earlier layers' backward continues

        Timeline:
          Backward:  [Layer N] [Layer N-1] [Layer N-2] ... [Layer 1]
          AllReduce:        [Bucket 0]         [Bucket 1]    [Bucket 2]
                            ^overlapped^       ^overlapped^
        """
        total_params_mb = sum(p.nbytes for p in self.module.parameters()) / (1024**2)
        backward_time = total_params_mb * timing.backward_ms_per_gflop * 10  # rough estimate

        # AllReduce cost per bucket
        allreduce_per_bucket = (
            timing.allreduce_latency_ms
            + self.bucket_size_mb * timing.allreduce_ms_per_mb
        )
        total_allreduce = allreduce_per_bucket * len(self.buckets)

        # Overlap: all buckets except the last one can overlap with backward
        overlappable = allreduce_per_bucket * max(0, len(self.buckets) - 1)
        overlap_savings = min(overlappable, backward_time * 0.7)  # realistic cap

        return backward_time, total_allreduce, overlap_savings
```

### 3.5 FSDP Simulation

FSDP의 핵심 차이: 모델 파라미터를 GPU 간에 **shard**하여 메모리 절약. forward/backward 시 필요한 layer만 AllGather로 모은 후 연산, 끝나면 다시 해제.

```python
class SimFSDP:
    """
    Simulates FullyShardedDataParallel behavior.

    Key behaviors to simulate:
    1. Each GPU holds only 1/N of model parameters (sharded)
    2. Forward pass per layer:
       a. AllGather: collect full parameters for this layer from all GPUs
       b. Compute forward for this layer
       c. Discard non-local shards (free memory)
    3. Backward pass per layer (reverse):
       a. AllGather: collect full parameters again
       b. Compute gradients
       c. ReduceScatter: each GPU gets gradient shard for its params
       d. Discard non-local shards
    4. Optimizer updates only local shard

    Memory profile: O(Model/N + LargestLayer + Activations)
    vs DDP:         O(Model + Activations)
    """

    def __init__(self, module: SimModule, process_group, world_size: int):
        self.module = module
        self.process_group = process_group
        self.world_size = world_size
        self.layers = self._get_layers()

    def memory_per_gpu(self) -> dict:
        total_params_bytes = sum(p.nbytes for p in self.module.parameters())
        largest_layer_bytes = max(
            sum(p.nbytes for p in layer.parameters())
            for layer in self.layers
        ) if self.layers else 0

        return {
            "sharded_params_mb": total_params_bytes / self.world_size / (1024**2),
            "unsharded_layer_mb": largest_layer_bytes / (1024**2),  # temp during compute
            "optimizer_state_mb": total_params_bytes / self.world_size / (1024**2) * 2,  # Adam: 2x
            "total_mb": (
                total_params_bytes / self.world_size  # sharded params
                + largest_layer_bytes                   # temp unsharded layer
                + total_params_bytes / self.world_size * 2  # optimizer
            ) / (1024**2),
        }

    def simulate_step(self, input_tensor: SimTensor, timing: TimingConfig) -> dict:
        events = {}

        # Forward: AllGather + compute per layer
        fwd_compute = 0
        fwd_comm = 0
        for layer in self.layers:
            layer_bytes_mb = sum(p.nbytes for p in layer.parameters()) / (1024**2)
            # AllGather: collect full layer from all GPUs
            fwd_comm += timing.allgather_ms_per_mb * layer_bytes_mb * (self.world_size - 1) / self.world_size
            fwd_compute += layer_bytes_mb * timing.forward_ms_per_gflop * 10

        events["forward_compute_ms"] = fwd_compute
        events["forward_allgather_ms"] = fwd_comm

        # Backward: AllGather + compute + ReduceScatter per layer (reverse)
        bwd_compute = 0
        bwd_allgather = 0
        bwd_reduce_scatter = 0
        for layer in reversed(self.layers):
            layer_bytes_mb = sum(p.nbytes for p in layer.parameters()) / (1024**2)
            bwd_allgather += timing.allgather_ms_per_mb * layer_bytes_mb * (self.world_size - 1) / self.world_size
            bwd_compute += layer_bytes_mb * timing.backward_ms_per_gflop * 10
            bwd_reduce_scatter += timing.reduce_scatter_ms_per_mb * layer_bytes_mb * (self.world_size - 1) / self.world_size

        events["backward_compute_ms"] = bwd_compute
        events["backward_allgather_ms"] = bwd_allgather
        events["backward_reduce_scatter_ms"] = bwd_reduce_scatter

        # Optimizer: only update local shard
        events["optimizer_ms"] = sum(p.nbytes for p in self.module.parameters()) / self.world_size / (1024**2) * 0.1

        # Wall clock (simplified — some overlap possible)
        events["step_wall_ms"] = (
            fwd_compute + fwd_comm
            + bwd_compute + bwd_allgather + bwd_reduce_scatter
            + events["optimizer_ms"]
        )

        return events
```

### 3.6 Simulated AD Dataset

```python
class SimADDataset:
    """
    Generates synthetic Autonomous Driving dataset metadata.

    Each sample represents one "scene" with:
    - 6 camera images (front, front-left, front-right, rear, rear-left, rear-right)
    - 1 LiDAR point cloud
    - 3D bounding box annotations
    - Temporal context (past N frames)

    No actual data is generated — only metadata with realistic sizes.
    """

    def __init__(
        self,
        num_scenes: int = 1000,        # total scenes in dataset
        num_cameras: int = 6,
        image_size: tuple = (900, 1600, 3),   # H x W x C
        num_lidar_points: int = 100000,        # points per frame
        temporal_frames: int = 3,              # past frames for context
    ):
        self.num_scenes = num_scenes
        self.sample_meta = self._compute_sample_meta(
            num_cameras, image_size, num_lidar_points, temporal_frames
        )

    def _compute_sample_meta(self, num_cameras, image_size, num_lidar_points, temporal_frames):
        """Compute realistic byte sizes for one sample."""
        img_bytes = image_size[0] * image_size[1] * image_size[2]  # raw
        lidar_bytes = num_lidar_points * 4 * 4  # x,y,z,intensity float32
        label_bytes = 200 * 7 * 4  # ~200 objects, 7 params each, float32

        single_frame = (num_cameras * img_bytes) + lidar_bytes + label_bytes
        total = single_frame * temporal_frames

        return {
            "images_mb": num_cameras * img_bytes / (1024**2) * temporal_frames,
            "lidar_mb": lidar_bytes / (1024**2) * temporal_frames,
            "labels_mb": label_bytes / (1024**2) * temporal_frames,
            "total_mb": total / (1024**2),
        }

    def __len__(self):
        return self.num_scenes

    def __getitem__(self, idx):
        """Return metadata about this sample (no real data)."""
        return {
            "idx": idx,
            "size_mb": self.sample_meta["total_mb"],
            # SimTensor placeholders
            "images": SimTensor((3, 6, 3, 900, 1600), dtype="float32"),  # T, Cam, C, H, W
            "lidar": SimTensor((3, 100000, 4), dtype="float32"),          # T, Points, XYZI
            "labels": SimTensor((200, 7), dtype="float32"),
        }
```

### 3.7 DataLoader with Prefetch Simulation

```python
class SimDataLoader:
    """
    Simulates PyTorch DataLoader with:
    - num_workers: parallel data loading processes
    - prefetch_factor: how many batches to prepare ahead
    - Distributed sampling (shard by rank)

    Tracks: disk read time, preprocess time, H2D transfer time, queue wait time.
    """

    def __init__(
        self,
        dataset: SimADDataset,
        batch_size: int = 4,
        num_workers: int = 4,
        prefetch_factor: int = 2,
        rank: int = 0,
        world_size: int = 1,
        timing: TimingConfig = None,
        pin_memory: bool = True,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        self.rank = rank
        self.world_size = world_size
        self.timing = timing or TimingConfig()
        self.pin_memory = pin_memory

    def simulate_batch_load(self) -> dict:
        """Simulate loading one batch and return timing breakdown."""
        sample_size_mb = self.dataset.sample_meta["total_mb"]
        batch_size_mb = sample_size_mb * self.batch_size

        # Disk read: parallelized across workers
        disk_time = (batch_size_mb * self.timing.disk_read_ms_per_mb) / self.num_workers

        # CPU preprocessing: parallelized across workers
        preprocess_time = (
            self.batch_size * self.timing.cpu_preprocess_ms_per_sample
        ) / self.num_workers

        # H2D transfer: sequential (PCIe is shared)
        h2d_time = batch_size_mb * self.timing.h2d_transfer_ms_per_mb

        # Can this batch be prefetched in time?
        total_load_time = disk_time + preprocess_time + h2d_time

        return {
            "disk_read_ms": disk_time,
            "preprocess_ms": preprocess_time,
            "h2d_transfer_ms": h2d_time,
            "total_load_ms": total_load_time,
            "batch_size_mb": batch_size_mb,
            "prefetch_budget_batches": self.prefetch_factor,
        }
```

### 3.8 Event System

```python
@dataclass
class TrainingEvent:
    """Single event in the training timeline."""
    timestamp_ms: float       # simulation time
    gpu_id: int
    phase: str                # "data_load", "forward", "backward", "allreduce", "optimizer", "idle"
    duration_ms: float
    metadata: dict = field(default_factory=dict)  # extra info (bytes transferred, etc.)

class EventLog:
    """Collects events from all GPUs for visualization."""
    def __init__(self):
        self.events: List[TrainingEvent] = []
        self._lock = threading.Lock()

    def log(self, event: TrainingEvent):
        with self._lock:
            self.events.append(event)

    def to_dataframe(self) -> "pd.DataFrame":
        """Export for analysis / dashboard."""
        import pandas as pd
        return pd.DataFrame([asdict(e) for e in self.events])

    def to_json(self) -> str:
        """Export for websocket streaming to dashboard."""
        return json.dumps([asdict(e) for e in self.events])
```

---

## 4. Dashboard Specification

### 4.1 Dashboard Views

단일 HTML 페이지에 4개 패널:

```
+------------------------------------------------------+
|              Distributed Training Simulator           |
|  Scenario: [dropdown]  GPUs: [4]  [Start] [Reset]    |
+------------------------------------------------------+
|                                                       |
|  Panel 1: GPU Timeline (Gantt Chart)                 |
|  +-------------------------------------------------+ |
|  | GPU 0: |==data==|===fwd===|===bwd+AR===|=opt=|  | |
|  | GPU 1: |==data==|===fwd===|===bwd+AR===|=opt=|  | |
|  | GPU 2: |=data=|i|===fwd===|===bwd+AR===|=opt=|  | |
|  | GPU 3: |==data==|===fwd===|===bwd+AR===|=opt=|  | |
|  +-------------------------------------------------+ |
|  Legend: [data] [forward] [backward] [allreduce]     |
|          [optimizer] [idle]                           |
|                                                       |
+------------------------------------------------------+
|                                                       |
|  Panel 2: Time Breakdown (Stacked Bar per Step)      |
|  +-------------------------------------------------+ |
|  | Step 1: [===data===|==fwd==|===bwd===|=AR=|opt] | |
|  | Step 2: [=data=|==fwd==|===bwd===|=AR=|opt]     | |
|  +-------------------------------------------------+ |
|                                                       |
+------------------------------------------------------+
|  Panel 3: GPU Utilization       | Panel 4: Memory    |
|  +------------------------+    | +------------------+|
|  | GPU 0: [######----] 60%|    | | DDP:  12GB/16GB  ||
|  | GPU 1: [######----] 58%|    | | FSDP:  5GB/16GB  ||
|  | GPU 2: [####------] 42%|    | |                  ||
|  | GPU 3: [######----] 59%|    | | [bar chart]      ||
|  +------------------------+    | +------------------+|
+------------------------------------------------------+
```

### 4.2 Tech Stack (Dashboard)

- **Backend**: FastAPI + WebSocket for real-time event streaming
- **Frontend**: Vanilla HTML/JS + Chart.js (no React — keep it simple)
- **Communication**: WebSocket for live updates, REST for scenario config

### 4.3 Key Metrics to Display

| Metric | Formula | Purpose |
|--------|---------|---------|
| GPU Utilization | `(forward + backward) / step_wall_time` | Core efficiency metric |
| Communication Overhead | `allreduce_time / step_wall_time` | Sync cost ratio |
| Data Loading Overhead | `max(0, data_load - compute_time) / step_wall_time` | Is data a bottleneck? |
| Memory Efficiency | `FSDP_mem / DDP_mem` | Memory savings ratio |
| Throughput | `samples_per_second` across all GPUs | Overall training speed |
| Scaling Efficiency | `throughput_N_gpus / (N * throughput_1_gpu)` | How well does it scale? |

---

## 5. Scenarios (Pre-built Experiments)

### Scenario 1: DDP Baseline
- 4 GPUs, small CNN model, fast NVLink
- **Expected**: High GPU utilization, minimal sync overhead
- **Learning**: DDP works well when model fits in memory and interconnect is fast

### Scenario 2: FSDP Baseline
- 4 GPUs, large BEVFormer-like model, fast NVLink
- **Expected**: More communication overhead but fits in memory
- **Learning**: FSDP trades compute for memory, necessary for large models

### Scenario 3: DDP vs FSDP Comparison
- Same model, side-by-side timing comparison
- **Expected**: DDP faster for small models, FSDP enables large models
- **Learning**: "Use DDP unless the model doesn't fit"

### Scenario 4: Data Loading Bottleneck
- Switch to `slow_disk_profile` → GPU idle time visible
- Then increase `num_workers` and `prefetch_factor` → observe improvement
- **Learning**: Data pipeline is often the hidden bottleneck in AD

### Scenario 5: Communication Bottleneck
- Switch to `ethernet_profile` (slow interconnect between nodes)
- **Expected**: AllReduce dominates, GPU utilization drops
- **Learning**: Interconnect bandwidth is critical for multi-node training

### Scenario 6: Mixed Precision Effect
- Enable AMP: FP16 forward, FP32 master weights
- **Expected**: ~2x memory savings, ~1.5x throughput improvement
- **Learning**: AMP is a "free" optimization for most workloads

---

## 6. Implementation Plan (for Claude Code)

### Phase 1: Core Simulation Engine (Priority: HIGH)

**Goal**: 단일 프로세스에서 DDP/FSDP의 시간 시뮬레이션이 동작

1. `sim_torch/tensor.py` — SimTensor 구현
2. `sim_torch/nn/module.py` — SimModule 기본 클래스
3. `sim_torch/nn/layers.py` — SimLinear, SimConv2d (parameter size만 추적)
4. `simulator/timing.py` — TimingConfig with profiles
5. `sim_torch/distributed/ddp.py` — SimDDP.simulate_step()
6. `sim_torch/distributed/fsdp.py` — SimFSDP.simulate_step()
7. `simulator/events.py` — EventLog
8. `simulator/engine.py` — 단일 프로세스에서 N개 GPU 순차 시뮬레이션

**Validation**: `scenarios/ddp_basic.py` 실행 시 step별 timing breakdown 출력

### Phase 2: Multi-Process GPU Simulation (Priority: MEDIUM)

**Goal**: 각 GPU를 별도 프로세스로 실행, 프로세스 간 통신으로 AllReduce 시뮬레이션

1. `sim_torch/distributed/backend.py` — `multiprocessing` 기반 process group
2. `sim_torch/distributed/comm.py` — mp.Queue 기반 AllReduce/AllGather 시뮬레이션
3. `sim_torch/data/sampler.py` — DistributedSampler (rank별 데이터 분배)
4. `sim_torch/data/dataloader.py` — prefetch 시뮬레이션
5. `simulator/engine.py` 확장 — mp.Process로 GPU 프로세스 스폰

**Validation**: 4개 프로세스가 동시에 돌면서 barrier 동기화 확인

### Phase 3: Dashboard (Priority: MEDIUM)

**Goal**: 실시간 대시보드로 시뮬레이션 결과 시각화

1. `dashboard/server.py` — FastAPI + WebSocket
2. `dashboard/static/index.html` — 4-panel layout
3. GPU Timeline (Gantt chart) — Chart.js 또는 custom canvas
4. Time Breakdown (stacked bar)
5. GPU Utilization (progress bars)
6. Memory Comparison (bar chart)

**Validation**: 브라우저에서 시뮬레이션 실행 + 실시간 업데이트 확인

### Phase 4: Scenarios & Polish (Priority: LOW)

1. 6개 시나리오 구현
2. CLI 인터페이스 (`main.py`)
3. README.md 작성
4. 기본 테스트

---

## 7. Technical Decisions & Trade-offs

| Decision | Rationale |
|----------|-----------|
| `time.sleep()` for timing | 실제 시간으로 체감 가능, 디버깅 쉬움. 빠른 모드는 sleep 없이 계산만. |
| `multiprocessing` over `threading` | GIL 회피, 실제 DDP도 프로세스 기반 (one process per GPU) |
| No real tensor ops | 목적이 동작 원리 이해이지 수학적 정확성이 아님 |
| FastAPI over Flask | WebSocket 네이티브 지원, async 자연스러움 |
| Chart.js over D3 | 빠른 구현, 충분한 차트 유형 |
| Vanilla JS over React | 단일 페이지 대시보드에 프레임워크 불필요 |

---

## 8. Key Concepts to Verify Through Simulation

시뮬레이션을 돌리면서 확인해야 할 핵심 인사이트들:

1. **DDP의 backward-allreduce overlap이 왜 중요한가?**
   → overlap 비활성화 시 step time이 얼마나 증가하는지 비교

2. **FSDP가 메모리를 얼마나 절약하는가?**
   → 4 GPU 기준 DDP vs FSDP 메모리 사용량 비교

3. **Data loading이 병목이 되는 조건은?**
   → `data_load_time > compute_time` 일 때 GPU idle 발생 확인

4. **num_workers와 prefetch_factor의 효과?**
   → workers 늘리면 data load time이 줄어드는 곡선 관찰

5. **Interconnect bandwidth가 scaling efficiency에 미치는 영향?**
   → NVLink vs Ethernet에서 GPU 수 증가 시 throughput 비교

6. **Mixed precision의 실질적 이점?**
   → FP32 vs FP16에서 memory + throughput 차이 확인

---

## 9. Claude Code 실행 지침

### Environment Setup

```bash
# Python 3.10+ required
python -m venv .venv
source .venv/bin/activate
pip install fastapi uvicorn websockets pandas

# No PyTorch needed — this is a mock implementation
```

### Development Order

```bash
# Start with Phase 1
# Test each component independently before integration

# Phase 1 validation:
python -m scenarios.ddp_basic
# Expected: prints step-by-step timing breakdown to stdout

# Phase 2 validation:
python -m scenarios.ddp_basic --multiprocess
# Expected: 4 processes, synchronized output

# Phase 3 validation:
python main.py --scenario ddp_basic --gpus 4 --dashboard
# Expected: browser opens at localhost:8000 with live visualization
```

### Code Style Preferences

- Type hints on all function signatures
- Docstrings explaining "why" not just "what"
- Comments in English (for ASCII diagram compatibility as per user preference)
- Keep files under 200 lines where possible
- Use `dataclasses` over plain dicts for structured data

---

## 10. Glossary

| Term | Description |
|------|-------------|
| DDP | Distributed Data Parallel — replicate model on each GPU, sync gradients |
| FSDP | Fully Sharded Data Parallel — shard model params across GPUs |
| AllReduce | Collective op: sum gradients across all GPUs, result on all GPUs |
| AllGather | Collective op: collect shards from all GPUs into full tensor |
| ReduceScatter | Collective op: reduce + distribute shards to each GPU |
| H2D | Host-to-Device transfer (CPU RAM → GPU memory) |
| AMP | Automatic Mixed Precision (FP16 compute, FP32 master weights) |
| Bucket | DDP groups gradients into buckets for efficient AllReduce |
| Prefetch | DataLoader prepares next batches while GPU computes current batch |
| Gang Scheduling | K8s schedules all GPUs for a job simultaneously |
| NVLink | High-bandwidth GPU interconnect within a node (~600 GB/s) |
| InfiniBand | High-bandwidth network interconnect between nodes (~200 Gb/s) |

---

> **Note**: 이 문서를 Claude Code에 전달하면 Phase 1부터 순서대로 구현을 시작할 수 있습니다.
> `CLAUDE.md`에 이 문서의 경로를 참조하도록 설정하면 컨텍스트가 유지됩니다.
