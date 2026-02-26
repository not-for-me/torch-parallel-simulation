# Dashboard Educational Explanations — Design

## Goal
Add per-panel, per-tab expandable concept explanations to help learners understand DDP/FSDP mechanics.

## UX Pattern
- Each panel has a `<details>/<summary>` element below the chart title
- Summary shows "Learn more" button
- Expanding reveals a short explanation paragraph
- Explanation content changes based on active tab (DDP/FSDP/Compare)
- Language: English

## Implementation
- Explanation data stored as a JS object keyed by `[panel][tab]`
- Tab switching triggers content update in all expanded `<details>` elements
- CSS styling: muted background, smaller font, subtle border

## Explanation Matrix (4 panels x 3 tabs = 12 explanations)

| Panel | DDP | FSDP | Compare |
|-------|-----|------|---------|
| Timeline | Full model per GPU, independent fwd/bwd, AllReduce overlaps backward | Sharded params, AllGather+compute+ReduceScatter per layer | DDP replicates vs FSDP shards |
| Breakdown | Stacked phases, overlap savings | More phases, each smaller | Same model, different comm patterns |
| Utilization | Compute% formula, overlap improves efficiency | Comm cost scales with world_size | DDP higher compute% on fast interconnect |
| Memory | 4x model size per GPU | Model/N + largest layer + optimizer shard | FSDP ~1/N memory, enables large models |
