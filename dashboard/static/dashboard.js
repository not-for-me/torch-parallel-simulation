// Phase color mapping
const PHASE_COLORS = {
    forward: '#4CAF50',
    forward_compute: '#4CAF50',
    backward: '#2196F3',
    backward_compute: '#2196F3',
    allreduce: '#FF9800',
    forward_allgather: '#FFC107',
    backward_allgather: '#FF9800',
    backward_reduce_scatter: '#F44336',
    optimizer: '#9C27B0',
};

const PHASE_LABELS = {
    forward: 'Forward',
    forward_compute: 'Forward (Compute)',
    backward: 'Backward',
    backward_compute: 'Backward (Compute)',
    allreduce: 'AllReduce',
    forward_allgather: 'AllGather (Fwd)',
    backward_allgather: 'AllGather (Bwd)',
    backward_reduce_scatter: 'ReduceScatter',
    optimizer: 'Optimizer',
};

const EXPLANATIONS = {
    timeline: {
        ddp: 'Each GPU holds a full copy of the model. Forward and backward passes run independently on each GPU. After backward, AllReduce averages gradients across all GPUs — this overlaps with the tail end of backward computation to hide latency.',
        fsdp: 'Model parameters are sharded across GPUs (each holds 1/N). Before each layer\'s forward pass, AllGather collects the full parameters from all GPUs. After backward, ReduceScatter distributes gradient shards back. Parameters are freed after each layer to save memory.',
        compare: 'DDP replicates the entire model on every GPU and syncs via AllReduce. FSDP shards parameters and uses AllGather + ReduceScatter per layer. DDP has simpler communication; FSDP trades more communication rounds for dramatically lower memory usage.',
    },
    breakdown: {
        ddp: 'Each bar shows time spent per phase in one training step. Green (Forward) and blue (Backward) are compute. Orange (AllReduce) is communication. DDP overlaps AllReduce with backward, so actual wall time is less than the sum of all phases.',
        fsdp: 'FSDP has more phases than DDP: AllGather runs before both forward and backward (to reconstruct full layer params), and ReduceScatter runs after backward (to shard gradients). Each communication phase is smaller because it operates per-layer, not on the full model.',
        compare: 'With the same model, DDP has fewer but larger communication phases (one AllReduce for all gradients), while FSDP has many smaller ones (AllGather + ReduceScatter per layer). On fast interconnects (NVLink), DDP is typically faster. Try switching to "ethernet" profile to see FSDP\'s advantage.',
    },
    utilization: {
        ddp: 'GPU Utilization = (Forward + Backward) / Total Step Time. Higher is better — it means GPUs spend more time computing and less time waiting for communication. DDP\'s AllReduce overlap helps keep utilization high.',
        fsdp: 'FSDP\'s utilization is typically lower than DDP because of the extra AllGather/ReduceScatter communication per layer. The trade-off is worthwhile: FSDP enables training models that are too large to fit in a single GPU\'s memory.',
        compare: 'DDP usually has higher compute utilization on fast interconnects (NVLink). As interconnect speed decreases (try "ethernet"), the gap narrows because DDP\'s single large AllReduce also becomes a bottleneck. FSDP\'s per-layer communication can sometimes pipeline better.',
    },
    memory: {
        ddp: 'DDP stores on each GPU: full model parameters + full gradients + optimizer state (Adam keeps 2 buffers per parameter). Total = ~4x model size. This limits the maximum model size to what fits in one GPU.',
        fsdp: 'FSDP shards parameters across N GPUs: each holds Model/N params + optimizer state for its shard. During compute, one full layer is temporarily materialized via AllGather, then freed. Peak memory = sharded params + largest layer + optimizer state on shard.',
        compare: 'The key insight: DDP uses ~4x model size per GPU regardless of GPU count. FSDP uses ~4x/N + largest_layer. With 4 GPUs, FSDP uses roughly 1/4 the memory. This is why FSDP enables training models 4-8x larger than DDP on the same hardware.',
    },
};

let charts = {};
let currentData = null;
let currentTab = 'ddp';

async function runSimulation() {
    const btn = document.getElementById('run-btn');
    btn.disabled = true;
    btn.textContent = 'Running...';
    try {
        const body = {
            num_gpus: +document.getElementById('gpus').value,
            profile: document.getElementById('profile').value,
            num_steps: +document.getElementById('steps').value,
            batch_size_per_gpu: +document.getElementById('batch-size').value,
        };
        const res = await fetch('/api/simulate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        currentData = await res.json();
        updateAllCharts();
    } finally {
        btn.disabled = false;
        btn.textContent = 'Run Simulation';
    }
}

function updateExplanations(tab) {
    document.querySelectorAll('.panel-explain').forEach(el => {
        const panel = el.dataset.panel;
        const text = EXPLANATIONS[panel]?.[tab] || '';
        el.querySelector('.explain-text').textContent = text;
    });
}

function updateAllCharts() {
    if (!currentData) return;
    updateExplanations(currentTab);
    updateTimeline(currentData, currentTab);
    updateBreakdown(currentData, currentTab);
    updateUtilization(currentData, currentTab);
    updateMemory(currentData, currentTab);
}

function updateTimeline(data, tab) {
    // Collect timeline entries filtered to step 0
    const entries = [];
    const labels = [];
    if (tab === 'compare') {
        for (const s of data.ddp.timeline.filter(t => t.step === 0)) {
            labels.push(`DDP GPU ${s.gpu_id}`);
            entries.push(s.segments);
        }
        for (const s of data.fsdp.timeline.filter(t => t.step === 0)) {
            labels.push(`FSDP GPU ${s.gpu_id}`);
            entries.push(s.segments);
        }
    } else {
        const src = data[tab];
        for (const s of src.timeline.filter(t => t.step === 0)) {
            labels.push(`GPU ${s.gpu_id}`);
            entries.push(s.segments);
        }
    }
    // Build one dataset per unique phase
    const phaseSet = new Set();
    entries.forEach(segs => segs.forEach(s => phaseSet.add(s.phase)));
    const datasets = [...phaseSet].map(phase => ({
        label: PHASE_LABELS[phase] || phase,
        data: entries.map(segs => {
            const seg = segs.find(s => s.phase === phase);
            return seg ? [seg.start_ms, seg.start_ms + seg.duration_ms] : null;
        }),
        backgroundColor: PHASE_COLORS[phase] || '#999',
        skipNull: true,
    }));
    updateChart('timeline-chart', {
        type: 'bar',
        data: { labels, datasets },
        options: {
            indexAxis: 'y', responsive: true, maintainAspectRatio: false,
            plugins: { tooltip: { callbacks: {
                label: ctx => {
                    const v = ctx.raw;
                    return v ? `${ctx.dataset.label}: ${(v[1]-v[0]).toFixed(1)} ms` : '';
                },
            }}},
            scales: {
                x: { title: { display: true, text: 'Time (ms)' }, stacked: false },
                y: { stacked: false },
            },
        },
    });
}

function updateBreakdown(data, tab) {
    const labels = [];
    const rows = [];
    if (tab === 'compare') {
        const maxLen = Math.max(data.ddp.steps.length, data.fsdp.steps.length);
        for (let i = 0; i < maxLen; i++) {
            if (data.ddp.steps[i]) { labels.push(`Step ${i} (DDP)`); rows.push(data.ddp.steps[i].phases); }
            if (data.fsdp.steps[i]) { labels.push(`Step ${i} (FSDP)`); rows.push(data.fsdp.steps[i].phases); }
        }
    } else {
        data[tab].steps.forEach(s => { labels.push(`Step ${s.step}`); rows.push(s.phases); });
    }
    const phaseSet = new Set();
    rows.forEach(p => Object.keys(p).forEach(k => phaseSet.add(k)));
    const datasets = [...phaseSet].map(phase => ({
        label: PHASE_LABELS[phase] || phase,
        data: rows.map(p => p[phase] || 0),
        backgroundColor: PHASE_COLORS[phase] || '#999',
    }));
    updateChart('breakdown-chart', {
        type: 'bar',
        data: { labels, datasets },
        options: {
            indexAxis: 'y', responsive: true, maintainAspectRatio: false,
            scales: { x: { stacked: true, title: { display: true, text: 'Time (ms)' } }, y: { stacked: true } },
        },
    });
}

function updateUtilization(data, tab) {
    const labels = [];
    const compute = [], comm = [], other = [];
    const add = (label, src) => {
        labels.push(label);
        const c = src.utilization * 100;
        const cm = src.comm_overhead * 100;
        compute.push(+c.toFixed(1));
        comm.push(+cm.toFixed(1));
        other.push(+Math.max(0, 100 - c - cm).toFixed(1));
    };
    if (tab === 'compare') {
        add('DDP', data.ddp); add('FSDP', data.fsdp);
    } else {
        add(tab.toUpperCase(), data[tab]);
    }
    updateChart('utilization-chart', {
        type: 'bar',
        data: {
            labels,
            datasets: [
                { label: 'Compute', data: compute, backgroundColor: '#4CAF50' },
                { label: 'Communication', data: comm, backgroundColor: '#FF9800' },
                { label: 'Other', data: other, backgroundColor: '#bdbdbd' },
            ],
        },
        options: {
            indexAxis: 'y', responsive: true, maintainAspectRatio: false,
            scales: { x: { stacked: true, max: 100, title: { display: true, text: '%' } }, y: { stacked: true } },
        },
    });
}

function updateMemory(data, tab) {
    const labels = [];
    const datasets = [];
    const ddpMem = data.ddp.memory;
    const fsdpMem = data.fsdp.memory;
    if (tab === 'ddp' || tab === 'compare') {
        labels.push('DDP');
    }
    if (tab === 'fsdp' || tab === 'compare') {
        labels.push('FSDP');
    }
    // Collect all segment keys
    const segs = [];
    const segColors = { params_mb: '#2196F3', gradients_mb: '#4CAF50', optimizer_state_mb: '#FF9800',
        sharded_params_mb: '#2196F3', unsharded_layer_mb: '#FFC107' };
    const segLabels = { params_mb: 'Params', gradients_mb: 'Gradients', optimizer_state_mb: 'Optimizer State',
        sharded_params_mb: 'Sharded Params', unsharded_layer_mb: 'Unsharded Layer' };
    // Determine which keys to show
    const allKeys = new Set();
    if (tab !== 'fsdp') ['params_mb', 'gradients_mb', 'optimizer_state_mb'].forEach(k => allKeys.add(k));
    if (tab !== 'ddp') ['sharded_params_mb', 'unsharded_layer_mb', 'optimizer_state_mb'].forEach(k => allKeys.add(k));
    for (const key of allKeys) {
        const vals = [];
        if (tab === 'ddp' || tab === 'compare') vals.push(ddpMem[key] || 0);
        if (tab === 'fsdp' || tab === 'compare') vals.push(fsdpMem[key] || 0);
        datasets.push({
            label: segLabels[key] || key,
            data: vals,
            backgroundColor: segColors[key] || '#999',
        });
    }
    updateChart('memory-chart', {
        type: 'bar',
        data: { labels, datasets },
        options: {
            responsive: true, maintainAspectRatio: false,
            scales: { x: { stacked: true }, y: { stacked: true, title: { display: true, text: 'Memory (MB)' } } },
        },
    });
}

function updateChart(canvasId, config) {
    if (charts[canvasId]) { charts[canvasId].destroy(); }
    const ctx = document.getElementById(canvasId).getContext('2d');
    charts[canvasId] = new Chart(ctx, config);
}

// Tab switching
document.querySelectorAll('.tab').forEach(btn => {
    btn.addEventListener('click', () => {
        document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
        btn.classList.add('active');
        currentTab = btn.dataset.tab;
        updateAllCharts();
    });
});

// Init
document.addEventListener('DOMContentLoaded', () => {
    document.getElementById('run-btn').addEventListener('click', runSimulation);
    updateExplanations(currentTab);
    runSimulation();
});
