# Multi-UAV Data Collection 2026

Implementation of GNN-MultiDQN for multi-UAV data collection.

## Contents

- `run_gnn.py`: training and online evaluation entry point
- `algorithm/`: GNN matching and DDQN agents
- `env/`: UAV/GD environment, communication, service planning and SCA modules
- `data/test_instances_270/`: 270 test instances (`parameters.json` and `manifest.json`)

## Requirements

Tested with Python 3.10 and CPU PyTorch 2.5.1:

```bash
pip install -r requirements.txt
```

## Run

From the repository root:

```bash
python run_gnn.py
```

Run selected scenarios:

```bash
python run_gnn.py --ids 003 013 023 --threads 1 --out results/gnn
```

Default output directory is `results/gnn/`, containing `records/gnn/*.json` and `weights/gnn/*.pt`.

## Training settings

- Maximum epochs: 300
- Minimum epochs: 50
- Validation interval: 5 epochs
- Early-stopping patience: 20 epochs
- Minimum improvement: 0.001
- Training/validation seed: 100
- Online test seed: 1000
- CPU-only execution; default `--threads 2`

## Data settings

- 270 instances: 3 slot durations × 3 GD counts × 3 UAV counts × 2 BS positions × 5 λ values
- Mission duration: 1800 s
- Total generated data target: 0.35 GB per UAV
- Noise power spectral density: 1e-19 W/Hz
- Total bandwidth: 2 MHz
- Maximum simultaneous G2U subchannels per UAV: 10
