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

