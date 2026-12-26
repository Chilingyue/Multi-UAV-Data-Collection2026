import argparse
import contextlib
import copy
import dataclasses
import io
import json
import os
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'data/test_instances_270'
TRAIN_SEED = 100
VAL_SEED = 100
TEST_SEED = 1000

def clone_sd(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def paper_scores(m, lam):
    delivered = float(m['raw_total_collected_bits'])
    generated = float(m['raw_total_generated_bits'])
    c = delivered / generated if generated else 0.0
    f = 1.0 - float(m['gap_norm'])
    o = float(lam) * c + (1.0 - float(lam)) * f
    return dict(C=float(c), F=float(f), O=float(o),
                delivered_bits=delivered, generated_bits=generated,
                gap_norm=float(m['gap_norm']))


@contextlib.contextmanager
def preserve_rng(np, torch):
    py = random.getstate()
    np_state = copy.deepcopy(np.random.get_state())
    torch_state = torch.get_rng_state()
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)


def gnn_snapshot(agent, matcher, trigger):
    return dict(
        q_net=clone_sd(agent.q_net),
        target_q_net=clone_sd(agent.target_q_net),
        order_q_net=clone_sd(agent.order_q_net),
        order_target_q_net=clone_sd(agent.order_target_q_net),
        matcher=clone_sd(matcher.model),
        trigger_q=clone_sd(trigger.q),
        trigger_q_tgt=clone_sd(trigger.q_tgt),
    )


def gnn_restore(state, agent, matcher, trigger):
    agent.q_net.load_state_dict(state['q_net'])
    agent.target_q_net.load_state_dict(state['target_q_net'])
    agent.order_q_net.load_state_dict(state['order_q_net'])
    agent.order_target_q_net.load_state_dict(state['order_target_q_net'])
    matcher.model.load_state_dict(state['matcher'])
    trigger.q.load_state_dict(state['trigger_q'])
    trigger.q_tgt.load_state_dict(state['trigger_q_tgt'])


def _atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def _atomic_weights(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    torch_save = __import__('torch').save
    torch_save(data, tmp)
    os.replace(tmp, path)


def run_one(entry, out_dir, threads):
    os.environ.update(
        CUDA_VISIBLE_DEVICES='',
        OMP_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        NUMEXPR_NUM_THREADS=str(threads),
    )
    import numpy as np
    import torch
    torch.set_num_threads(threads)
    from algorithm import DDQNmain as core
    from algorithm.early_stopping import EarlyStopping, EarlyStoppingConfig

    inst = json.loads((BASE / entry['folder'] / 'parameters.json').read_text(encoding='utf-8'))
    lam = float(inst['lambda_weight'])
    core.apply_instance_globals(inst)

    cfg = EarlyStoppingConfig()
    est = EarlyStopping(cfg)
    history = []
    out = Path(out_dir)
    alg = 'gnn'
    record_path = out / 'records' / alg / f'{entry["id"]}.json'
    weight_path = out / 'weights' / alg / f'{entry["id"]}.pt'

    start = time.perf_counter()
    latest = {}

    def checkpoint_cb(epoch, rewards, models):
        latest['models'] = models

    def epoch_cb(epoch, rewards):
        if not est.due(epoch):
            return False
        agent, matcher, trigger = latest['models']
        with preserve_rng(np, torch):
            core.apply_instance_globals(inst)
            with contextlib.redirect_stdout(io.StringIO()):
                with torch.no_grad():
                    _, m = core.test_online(
                        agent, matcher, trigger, inst=inst,
                        record_logs=False, plot_trajectories=False,
                    )
        scores = paper_scores(m, lam)
        state = gnn_snapshot(agent, matcher, trigger)
        stop, improved = est.update(epoch, scores['O'], state)
        history.append(dict(epoch=epoch, C=scores['C'], F=scores['F'], O=scores['O'],
                            improved=bool(improved), best_O=est.best_score,
                            best_epoch=est.best_epoch))
        return stop

    with contextlib.redirect_stdout(io.StringIO()):
        actor, matcher, trigger = core.train_offline(
            False, cfg.max_epochs, inst, training_seed=TRAIN_SEED,
            target_sync_slots=30, epoch_callback=epoch_cb,
            checkpoint_callback=checkpoint_cb,
        )
    train_s = time.perf_counter() - start
    gnn_restore(est.best_state, actor, matcher, trigger)
    core.apply_instance_globals(inst)
    random.seed(TEST_SEED)
    np.random.seed(TEST_SEED)
    torch.manual_seed(TEST_SEED)
    with contextlib.redirect_stdout(io.StringIO()):
        with torch.no_grad():
            _, final_m = core.test_online(
                actor, matcher, trigger, inst=inst,
                record_logs=False, plot_trajectories=False,
            )
    best_state = est.best_state

    final_seconds = time.perf_counter() - start
    final_scores = paper_scores(final_m, lam)

    weight_payload = dict(
        algorithm=alg,
        instance_id=inst['instance_id'],
        scenario_id=entry['id'],
        train_seed=TRAIN_SEED,
        validation_seed=VAL_SEED,
        test_seed=TEST_SEED,
        best_epoch=est.best_epoch,
        best_validation_O=est.best_score,
        state=best_state,
    )
    _atomic_weights(weight_path, weight_payload)

    rec = dict(
        algorithm=alg,
        scenario_id=entry['id'],
        instance_id=inst['instance_id'],
        folder=entry['folder'],
        dt=int(inst['slot_duration']),
        M=int(inst['M']),
        N=int(inst['N']),
        T=int(inst['T']),
        site=entry['site'],
        lambda_weight=lam,
        bs_position=inst['BS_POSITION'],
        seeds=dict(train=TRAIN_SEED, validation=VAL_SEED, test=TEST_SEED),
        early_stopping=dataclasses.asdict(cfg),
        stopped_epoch=int(history[-1]['epoch']) if history else 0,
        early_stopped=bool(history and history[-1]['epoch'] < cfg.max_epochs),
        best_epoch=est.best_epoch,
        best_validation_O=est.best_score,
        best_validation=next((h for h in history if h['epoch'] == est.best_epoch), None),
        final_test=final_scores,
        final_test_seed=TEST_SEED,
        history=history,
        train_s=train_s,
        total_s=final_seconds,
        weight_file=str(weight_path),
        **result_extra,
    )
    _atomic_json(record_path, rec)
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ids', nargs='+', help='Run only the listed scenario IDs.')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--out', type=Path, default=ROOT / 'results' / 'gnn')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    manifest = json.loads((BASE / 'manifest.json').read_text(encoding='utf-8'))
    ids = set(args.ids or ())
    unknown = ids - {entry['id'] for entry in manifest}
    if unknown:
        parser.error('Unknown scenario IDs: ' + ', '.join(sorted(unknown)))
    for entry in manifest:
        scenario_id = entry['id']
        if ids and scenario_id not in ids:
            continue
        record = args.out / 'records' / 'gnn' / f'{scenario_id}.json'
        weights = args.out / 'weights' / 'gnn' / f'{scenario_id}.pt'
        if record.exists() or weights.exists():
            print(f'Skipping {scenario_id}: an output already exists.')
            continue
        result = run_one(entry, args.out, args.threads)
        print(scenario_id, result['final_test'], flush=True)


if __name__ == '__main__':
    main()
