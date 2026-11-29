"""Add five-seed Phase E coverage and paired cap checks for key MLP cases."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import explore522 as base

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
RECORDS = RESULTS / 'exploration522_mlp_capreps_records.jsonl'
SUMMARY = RESULTS / 'exploration522_mlp_capreps_summary.json'
CAP1000 = RESULTS / 'exploration522_mlp_capcompletion_records.jsonl'
CAP5000 = RESULTS / 'exploration522_mlp_lr_tail.json'


def existing():
    return base._read_records(RECORDS)


def add(row):
    base._append_record(row, RECORDS)


def fit(kind, cfg, Xtr, ytr, Xva, yva, seed, batch, split=None, max_iter=None):
    cap = int(max_iter or cfg.get('max_iter', 1000))
    scaler = StandardScaler().fit(Xtr)
    Str, Sva = scaler.transform(Xtr), scaler.transform(Xva)
    t0 = time.perf_counter()
    model = MLPClassifier(hidden_layer_sizes=tuple(cfg['layers']),
                          learning_rate_init=float(cfg['lr']), alpha=float(cfg['alpha']),
                          batch_size=batch, max_iter=cap, random_state=int(seed))
    model.fit(Str, ytr)
    sec = time.perf_counter() - t0
    actual_cfg = {**cfg, 'max_iter': cap}
    return {'id': base._record_id(kind, split, actual_cfg), 'kind': kind, 'split': split,
            'seed': int(seed), 'config': actual_cfg,
            'val_accuracy': float(np.mean(model.predict(Sva) == yva)),
            'train_accuracy': float(np.mean(model.predict(Str) == ytr)),
            'fit_seconds_wall': float(sec), 'n_iter': int(model.n_iter_),
            'hit_max_iter': bool(model.n_iter_ >= cap)}


def main():
    started = time.perf_counter()
    X, y, _ = base.load_training_pool(base.DEFAULT_DATA)
    done = {r['id'] for r in existing()}
    with threadpool_limits(limits=4):
        # Phase E seeds 0-2 were already completed; add seeds 3-4 at the same
        # seven sizes and original preprocessing, model defaults, and settings.
        Xtr, ytr, Xva, yva = base._screen_split(X, y)
        scaler = StandardScaler().fit(Xtr)
        Str, Sva = scaler.transform(Xtr), scaler.transform(Xva)
        for n in [250, 500, 1000, 2000, 4000, 8000, 12000]:
            cfg = {'layers': [64, 64], 'lr': 1e-3, 'alpha': 1e-4,
                   'max_iter': 1000, 'train_size': n}
            for seed in [3, 4]:
                rid = base._record_id('mlp_capreps_phaseE', seed, cfg)
                if rid in done: continue
                t0 = time.perf_counter()
                model = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=1000,
                                      random_state=seed)
                model.fit(Str[:n], ytr[:n])
                row = {'id': rid, 'kind': 'mlp_capreps_phaseE', 'split': seed,
                       'seed': seed, 'config': cfg,
                       'val_accuracy': float(np.mean(model.predict(Sva) == yva)),
                       'train_accuracy': float(np.mean(model.predict(Str[:n]) == ytr[:n])),
                       'fit_seconds_wall': float(time.perf_counter() - t0),
                       'n_iter': int(model.n_iter_), 'hit_max_iter': bool(model.n_iter_ >= 1000)}
                add(row); done.add(rid)
                print(f"Phase E n={n} seed={seed} val={row['val_accuracy']:.4f} n_iter={row['n_iter']}", flush=True)

        # Five shared stratified splits, pairing the original 150 cap with a
        # 5,000 ceiling for the slowest original Phase C learning rate.
        cfg = {'layers': [64, 64], 'lr': 1e-4, 'alpha': 1e-4}
        for split, (itr, iva) in enumerate(base.stratified_splits(y, 5, seed=522)):
            for cap in [150, 5000]:
                kind = f'mlp_capreps_lr0001_cap{cap}'
                actual = {**cfg, 'max_iter': cap}
                rid = base._record_id(kind, split, actual)
                if rid in done: continue
                row = fit(kind, actual, X[itr], y[itr], X[iva], y[iva], 522 + split,
                          batch=200, split=split, max_iter=cap)
                add(row); done.add(rid)
                print(f"LR 0.0001 cap={cap} split={split} val={row['val_accuracy']:.4f} n_iter={row['n_iter']}", flush=True)

        # Paired cap sensitivity on Phase F's simple architecture; high-cap
        # records already exist for the same split and five seeds.
        for seed, (name, h) in enumerate([('simple', [16])] * 5):
            cfg = {'layers': h, 'lr': .01, 'alpha': .1, 'max_iter': 150}
            rid = base._record_id('mlp_capreps_phaseF_simple_150', seed, cfg)
            if rid in done: continue
            row = fit('mlp_capreps_phaseF_simple_150', cfg, Xtr, ytr, Xva, yva,
                      seed, batch='auto', split=seed, max_iter=150)
            add(row); done.add(rid)
            print(f"Phase F simple cap=150 seed={seed} val={row['val_accuracy']:.4f} n_iter={row['n_iter']}", flush=True)

    recs = existing()
    old_e = json.loads((RESULTS / 'phaseE.json').read_text())
    all_e = base._read_records(RESULTS / 'exploration522_mlp_capcompletion_records.jsonl') + [
        r for r in recs if r['kind'] == 'mlp_capreps_phaseE']
    phase_e = {}
    for n in [250, 500, 1000, 2000, 4000, 8000, 12000]:
        rows = [r for r in all_e if r['kind'] in ('mlp_capcomplete_phaseE', 'mlp_capreps_phaseE')
                and r['config']['train_size'] == n]
        vals = np.array([r['val_accuracy'] for r in rows])
        phase_e[str(n)] = {'n': int(len(vals)), 'highcap_mean': float(vals.mean()),
                           'highcap_sd': float(vals.std(ddof=1)),
                           'mean_n_iter': float(np.mean([r['n_iter'] for r in rows])),
                           'capped_fits': int(sum(r['hit_max_iter'] for r in rows)),
                           'old_150_mean': float(old_e[str(n)]['mlp']),
                           'delta_pp': float((vals.mean() - old_e[str(n)]['mlp']) * 100)}

    lr_rows = [r for r in recs if r['kind'].startswith('mlp_capreps_lr0001_cap')]
    lr_paired = []
    for split in range(5):
        lo = next(r for r in lr_rows if r['config']['max_iter'] == 150 and r['split'] == split)
        hi = next(r for r in lr_rows if r['config']['max_iter'] == 5000 and r['split'] == split)
        lr_paired.append({'split': split, 'acc_150': lo['val_accuracy'], 'acc_5000': hi['val_accuracy'],
                          'delta_pp': (hi['val_accuracy'] - lo['val_accuracy']) * 100,
                          'n_iter_150': lo['n_iter'], 'n_iter_5000': hi['n_iter'],
                          'hit_5000': hi['hit_max_iter']})
    phasef_old = [r for r in recs if r['kind'] == 'mlp_capreps_phaseF_simple_150']
    phasef_new = [r for r in base._read_records(CAP1000) if r['kind'] == 'mlp_capcomplete_phaseF'
                  and r.get('phaseF_name') == 'MLP, simple']
    phasef_paired = []
    for seed in range(5):
        lo = next(r for r in phasef_old if r['seed'] == seed)
        hi = next(r for r in phasef_new if r['seed'] == seed)
        phasef_paired.append({'seed': seed, 'acc_150': lo['val_accuracy'], 'acc_1000': hi['val_accuracy'],
                              'delta_pp': (hi['val_accuracy'] - lo['val_accuracy']) * 100,
                              'n_iter_150': lo['n_iter'], 'n_iter_1000': hi['n_iter']})
    summary = {'status': 'locked', 'phase_e_five_seed': phase_e,
               'phase_e_note': 'Same original seven sizes; old means are from the original three-seed curve.',
               'lr_0001_150_vs_5000_five_shared_splits': lr_paired,
               'phase_f_simple_150_vs_1000_five_paired_seeds': phasef_paired,
               'lr_delta_mean_pp': float(np.mean([r['delta_pp'] for r in lr_paired])),
               'phase_f_simple_delta_mean_pp': float(np.mean([r['delta_pp'] for r in phasef_paired])),
               'n_new_records': len(recs), 'wall_seconds': time.perf_counter() - started,
               'test_rows_read': False}
    SUMMARY.write_text(json.dumps(summary, indent=2) + '\n')
    print(f"cap repetitions locked: {len(recs)} new records; {summary['wall_seconds']/60:.1f} min", flush=True)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
