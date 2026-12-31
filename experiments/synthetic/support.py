"""Training-only marginal energy initialization for two-view vMSTF."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from mstf.model import fit_vmstf
from experiments.synthetic.synthetic import generate, load, recovery


def initial_gates(pilot, exponent=2.):
    """Use the two marginal energies without assuming a known support size."""
    w = pilot.weights()
    if w.ndim != 3:
        raise ValueError("A two-view pilot is required")
    strength = np.linalg.norm(w, axis=-1)
    left = np.linalg.norm(strength, axis=1)
    right = np.linalg.norm(strength, axis=0)
    raw = np.outer(left, right).ravel()
    rms = np.sqrt(np.mean(raw**2))
    if not rms:
        return np.ones_like(raw)
    return np.clip(raw / rms, 1.e-5, 1.e5)**exponent


def pilot_grid():
    """Development uses only held-out responses, never the teacher weights."""
    for seed in range(1300, 1303):
        data, _ = generate(seed)
        train = [([x[:80] for x in xs], y[:80]) for xs, y in data]
        pilot = fit_vmstf(train)
        for power in (0., .5, 1., 2.):
            for penalty in (100., 1000.):
                model = fit_vmstf(train, (penalty, 1.), init_scale=initial_gates(pilot, power))
                errors = []
                for i, (xs, y) in enumerate(data):
                    pred = model.predict([x[80:] for x in xs])[:, i]
                    errors.append(np.sum((pred-y[80:])**2) / np.sum(y[80:]**2))
                yield seed, power, penalty, np.mean(errors)


def study(data, truth, seed):
    start = process_time()
    pilot = fit_vmstf(data)
    elapsed = process_time()-start
    # Frozen after the held-out response pilot. Include the control that
    # changes the penalty only, and charge the full pilot to the warm path.
    for name in ('original', 'penalty', 'warm'):
        start = process_time()
        if name == 'original':
            model = pilot
        elif name == 'penalty':
            model = fit_vmstf(data, (100., 1.))
        else:
            model = fit_vmstf(data, (100., 1.), init_scale=initial_gates(pilot))
        seconds = process_time()-start + (0. if name == 'penalty' else elapsed)
        n, f1, auc, rel = recovery(model, truth)
        yield [seed, name, len(model.history), n, f1, auc, rel, seconds]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mat', type=Path)
    parser.add_argument('--development', action='store_true')
    parser.add_argument('-o', type=Path, default=Path('support.csv'))
    args = parser.parse_args()
    if args.development:
        for record in pilot_grid():
            print(*record)
    else:
        with args.o.open('w', newline='') as f:
            rows = csv.writer(f, lineterminator='\n')
            rows.writerow(['seed', 'method', 'final_sweeps', 'active', 'support_f1',
                           'support_auc', 'weight_error', 'total_cpu_s'])
            rows.writerows(study(*load(args.mat), 'authors'))
            for seed in range(10, 20):
                rows.writerows(study(*generate(seed), seed))
                f.flush()
