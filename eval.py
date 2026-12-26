"""Evaluate complete soft and binary prediction sets using the bundled COD metrics."""
import csv
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import config
import py_sod_metrics as metrics

COLUMNS = ['S', 'meanE', 'wF', 'MAE', 'maxF', 'meanF', 'maxE']


def score_pair(job):
    prediction, mask = job
    pred = cv2.imread(str(prediction), cv2.IMREAD_GRAYSCALE)
    gt = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
    if gt is None or pred is None or gt.shape != pred.shape:
        raise ValueError(f'Missing or misaligned pair {prediction}, {mask}')
    sm, em, wf, mae, fm = (metrics.Smeasure(), metrics.Emeasure(),
                           metrics.WeightedFmeasure(), metrics.MAE(), metrics.Fmeasure())
    for metric in (sm, em, wf, mae, fm):
        metric.step(pred, gt)
    # Average the threshold curves across images before taking a maximum.
    return np.concatenate(([sm.get_results()['sm'], wf.get_results()['wfm'],
                            mae.get_results()['mae']], em.get_results()['em']['curve'],
                           fm.get_results()['fm']['curve']))


def summarize(matrix):
    if matrix.shape[1] != 515 or not np.isfinite(matrix).all():
        raise ValueError('Incomplete or nonfinite scores')
    values = matrix.mean(axis=0)
    em, fm = values[3:259], values[259:]
    return [values[0], em.mean(), values[1], values[2], fm.max(), fm.mean(), em.max()]


def read_splits():
    path = Path(config.BASE_DIR) / 'resources/manifest_4040.csv'
    with path.open(encoding='utf-8-sig') as source:
        manifest = list(csv.DictReader(source))
    for dataset, count in config.SPLIT_COUNTS.items():
        rows = sorted((r for r in manifest if r['source'] == dataset and r['split'] != 'train'),
                      key=lambda row: row['gt'])
        truth = Path(config.test_root) / dataset / 'GT'
        if (len(rows) != count or len({r['gt'] for r in rows}) != count or
                any(not (truth / r['gt']).is_file() for r in rows)):
            raise ValueError(f'Manifest mismatch for {dataset}')
        yield dataset, rows, truth


def evaluate():
    cv2.setNumThreads(1)
    output = Path(config.EVAL_ROOT)
    output.mkdir(parents=True, exist_ok=True)
    base = Path(config.RESULTS_ROOT) / config.EXP_NAME
    summary = [['Dataset', 'Prediction', 'Subset', 'N', *COLUMNS]]
    with Pool(4) as pool:
        for dataset, rows, truth in read_splits():
            for name, directory in [('soft', base / dataset), ('binary', base / 'binary' / dataset)]:
                jobs = [(directory / r['gt'], truth / r['gt']) for r in rows]
                matrix = np.stack(pool.map(score_pair, jobs, chunksize=4))
                result = [dataset, name, 'full', len(matrix), *summarize(matrix)]
                summary.append(result)
                print(*result, flush=True)
                with (output / f'{dataset}-{name}.csv').open('w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['image', 'gt', 'train_matches', 'val_matches', 'S', 'meanE', 'wF', 'MAE'])
                    for r, v in zip(rows, matrix):
                        writer.writerow([r['image'], r['gt'], r['train_matches'], r['val_matches'],
                                         v[0], v[3:259].mean(), v[1], v[2]])
                with (output / 'summary.tmp').open('w', newline='') as f:
                    csv.writer(f).writerows(summary)
                (output / 'summary.tmp').replace(output / 'summary.csv')


if __name__ == '__main__':
    evaluate()
