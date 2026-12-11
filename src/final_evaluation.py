"""Evaluate frozen TB-Screen AI research models; never fit or tune here."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from skimage.feature import hog
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.metrics import evaluate
from src.models import build_model, grayscale8
from src.train import CXR, predict

MODELS = ('hog', 'cnn', 'resnet18')
EXPECTED = {'train': (228, 235), 'val': (49, 50),
            'test': (49, 51), 'external': (80, 58)}


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def interval(k, n):
    # Wilson 95% confidence interval for a binomial proportion.
    z = 1.959963984540054
    p = k / n
    d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return [float(max(0, c-h)), float(min(1, c+h))]


def load_scores(name, path, root, batch_size):
    if name == 'hog':
        clf = joblib.load(path)  # Load only your own trusted artifact.
        def score(df):
            xs = []
            for p in tqdm(df.path, desc='HOG features', unit='image'):
                with Image.open(root / p) as im:
                    arr = np.asarray(ImageOps.pad(grayscale8(im), (128, 128),
                                                 method=Image.Resampling.BILINEAR))/255.
                xs.append(hog(arr, orientations=9, pixels_per_cell=(16,16),
                              cells_per_block=(2,2)))
            return clf.predict_proba(np.stack(xs))[:, list(clf.classes_).index(1)]
        return score, None
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if ckpt['model'] != name:
        raise ValueError(f'Wrong checkpoint: {path}')
    model = build_model(name, pretrained=False)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    def score(df):
        loader = DataLoader(CXR(df, root, ckpt['size'], False),
                            batch_size=batch_size, shuffle=False, num_workers=0)
        y, s = predict(model, loader, torch.device('cpu'))
        if not np.array_equal(y, df.label.to_numpy()):
            raise ValueError('Prediction order mismatch')
        return s
    return score, int(ckpt['epoch'])


def main(a):
    root, results, checkpoints = map(Path, (a.root, a.results, a.checkpoints))
    manifest = Path(a.manifest)
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(f'{out} already exists; do not overwrite a final run.')
    df = pd.read_csv(manifest)
    if not df.case_id.is_unique or not df.sha256.is_unique:
        raise ValueError('Duplicate cases or hashes in manifest')
    if set(df.split) != set(EXPECTED):
        raise ValueError('Unexpected splits')
    groups = {k: df[df.split == k].reset_index(drop=True) for k in EXPECTED}
    for k, g in groups.items():
        if tuple(int((g.label == i).sum()) for i in (0,1)) != EXPECTED[k]:
            raise ValueError(f'Unexpected counts: {k}')
        if len(g) != sum(EXPECTED[k]) or set(g.site) != {'montgomery' if k == 'external' else 'shenzhen'}:
            raise ValueError(f'Unexpected labels or site: {k}')
    lock = {'manifest_sha256': sha256(manifest), 'target_sensitivity': 0.9,
            'selection_rule': 'Highest validation ROC-AUC among models meeting sensitivity >= 0.90',
            'models': {}, 'notice': 'Research only; not a clinical diagnostic system.'}
    scorers = {}
    # Verify every model and validation threshold BEFORE scoring any held-out set.
    for name in MODELS:
        folder = results / name
        report_path = folder / 'threshold_analysis' / 'threshold_report.json'
        report = read_json(report_path)
        if report['model'] != name or report['dataset'] != 'validation' or not np.isclose(report['target_recall'], .9):
            raise ValueError(f'Wrong threshold report: {name}')
        t = float(report['screening']['threshold'])
        if not 0 <= t <= 1:
            raise ValueError(f'Invalid threshold: {name}')
        saved = pd.read_csv(folder / 'val_predictions.csv')  # Match threshold.py parser.
        val = groups['val']
        for key in ('path', 'case_id', 'site', 'label'):
            if not np.array_equal(saved[key].to_numpy(), val[key].to_numpy()):
                raise ValueError(f'Validation manifest mismatch: {name}/{key}')
        path = checkpoints / ('hog.joblib' if name == 'hog' else f'{name}.pt')
        scorer, epoch = load_scores(name, path, root, a.batch_size)
        print(f'Checking frozen validation predictions: {name}', flush=True)
        fresh = scorer(val)
        old = saved.score.to_numpy()
        if not np.allclose(fresh, old, rtol=1e-5, atol=1e-6):
            raise ValueError(f'Checkpoint scores differ from saved validation scores: {name}')
        if not np.array_equal(fresh >= t, old >= t):
            raise ValueError(f'Validation decisions differ at the frozen threshold: {name}. Check score precision before testing.')
        m = evaluate(val.label.to_numpy(), fresh, t)
        for key in ('tn', 'fp', 'fn', 'tp'):
            if m[key] != report['screening'][key]:
                raise ValueError(f'Operating point changed: {name}/{key}. Check score precision and environment before testing.')
        if m['recall'] < .9:
            raise ValueError(f'Validation sensitivity target not met: {name}')
        lock['models'][name] = {'threshold': t, 'checkpoint': str(path),
                                'checkpoint_sha256': sha256(path), 'epoch': epoch,
                                'threshold_report_sha256': sha256(report_path),
                                'validation': m}
        scorers[name] = scorer
    lock['primary_model'] = max(MODELS, key=lambda n: lock['models'][n]['validation']['roc_auc'])
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'experiment_lock.json', lock)
    print(f"Frozen primary model: {lock['primary_model']}", flush=True)
    rows = []
    for name in MODELS:
        folder = out / name
        folder.mkdir()
        report = {}
        t = lock['models'][name]['threshold']
        for split in ('test', 'external'):
            print(f'Evaluating {name} / {split}', flush=True)
            g = groups[split]
            s = scorers[name](g)
            if not np.isfinite(s).all() or ((s < 0) | (s > 1)).any():
                raise ValueError('Invalid scores')
            m = evaluate(g.label.to_numpy(), s, t)
            m['sensitivity_ci95'] = interval(m['tp'], m['tp']+m['fn'])
            m['specificity_ci95'] = interval(m['tn'], m['tn']+m['fp'])
            report[split] = m
            g[['path','site','case_id','label']].assign(score=s, prediction=(s>=t).astype(int)).to_csv(folder / f'{split}_predictions.csv', index=False)
            rows.append({'model': name, 'split': split, **m})
        write_json(folder / 'metrics.json', report)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / 'comparison.csv', index=False)
    print(summary[['model','split','threshold','accuracy','recall','specificity','f1','roc_auc','fp','fn']].round(4).to_string(index=False))
    print(f'Results saved to {out}. No training or threshold tuning performed.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default='data/raw')
    p.add_argument('--manifest', default='data/metadata/manifest.csv')
    p.add_argument('--results', default='results')
    p.add_argument('--checkpoints', default='checkpoints')
    p.add_argument('--out', default='results/final_evaluation')
    p.add_argument('--batch-size', type=int, default=8)
    a = p.parse_args()
    if a.batch_size < 1:
        p.error('batch-size must be positive')
    main(a)
