"""Frozen-model retrospective analysis and CSV summary repair."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import roc_curve, roc_auc_score
from tqdm import tqdm

from src.models import build_model, grayscale8, image_tensor

NOTICE = 'Retrospective research only; not clinical diagnosis or lesion localization.'
SPLITS = ('test', 'external')
FEATURE_COLUMNS = [
    'width', 'height', 'aspect_ratio', 'megapixels',
    'scaled_mean', 'scaled_std', 'scaled_p10', 'scaled_p90',
]


def write_image_shift_summary(frame, destination):
    """Write a single-header CSV compatible with PowerShell and Pandas."""
    required = ['split', 'label', *FEATURE_COLUMNS]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f'Missing image feature columns: {missing}')
    data = frame[required].copy()
    if not data['split'].isin(SPLITS).all() or not data['label'].isin([0, 1]).all():
        raise ValueError('Invalid split or label in image features')
    for column in FEATURE_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors='raise')
    if not np.isfinite(data[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError('Non-finite image feature values')
    summary = data.groupby(['split', 'label'])[FEATURE_COLUMNS].agg(
        ['count', 'mean', 'std', 'median']
    )
    summary.columns = [f'{feature}_{stat}' for feature, stat in summary.columns]
    summary = summary.reset_index()
    destination = Path(destination)
    temporary = destination.with_suffix(destination.suffix + '.tmp')
    summary.to_csv(temporary, index=False)
    temporary.replace(destination)
    return summary


def repair_summary(out):
    """Repair the CSV using saved image features, without running inference."""
    out = Path(out)
    source = out / 'image_features.csv'
    if not source.is_file():
        raise FileNotFoundError(f'Cached image features not found: {source}')
    frame = pd.read_csv(source)
    if frame.empty:
        raise ValueError('Cached image features are empty')
    destination = out / 'image_shift_summary_flat.csv'
    summary = write_image_shift_summary(frame, destination)
    columns = [
        'split', 'label', 'width_count', 'width_mean', 'height_mean',
        'aspect_ratio_mean', 'scaled_mean_mean', 'scaled_std_mean',
    ]
    print(summary[columns].round(4).to_string(index=False))
    print(f'\nSaved: {destination}')
    print('Original CSV, checkpoints, plots and Grad-CAM files unchanged.')
    print('No image processing, model inference, training or threshold tuning performed.')
    return summary



def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def get_predictions(final, manifest, lock):
    frames = []
    for split in SPLITS:
        expected = manifest.loc[manifest.split == split].reset_index(drop=True)
        frame = pd.read_csv(final / 'resnet18' / f'{split}_predictions.csv')
        for col in ('path', 'site', 'case_id', 'label'):
            if not np.array_equal(frame[col].to_numpy(), expected[col].to_numpy()):
                raise ValueError(f'Prediction/manifest mismatch: {split}/{col}')
        if not frame.prediction.isin([0, 1]).all() or not frame.score.between(0, 1).all():
            raise ValueError(f'Invalid predictions: {split}')
        # Preserve the original decisions, checking them at the frozen threshold.
        t = lock['models']['resnet18']['threshold']
        if not np.array_equal(frame.prediction.to_numpy(), (frame.score.to_numpy() >= t).astype(int)):
            raise ValueError(f'Saved decisions disagree with frozen threshold: {split}')
        y, p = frame.label, frame.prediction
        frame['outcome'] = np.select([(y == 0) & (p == 0), (y == 0) & (p == 1),
                                      (y == 1) & (p == 0), (y == 1) & (p == 1)],
                                     ['TN', 'FP', 'FN', 'TP'], default='INVALID')
        frame['split'] = split
        metrics = read_json(final / 'resnet18' / 'metrics.json')[split]
        for outcome in ('TN', 'FP', 'FN', 'TP'):
            if int((frame.outcome == outcome).sum()) != metrics[outcome.lower()]:
                raise ValueError(f'Confusion counts differ: {split}/{outcome}')
        frame['width'] = expected.width
        frame['height'] = expected.height
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def image_features(path):
    with Image.open(path) as im:
        mode = im.mode
        width, height = im.size
        # These are descriptive statistics of robustly scaled images, not raw exposure.
        gray = grayscale8(im)
        thumb = np.asarray(gray.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    return dict(mode=mode, aspect_ratio=width/height, megapixels=width*height/1e6,
                scaled_mean=float(thumb.mean()), scaled_std=float(thumb.std()),
                scaled_p10=float(np.percentile(thumb, 10)), scaled_p90=float(np.percentile(thumb, 90)))


def plot_scores(frame, t, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for split, ax in zip(SPLITS, axes):
        g = frame[frame.split == split]
        for y, name in [(0, 'Normal label'), (1, 'TB-associated label')]:
            ax.hist(g.loc[g.label == y, 'score'], bins=np.linspace(0, 1, 21), alpha=.55, label=name)
        ax.axvline(t, linestyle='--', label='Frozen threshold')
        ax.set(title=split, xlabel='Model score (not calibrated risk)', ylabel='Images', xlim=(0, 1))
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / 'score_distribution.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    for split in SPLITS:
        g = frame[frame.split == split]
        fpr, tpr, _ = roc_curve(g.label, g.score)
        ax.plot(fpr, tpr, label=f'{split}: AUC {roc_auc_score(g.label, g.score):.4f}')
        tn, fp, fn, tp = [int((g.outcome == name).sum()) for name in ('TN','FP','FN','TP')]
        ax.scatter(fp/(fp+tn), tp/(tp+fn), marker='o', label=f'{split}: frozen operating point')
    ax.plot([0, 1], [0, 1], linestyle='--', color='gray')
    ax.set(xlabel='False positive rate', ylabel='Sensitivity', title='Retrospective ROC curves (no threshold selection)')
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / 'roc_comparison.png', dpi=150); plt.close(fig)


def plot_features(frame, out):
    cols = ['megapixels','aspect_ratio','scaled_mean','scaled_std']
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for col, ax in zip(cols, axes.flat):
        groups = [frame.loc[(frame.split == s) & (frame.label == y), col].to_numpy()
                  for s in SPLITS for y in (0, 1)]
        ax.boxplot(groups, showfliers=True)
        ax.set_xticks(range(1, 5), ['Test 0','Test 1','Ext 0','Ext 1'])
        ax.set_title(col)
    fig.suptitle('Image characteristics by site and dataset label'); fig.tight_layout()
    fig.savefig(out / 'image_shift.png', dpi=150); plt.close(fig)


def gradcam(model, im, size):
    # Positive-class logit attribution at the last residual block output.
    activations = []
    hook = model.base.layer4[-1].register_forward_hook(lambda m, i, o: activations.append(o))
    try:
        x = image_tensor(im, size, augment=False).unsqueeze(0).requires_grad_(True)
        with torch.enable_grad():
            logit = model(x).reshape(-1)[0]
            a = activations[0]
            grad = torch.autograd.grad(logit, a)[0]
            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = (weights * a).sum(dim=1, keepdim=True).relu()
            cam = torch.nn.functional.interpolate(cam, (size, size), mode='bilinear', align_corners=False)[0,0]
            cam = cam - cam.min()
            peak = float(cam.max().detach())
            cam = cam / peak if peak > 0 else torch.zeros_like(cam)
        base = np.asarray(ImageOps.pad(grayscale8(im), (size,size), method=Image.Resampling.BILINEAR, color=0))
        return base, cam.detach().cpu().numpy(), float(logit.detach().sigmoid()), peak > 0
    finally:
        hook.remove()


def save_cams(frame, root, checkpoint, out, examples):
    ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if ck['model'] != 'resnet18':
        raise ValueError('Expected ResNet-18 checkpoint')
    model = build_model('resnet18', pretrained=False)
    model.load_state_dict(ck['state_dict']); model.eval()
    folder = out / 'gradcam'; folder.mkdir()
    records = []
    # Deterministic example selection: most confident errors and correct cases.
    for split in SPLITS:
        for outcome in ('FN','FP','TN','TP'):
            g = frame[(frame.split == split) & (frame.outcome == outcome)]
            g = g.sort_values(['score','case_id'], ascending=[outcome in ('FN','TN'), True]).head(examples)
            for row in g.itertuples():
                with Image.open(root / row.path) as im:
                    base, cam, score, nonzero = gradcam(model, im, ck['size'])
                if not np.isclose(score, row.score, rtol=1e-4, atol=1e-5):
                    raise ValueError(f'Grad-CAM score mismatch: {row.case_id}')
                fig, axes = plt.subplots(1, 2, figsize=(7, 4))
                for ax in axes:
                    ax.imshow(base, cmap='gray', vmin=0, vmax=255); ax.axis('off')
                axes[0].set_title('Model input')
                if nonzero:
                    axes[1].imshow(cam, cmap='jet', vmin=0, vmax=1, alpha=.45*cam)
                axes[1].set_title('Positive-logit Grad-CAM' if nonzero else 'No positive activation')
                fig.suptitle(f'{split} | {outcome} | score {score:.4f}')
                fig.text(.5,.02,'Research only; heatmap is not lesion localization',ha='center',fontsize=8)
                fig.tight_layout(rect=(0,.05,1,.93))
                name = f'{split}_{outcome}_{row.case_id.replace(":", "_")}.png'
                fig.savefig(folder / name, dpi=150); plt.close(fig)
                records.append(dict(split=split, case_id=row.case_id, outcome=outcome, score=score, nonzero_cam=nonzero, file=name))
    pd.DataFrame(records).to_csv(folder / 'index.csv', index=False)


def main(args):
    root, manifest_path, final, out = map(Path, (args.root,args.manifest,args.final,args.out))
    lock = read_json(final / 'experiment_lock.json')
    if lock['primary_model'] != 'resnet18' or digest(manifest_path) != lock['manifest_sha256']:
        raise ValueError('Primary model or manifest differs from frozen evaluation')
    checkpoint = Path(args.checkpoint)
    if digest(checkpoint) != lock['models']['resnet18']['checkpoint_sha256']:
        raise ValueError('Checkpoint differs from frozen evaluation')
    frame = get_predictions(final, pd.read_csv(manifest_path), lock)
    if out.exists():
        raise FileExistsError(
            f'Output already exists: {out}. Use --repair-summary to repair the CSV '
            'or choose a new --out folder for a full analysis.'
        )
    out.mkdir(parents=True, exist_ok=False)
    t = lock['models']['resnet18']['threshold']
    frame[frame.outcome.isin(['FP','FN'])].to_csv(out / 'errors.csv', index=False)
    summary = pd.crosstab(frame.split, frame.outcome).reindex(columns=['TN','FP','FN','TP'], fill_value=0)
    summary.to_csv(out / 'error_counts.csv'); print(summary.to_string())
    frame.groupby(['split','label']).score.describe().to_csv(out / 'score_summary.csv')
    plot_scores(frame, t, out)
    features = [image_features(root / p) for p in tqdm(frame.path, desc='Image statistics', unit='image')]
    frame = pd.concat([frame, pd.DataFrame(features)], axis=1)
    frame.to_csv(out / 'image_features.csv', index=False)
    write_image_shift_summary(frame, out / 'image_shift_summary.csv')
    frame.groupby(['split','label','mode']).size().rename('count').to_csv(out / 'image_modes.csv')
    plot_features(frame, out)
    if not args.skip_gradcam:
        save_cams(frame, root, checkpoint, out, args.examples)
    (out / 'analysis_notes.json').write_text(json.dumps({'model':'resnet18','threshold':t,'manifest_sha256':lock['manifest_sha256'], 'checkpoint_sha256':lock['models']['resnet18']['checkpoint_sha256'], 'notice':NOTICE,'scope':'Retrospective analysis of already evaluated test sets; no model or threshold selection. Image statistics are descriptive, and normalized intensity is not raw exposure. Grad-CAM shows positive-class logit attribution, not disease localization.'}, indent=2), encoding='utf-8')
    print(f'Analysis saved to {out}. No training or threshold tuning performed.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default='data/raw')
    p.add_argument('--manifest', default='data/metadata/manifest.csv')
    p.add_argument('--final', default='results/final_evaluation')
    p.add_argument('--checkpoint', default='checkpoints/resnet18.pt')
    p.add_argument('--out', default='results/research_analysis')
    p.add_argument('--examples', type=int, default=2)
    p.add_argument('--skip-gradcam', action='store_true')
    p.add_argument('--repair-summary', action='store_true',
                   help='Write a flat CSV from existing image_features.csv only')
    a = p.parse_args()
    if a.examples < 1: p.error('--examples must be positive')
    if a.repair_summary:
        repair_summary(a.out)
    else:
        main(a)
