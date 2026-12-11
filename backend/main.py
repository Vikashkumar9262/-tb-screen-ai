"""Local-only research scoring of the frozen ResNet-18 experiment."""
import base64
import hashlib
import io
import json
import math
import os
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from src.models import build_model, image_tensor

app = FastAPI(title='TB-Screen AI Research API', version='1.0')
NOTICE = 'Research only; dataset-label score, not a diagnosis or clinical risk estimate. Not clinically validated.'
LIMIT = 32 * 1024 * 1024
MAX_PIXELS = 25_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
INFERENCE_LOCK = threading.Lock()


def checkpoint_path():
    return Path(os.getenv('TB_CHECKPOINT', 'checkpoints/resnet18.pt'))


def lock_path():
    return Path(os.getenv('TB_EXPERIMENT_LOCK', 'results/final_evaluation/experiment_lock.json'))


@lru_cache(maxsize=1)
def load_frozen(path, checkpoint_stamp, lockfile, lock_stamp):
    lock = json.loads(Path(lockfile).read_text(encoding='utf-8'))
    if lock['primary_model'] != 'resnet18':
        raise ValueError('Expected frozen ResNet-18 primary model')
    spec = lock['models']['resnet18']
    with Path(path).open('rb') as f:
        sha = hashlib.file_digest(f, 'sha256').hexdigest()
    if sha != spec['checkpoint_sha256']:
        raise ValueError('Checkpoint hash differs from experiment lock')
    threshold = float(spec['threshold'])
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Invalid frozen threshold')
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if ck['model'] != 'resnet18' or ck['size'] != 224:
        raise ValueError('Unexpected architecture or input size')
    model = build_model('resnet18', pretrained=False)
    model.load_state_dict(ck['state_dict'])
    model.eval()
    return model, {'model': 'resnet18', 'size': 224, 'threshold': threshold,
                   'checkpoint_sha256': sha, 'epoch': ck.get('epoch'), 'notice': NOTICE}


def frozen():
    p, l = checkpoint_path(), lock_path()
    if not p.is_file() or not l.is_file():
        raise HTTPException(503, 'Frozen checkpoint and experiment lock are required.')
    try:
        return load_frozen(str(p.resolve()), p.stat().st_mtime_ns, str(l.resolve()), l.stat().st_mtime_ns)
    except Exception as exc:
        raise HTTPException(503, 'Frozen model verification failed. Check the local checkpoint and experiment lock.') from exc


@app.get('/health')
def health():
    return {'status': 'ok', 'checkpoint_exists': checkpoint_path().is_file(),
            'experiment_lock_exists': lock_path().is_file(), 'notice': NOTICE}


@app.get('/model-info')
def model_info():
    _, metadata = frozen()
    return metadata


def encode_overlay(base, cam):
    # Color attribution overlay; not anatomical localization.
    gray = np.repeat(base[..., None], 3, axis=2).astype(np.float32)
    color = np.stack([np.ones_like(cam)*255, cam*180, np.zeros_like(cam)], axis=-1)
    alpha = 0.45 * cam[..., None]
    out = Image.fromarray(np.clip(gray*(1-alpha)+color*alpha,0,255).astype(np.uint8))
    buf = io.BytesIO(); out.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


@app.post('/research-score')
def score(file: UploadFile = File(...), explain: bool = False):
    model, metadata = frozen()
    raw = file.file.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise HTTPException(413, 'Image exceeds 32 MiB')
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in {'PNG', 'JPEG'} or im.width*im.height > MAX_PIXELS or min(im.size)<64:
                raise ValueError('Unsupported format or dimensions')
            im.load()
            with INFERENCE_LOCK:
                if explain:
                    from src.research_analysis import gradcam
                    base, cam, p, nonzero = gradcam(model, im, metadata['size'])
                else:
                    with torch.inference_mode():
                        p = float(model(image_tensor(im, metadata['size']).unsqueeze(0)).sigmoid().item())
        if not math.isfinite(p) or not 0 <= p <= 1:
            raise RuntimeError('Nonfinite model score')
    except (ValueError, UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise HTTPException(400, 'Invalid or unsupported PNG/JPEG image') from exc
    result = {**metadata, 'dataset_label_1_score': p,
              'predicted_dataset_label': int(p >= metadata['threshold'])}
    if explain:
        result.update(gradcam_png_base64=encode_overlay(base, cam),
                      gradcam_nonzero=bool(nonzero),
                      gradcam_notice='Positive-class logit attribution, not disease localization.')
    return result
