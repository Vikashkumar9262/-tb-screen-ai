import hashlib
import json
import io
import numpy as np
import torch
from PIL import Image
from fastapi.testclient import TestClient
from backend.main import app
from src.models import build_model


def test_frozen_scoring_and_hash_check(tmp_path, monkeypatch):
    checkpoint=tmp_path/'resnet18.pt'; lock=tmp_path/'lock.json'
    torch.save({'model':'resnet18','size':224,'state_dict':build_model('resnet18').state_dict(),'epoch':1},checkpoint)
    with checkpoint.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
    spec={'primary_model':'resnet18','models':{'resnet18':{'threshold':.3354181945323944,'checkpoint_sha256':sha}}}
    lock.write_text(json.dumps(spec))
    monkeypatch.setenv('TB_CHECKPOINT',str(checkpoint)); monkeypatch.setenv('TB_EXPERIMENT_LOCK',str(lock))
    client=TestClient(app)
    assert client.get('/model-info').json()['threshold']==.3354181945323944
    buf=io.BytesIO(); Image.fromarray(np.arange(64*64,dtype=np.uint16).reshape(64,64)).save(buf,format='PNG')
    response=client.post('/research-score',files={'file':('sample.png',buf.getvalue(),'image/png')})
    assert response.status_code==200, response.text
    r=response.json(); assert r['predicted_dataset_label']==int(r['dataset_label_1_score']>=r['threshold'])
    explained=client.post('/research-score?explain=true',files={'file':('sample.png',buf.getvalue(),'image/png')})
    assert explained.status_code==200, explained.text
    assert explained.json()['gradcam_png_base64']
    assert abs(explained.json()['dataset_label_1_score']-r['dataset_label_1_score'])<1e-5
    assert client.post('/research-score',files={'file':('bad.png',b'bad','image/png')}).status_code==400
    spec['models']['resnet18']['checkpoint_sha256']='invalid'; lock.write_text(json.dumps(spec))
    assert client.get('/model-info').status_code==503
