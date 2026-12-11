import numpy as np
import pytest
from PIL import Image
import torch
from src.data import PATTERNS,prepare
from src.metrics import evaluate
from src.models import CNN, image_tensor, grayscale8

def test_names():
    assert PATTERNS['shenzhen'].fullmatch('CHNCXR_0001_0.png')[2]=='0'
    assert PATTERNS['montgomery'].fullmatch('MCUCXR_0001_1.png')[2]=='1'
    assert not PATTERNS['montgomery'].fullmatch('mask.png')

def test_metrics():
    m=evaluate([0,0,1,1],[.1,.8,.9,.2]); assert m['recall']==.5 and m['specificity']==.5 and m['tp']==1

def test_16bit():
    im=Image.fromarray(np.linspace(0,4095,64*64).reshape(64,64).astype('uint16'))
    arr=np.asarray(grayscale8(im)); assert arr.max()==255 and len(np.unique(arr))>100
    x=image_tensor(im,64); assert x.shape==(3,64,64) and torch.isfinite(x).all()

def test_model():
    assert CNN().eval()(torch.randn(2,3,64,64)).shape==(2,)

def test_missing_data(tmp_path):
    with pytest.raises(ValueError,match='Expected official'): prepare(tmp_path/'raw',tmp_path/'meta')
    assert (tmp_path/'meta'/'audit.json').is_file()

def test_api_health(monkeypatch,tmp_path):
    from fastapi.testclient import TestClient
    from backend.main import app
    monkeypatch.setenv('TB_CHECKPOINT',str(tmp_path/'missing.pt'))
    client=TestClient(app); assert client.get('/health').json()['checkpoint_exists'] is False
    assert client.post('/research-score',files={'file':('image.png',b'fake','image/png')}).status_code==503
