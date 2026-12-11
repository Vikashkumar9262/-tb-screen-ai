import torch
from torch import nn
from PIL import Image
import numpy as np

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]; c=3
        for n in [16,32,64,128]:
            layers += [nn.Conv2d(c,n,3,padding=1,bias=False),nn.BatchNorm2d(n),nn.ReLU(),nn.MaxPool2d(2)]; c=n
        self.net=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.25),nn.Linear(c,1))
    def forward(self,x): return self.net(x).squeeze(1)

def build_model(name, pretrained=False):
    if name=='cnn': return CNN()
    if name=='resnet18':
        from torchvision.models import resnet18, ResNet18_Weights
        m=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc=nn.Linear(m.fc.in_features,1)
        class ResNetBinary(nn.Module):
            def __init__(self, base): super().__init__(); self.base=base
            def forward(self,x): return self.base(x).squeeze(1)
        return ResNetBinary(m)
    raise ValueError(name)

def grayscale8(im):
    # Preserve high-bit-depth radiographs instead of clipping via PIL convert('L').
    arr=np.asarray(im if im.mode in ('L','I','I;16','I;16B','I;16L','F') else im.convert('L'),dtype=np.float32)
    lo,hi=np.percentile(arr,[.5,99.5])
    if hi<=lo: lo,hi=float(arr.min()),float(arr.max())
    if hi<=lo: raise ValueError('Constant intensity image')
    return Image.fromarray(np.clip((arr-lo)*255/(hi-lo),0,255).astype(np.uint8))

def image_tensor(im, size=224, augment=False):
    # Preserve aspect ratio and intensity. No flipping of anatomical laterality.
    from PIL import ImageOps
    im=ImageOps.pad(grayscale8(im),(size,size),method=Image.Resampling.BILINEAR,color=0)
    if augment:
        angle=float(torch.empty(1).uniform_(-5,5).item()); im=im.rotate(angle,resample=Image.Resampling.BILINEAR,fillcolor=0)
    arr=np.asarray(im,dtype=np.float32)/255
    x=torch.from_numpy(arr.copy()).unsqueeze(0).repeat(3,1,1)
    return (x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
