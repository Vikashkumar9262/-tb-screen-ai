import argparse, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from src.models import build_model,image_tensor,grayscale8
from src.metrics import evaluate

class CXR(Dataset):
    def __init__(self,df,root,size,augment=False): self.df=df.reset_index(drop=True); self.root=Path(root); self.size=size; self.augment=augment
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]
        with Image.open(self.root/r.path) as im: x=image_tensor(im,self.size,self.augment)
        return x,torch.tensor(r.label,dtype=torch.float32)

def predict(model,loader,device):
    model.eval(); scores=[]; labels=[]
    with torch.inference_mode():
        for x,y in loader:
            scores.extend(torch.sigmoid(model(x.to(device))).cpu().tolist()); labels.extend(y.tolist())
    return np.array(labels,dtype=int),np.array(scores)

def save_results(name,groups,scores,out,threshold=.5):
    out=Path(out)/name; out.mkdir(parents=True,exist_ok=True)
    report={}
    for stale in out.glob('*_predictions.csv'): stale.unlink()
    for split,df in groups.items():
        if split=='train' or split not in scores: continue
        prob=np.asarray(scores[split]); y=df.label.to_numpy(); report[split]=evaluate(y,prob,threshold)
        df[['path','site','case_id','label']].assign(score=prob,prediction=(prob>=threshold).astype(int)).to_csv(out/f'{split}_predictions.csv',index=False)
    (out/'metrics.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))

def main(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    df=pd.read_csv(a.manifest); groups={k:df[df.split==k].reset_index(drop=True) for k in ['train','val','test','external']}
    assert all(len(g)>0 for g in groups.values()),'Empty split'
    assert df.sha256.is_unique and df.case_id.is_unique,'Duplicate leakage'
    assert set(groups['external'].site)=={'montgomery'} and set(df[df.split!='external'].site)=={'shenzhen'},'Site leakage'
    eval_splits=['val','test','external'] if a.final_eval else ['val']
    if not a.final_eval: print('Development mode: held-out test and external sets will not be scored.')
    if a.model=='hog':
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        from skimage.feature import hog
        from PIL import ImageOps
        import joblib
        def features(g):
            xs=[]
            for path in g.path:
                with Image.open(Path(a.root)/path) as im:
                    arr=np.asarray(ImageOps.pad(grayscale8(im),(128,128),method=Image.Resampling.BILINEAR))/255.
                xs.append(hog(arr,orientations=9,pixels_per_cell=(16,16),cells_per_block=(2,2)))
            return np.stack(xs)
        clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=a.seed)); clf.fit(features(groups['train']),groups['train'].label)
        Path(a.checkpoints).mkdir(parents=True,exist_ok=True); joblib.dump(clf,Path(a.checkpoints)/'hog.joblib')
        save_results('hog',groups,{k:clf.predict_proba(features(v))[:,1] for k,v in groups.items() if k in eval_splits},a.out); return
    device=torch.device('cuda' if torch.cuda.is_available() and not a.cpu else 'cpu'); print('Device:',device)
    loaders={k:DataLoader(CXR(v,a.root,a.size,k=='train'),batch_size=a.batch_size,shuffle=k=='train',num_workers=0) for k,v in groups.items()}
    model=build_model(a.model,pretrained=a.pretrained).to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr); loss_fn=nn.BCEWithLogitsLoss()
    best=-1.; history=[]; checkpoint=Path(a.checkpoints)/f'{a.model}.pt'; checkpoint.parent.mkdir(parents=True,exist_ok=True)
    for epoch in range(1,a.epochs+1):
        model.train(); total=0.
        for x,y in loaders['train']:
            x,y=x.to(device),y.to(device); opt.zero_grad(); loss=loss_fn(model(x),y); loss.backward(); opt.step(); total+=loss.item()*len(y)
        y,s=predict(model,loaders['val'],device); m=evaluate(y,s); row={'epoch':epoch,'train_loss':total/len(groups['train']),'val_roc_auc':m['roc_auc'],'val_f1':m['f1']}; history.append(row); print(row,flush=True)
        if m['roc_auc']>best:
            best=m['roc_auc']; torch.save({'model':a.model,'size':a.size,'threshold':.5,'state_dict':model.state_dict(),'epoch':epoch,'seed':a.seed,'pretrained':a.pretrained},checkpoint)
    model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True)['state_dict'])
    save_results(a.model,groups,{k:predict(model,v,device)[1] for k,v in loaders.items() if k in eval_splits},a.out)
    pd.DataFrame(history).to_csv(Path(a.out)/a.model/'history.csv',index=False)
    (Path(a.out)/a.model/'config.json').write_text(json.dumps(vars(a),indent=2,default=str))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--model',choices=['hog','cnn','resnet18'],required=True); p.add_argument('--manifest',default='data/metadata/manifest.csv'); p.add_argument('--root',default='data/raw'); p.add_argument('--out',default='results'); p.add_argument('--checkpoints',default='checkpoints'); p.add_argument('--epochs',type=int,default=5); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--size',type=int,default=224); p.add_argument('--lr',type=float,default=.001); p.add_argument('--seed',type=int,default=42); p.add_argument('--cpu',action='store_true'); p.add_argument('--pretrained',action='store_true'); p.add_argument('--final-eval',action='store_true',help='Evaluate held-out sets only after locking configuration'); a=p.parse_args();
    if a.epochs<1 or a.batch_size<1 or a.size<32: p.error('epochs and batch-size must be positive; size >=32')
    main(a)
