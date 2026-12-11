import numpy as np
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score)

def evaluate(y, scores, threshold=.5):
    y=np.asarray(y); scores=np.asarray(scores); pred=(scores>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(threshold=float(threshold),n=int(len(y)),accuracy=float(accuracy_score(y,pred)),precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),specificity=float(tn/(tn+fp)) if tn+fp else None,f1=float(f1_score(y,pred,zero_division=0)),roc_auc=float(roc_auc_score(y,scores)) if len(set(y))==2 else None,average_precision=float(average_precision_score(y,scores)) if len(set(y))==2 else None,tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
