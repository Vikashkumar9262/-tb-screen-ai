"""Local TB-Screen AI experiment dashboard; reads existing research outputs."""
import base64
import json
import os
from pathlib import Path
import httpx
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'results'
FINAL = RESULTS/'final_evaluation'
ANALYSIS = RESULTS/'research_analysis'
API = os.getenv('TB_API_URL', 'http://127.0.0.1:8000').rstrip('/')

st.set_page_config(page_title='TB-Screen AI', page_icon='🔬', layout='wide')
st.title('TB-Screen AI | Research workbench')
st.warning('Retrospective research only. Not clinically validated. Do not use for patient screening, diagnosis or treatment. Use public research images only.')


def read_json(path):
    if path.is_file():
        return json.loads(path.read_text(encoding='utf-8'))
    st.info(f'Missing artifact: {path.relative_to(ROOT)}')
    return None


def read_csv(path):
    if path.is_file():
        return pd.read_csv(path)
    st.info(f'Missing artifact: {path.relative_to(ROOT)}')
    return None


def show_image(path):
    if path.is_file(): st.image(str(path))
    else: st.info(f'Missing plot: {path.name}')


def metrics(m):
    cols = st.columns(4)
    for c,k,title in zip(cols,['accuracy','recall','specificity','roc_auc'],['Accuracy','Sensitivity','Specificity','ROC-AUC']):
        c.metric(title, f'{m[k]:.2%}' if k!='roc_auc' else f'{m[k]:.4f}')
    st.caption(f"F1: {m['f1']:.4f} | n={m['n']} | threshold={m['threshold']:.9g}")
    for k in ['sensitivity_ci95','specificity_ci95']:
        if k in m:
            lo,hi=m[k]; st.caption(f'{k}: {lo:.2%} – {hi:.2%}')
    fig,ax=plt.subplots(figsize=(4,3))
    matrix=[[m['tn'],m['fp']],[m['fn'],m['tp']]]
    ax.imshow(matrix,cmap='Blues'); ax.set(xticks=[0,1],yticks=[0,1],xlabel='Predicted dataset label',ylabel='Actual dataset label')
    for i in range(2):
        for j in range(2): ax.text(j,i,int(matrix[i][j]),ha='center',va='center',color='white' if matrix[i][j]>max(map(max,matrix))/2 else 'black')
    st.pyplot(fig); plt.close(fig)


page=st.sidebar.radio('Research modules',['Overview','Dataset explorer','Model comparison','Training history','Threshold analysis','External validation','Domain shift','Error analysis','Grad-CAM gallery','Research inference','Model card'])
if page=='Overview':
    lock=read_json(FINAL/'experiment_lock.json')
    audit=read_json(ROOT/'data/metadata/audit.json')
    if audit:
        a,b=st.columns(2); a.metric('Accepted images',audit['accepted']); b.metric('Rejected images',len(audit['issues']))
    if lock:
        st.write('Frozen primary model:',lock['primary_model']); st.write('Selection rule:',lock['selection_rule'])
        report=read_json(FINAL/lock['primary_model']/'metrics.json')
        if report:
            a,b=st.columns(2)
            for col,split,title in [(a,'test','Shenzhen internal test'),(b,'external','Montgomery external test')]:
                col.subheader(title); col.metric('ROC-AUC',f"{report[split]['roc_auc']:.4f}"); col.metric('Sensitivity',f"{report[split]['recall']:.2%}")
            st.info('External generalization is limited; the experimental sensitivity target was not maintained.')
elif page=='Dataset explorer':
    audit=read_json(ROOT/'data/metadata/audit.json')
    if audit: st.json(audit)
    df=read_csv(ROOT/'data/metadata/manifest.csv')
    if df is not None:
        counts=pd.crosstab(df.split,df.label).rename(columns={0:'Normal',1:'TB-associated'})
        st.dataframe(counts); st.bar_chart(counts); st.dataframe(df[['width','height']].describe())
elif page=='Model comparison':
    df=read_csv(FINAL/'comparison.csv')
    if df is not None:
        st.dataframe(df[['model','split','accuracy','recall','specificity','f1','roc_auc','fp','fn']])
        st.bar_chart(df.pivot(index='model',columns='split',values='roc_auc'))
        st.bar_chart(df.pivot(index='model',columns='split',values='recall'))
elif page=='Training history':
    model=st.selectbox('Model',['cnn','resnet18'])
    df=read_csv(RESULTS/model/'history.csv')
    if df is not None:
        st.line_chart(df.set_index('epoch')[['train_loss']]); st.line_chart(df.set_index('epoch')[['val_roc_auc','val_f1']]); st.dataframe(df)
elif page=='Threshold analysis':
    model=st.selectbox('Model',['hog','cnn','resnet18']); folder=RESULTS/model/'threshold_analysis'
    report=read_json(folder/'threshold_report.json')
    if report:
        st.caption('Validation-only selection; no threshold changes here.')
        st.dataframe(pd.DataFrame({k:report[k] for k in ['default_threshold','max_f1','youden_j','screening']}).T)
    show_image(folder/'threshold_analysis.png'); show_image(folder/'score_distribution.png')
elif page=='External validation':
    model=st.selectbox('Model',['resnet18','cnn','hog']); report=read_json(FINAL/model/'metrics.json')
    if report:
        for split in ['test','external']:
            st.subheader(split); metrics(report[split])
    if model=='resnet18': show_image(ANALYSIS/'roc_comparison.png')
elif page=='Domain shift':
    st.caption('Descriptive post-evaluation analysis; normalized intensities are not raw exposure.')
    df=read_csv(ANALYSIS/'image_shift_summary_flat.csv')
    if df is not None: st.dataframe(df)
    modes=read_csv(ANALYSIS/'image_modes.csv')
    if modes is not None: st.dataframe(modes)
    show_image(ANALYSIS/'image_shift.png'); show_image(ANALYSIS/'score_distribution.png')
elif page=='Error analysis':
    counts=read_csv(ANALYSIS/'error_counts.csv')
    if counts is not None: st.dataframe(counts)
    df=read_csv(ANALYSIS/'errors.csv')
    if df is not None:
        split=st.selectbox('Split',['test','external']); outcome=st.selectbox('Outcome',['FN','FP'])
        subset=df[(df.split==split)&(df.outcome==outcome)]; st.dataframe(subset)
        st.download_button('Download selected errors',subset.to_csv(index=False),'errors.csv')
elif page=='Grad-CAM gallery':
    st.caption('Positive-logit attribution; heatmaps are not verified disease localization.')
    folder=ANALYSIS/'gradcam'; df=read_csv(folder/'index.csv')
    if df is not None:
        split=st.selectbox('Split',['test','external']); outcome=st.selectbox('Outcome',['FN','FP','TN','TP'])
        subset=df[(df.split==split)&(df.outcome==outcome)]
        for row in subset.itertuples():
            st.write(f'{row.case_id} | score {row.score:.4f}'); show_image(folder/Path(row.file).name)
elif page=='Research inference':
    st.caption('Use only de-identified public research images. Scores are not calibrated disease probabilities. External sensitivity was 63.79%.')
    acknowledged=st.checkbox('I will use only public research images, not patient data or clinical decisions.')
    uploaded=st.file_uploader('Research PNG/JPEG',type=['png','jpg','jpeg']); explain=st.checkbox('Generate positive-logit Grad-CAM',value=True)
    if st.button('Run frozen research model',disabled=not acknowledged or uploaded is None):
        try:
            raw=uploaded.getvalue()
            if len(raw)>32*1024*1024: raise ValueError('Image exceeds 32 MiB')
            with st.spinner('Running local research inference...'):
                response=httpx.post(f'{API}/research-score',params={'explain':str(explain).lower()},files={'file':(uploaded.name,raw,'application/octet-stream')},timeout=120)
            if response.is_success:
                result=response.json(); st.metric('Dataset-label 1 score',f"{result['dataset_label_1_score']:.6f}")
                st.write('Frozen threshold:',result['threshold']); st.write('Predicted dataset label:',result['predicted_dataset_label'])
                if 'gradcam_png_base64' in result: st.image(base64.b64decode(result['gradcam_png_base64']),caption=result['gradcam_notice'])
                st.warning(result['notice'])
            else: st.error(response.json().get('detail','API request failed'))
        except (httpx.HTTPError, ValueError) as exc: st.error(f'Research API request failed: {exc}')
elif page=='Model card':
    p=ROOT/'reports/model_card.md'
    if p.is_file(): st.markdown(p.read_text(encoding='utf-8'))
    else: st.info('Model card not found.')
