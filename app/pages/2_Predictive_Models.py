"""Frozen primary predictions — validation selection, test evaluation."""
import streamlit as st
from utils import *
page('Predictive Models','Notebook 05 · Hyperparameters selected on 2015–2019; frozen models evaluated on 2020–2026','01 / PREDICTABILITY')
metrics=load('test_metrics.csv',index_col=0)
if metrics is None:
    missing('test_metrics.csv'); st.stop()
finding('The primary random forest has a higher observed AUC than the full logit, but its nominal confidence interval includes 0.5. Its paired advantage is not robust across specifications.')
c=st.columns(3)
for col,m in zip(c,['naive','logit_full','rf_full']): col.metric(MODEL_LABELS[m],f"{metrics.loc[m,'auc']:.3f}",help='Test ROC-AUC')
a,b,c,d=st.tabs(['Performance','Model selection','Interpretability','Stability & calibration'])
with a:
    ids=['logit_size','logit_no_shape','logit_full','rf_full']
    plot(model_ci(metrics.loc[ids]))
    table(metrics.rename(index=MODEL_LABELS)[['auc','auc_ci_low','auc_ci_high','balanced_acc','brier','precision','recall']])
    st.caption('AUC measures ranking, not the proportion correctly classified. Brier score measures probability error; lower is better.')
    diffs=load('test_auc_differences.csv',index_col=0)
    if diffs is not None:
        plot(ci_chart(list(diffs.index),[('AUC difference',diffs.auc_difference,diffs.ci_low,diffs.ci_high,BLUE)],0,'Incremental information · paired differences','Δ test AUC'))
        st.caption('Nominal 95% intervals, no multiplicity correction. Comparisons are conditional on the model specifications; they do not isolate causal effects.')
        with st.expander('Paired differences — exact values'): table(diffs)
with b:
    chosen=load('chosen_settings.csv',index_col=0)
    if chosen is not None:
        plot(bar_chart([MODEL_LABELS.get(i,i) for i in chosen.index],[('Validation AUC',chosen.val_auc,BLUE)],'Selection on validation only',xtitle='Validation ROC-AUC',horizontal=True))
        table(chosen.rename(index=MODEL_LABELS))
    else: missing('chosen_settings.csv')
    st.caption('The primary specification is selected by validation AUC. Classification thresholds maximise validation balanced accuracy; models are then refitted on train + validation.')
    with st.expander('Full hyperparameter grid'):
        sel=load('model_selection_validation.csv'); table(sel,hide_index=True) if sel is not None else missing('model_selection_validation.csv')
with c:
    imp=load('rf_permutation_importance.csv',index_col=0)
    if imp is not None:
        plot(bar_chart([FEATURE_LABELS.get(i,i) for i in imp.index],[('Drop in AUC',imp['mean'],ORANGE)],'Random forest · permutation importance (validation)',xtitle='Drop in validation AUC',horizontal=True,height=540))
    else: missing('rf_permutation_importance.csv')
    coef=load('logit_full_coefficients.csv',index_col=0)
    if coef is not None:
        plot(bar_chart([FEATURE_LABELS.get(i,i) for i in coef.index],[('Coefficient',coef.iloc[:,0],BLUE)],'Full logit · standardised coefficients',xtitle='Coefficient',horizontal=True,height=540))
    else: missing('logit_full_coefficients.csv')
    st.caption('Associations and model sensitivity, not causal effects.')
    show_figure('rf_partial_dependence.png','Random forest partial dependence: shock and VIX')
with d:
    view=st.radio('Breakdown',['By year','By sector'],horizontal=True)
    by=load('test_by_year.csv' if view=='By year' else 'test_by_sector.csv')
    if by is not None:
        series=[(MODEL_LABELS[m],by[f'auc_{m}'],MODEL_COLORS[m]) for m in ['logit_full','rf_full']]
        if view=='By year': plot(line_chart(by.year.astype(str),series,'Test AUC by year',ytitle='ROC-AUC',ref=.5))
        else:
            plot(ci_chart(list(by.sector.str.title()),[(n,v,[np.nan]*len(v),[np.nan]*len(v),c) for n,v,c in series],.5,'Test AUC by sector','ROC-AUC',height=540))
        with st.expander('Sample counts and exact values'): table(by,hide_index=True)
    else: missing(view)
    st.caption('Subgroup AUCs are noisy and descriptive. Do not select sectors or years on these results.')
    with st.columns(2)[0]: show_figure('calibration_test.png','Calibration on the test set')
footer()
