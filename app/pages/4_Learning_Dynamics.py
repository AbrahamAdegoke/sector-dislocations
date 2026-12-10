"""Exploratory generalisation and learning diagnostics."""
import streamlit as st
from utils import *
page('Learning Dynamics','Notebook 08 · Exploratory diagnostics on an already observed test set; no replacement of the primary analysis','03 / GENERALISATION')
finding('No comparison establishes an improvement after Holm correction. Learning curves and the detectability analysis highlight limited out-of-sample generalisation and statistical power.')
power=load_series('learning_power.csv'); inf=load('learning_inference.csv',index_col=0)
c=st.columns(4)
if power is not None:
    c[0].metric('Test events',int(power['n_test']))
    c[1].metric('Detectable AUC · IID',f"{power['min_detectable_auc_iid']:.3f}")
    c[2].metric('Detectable AUC · adjusted',f"{power['min_detectable_auc_dependence']:.3f}")
if inf is not None: c[3].metric('Holm rejections',f"{int(inf.reject_holm.sum())} / {len(inf)}")
a,b,c,d=st.tabs(['Inference & power','Feature contributions','Training windows','Learning & stability'])
with a:
    if power is not None:
        vals=[power['observed_auc_rf_full'],power['min_detectable_auc_iid'],power['min_detectable_auc_dependence']]
        fig=ci_chart(['Observed RF AUC','Detectable · IID','Detectable · dependence'],[('AUC',vals,[np.nan]*3,[np.nan]*3,BLUE)],.5,'Observed discrimination versus approximate detectability','ROC-AUC')
        fig.data[0].marker.color=[ORANGE,GRAY,AQUA]; plot(fig)
        st.caption('Illustrative detectability: one-sided 5%, 80% power, null-variance approximation. The dependence adjustment uses the block/IID variance ratio of the frozen RF predictions. It is not an exact power calculation.')
        with st.expander('Power diagnostics'): table(power.to_frame('Value'))
    if inf is not None:
        plot(ci_chart(list(inf.index),[('AUC difference',inf.auc_difference,inf.ci_low,inf.ci_high,BLUE)],0,'Seven pre-specified comparisons · nominal 95% CI','Δ test AUC',height=510))
        table(inf[['auc_difference','ci_low','ci_high','p_value','p_holm','reject_holm']])
        st.caption('Paired quarterly bootstrap; p-values are approximate. The displayed intervals are not multiplicity-adjusted. Holm decisions apply only to this family of seven exploratory comparisons.')
    else: missing('learning_inference.csv')
with b:
    abl=load('learning_ablation_models.csv',index_col=0)
    if abl is not None:
        plot(model_ci(abl.drop(index='naive',errors='ignore'),'Exploratory ablation and oriented interactions'))
        table(abl.rename(index=MODEL_LABELS)[['val_auc','auc','auc_ci_low','auc_ci_high','brier','params']])
        st.warning('The oriented logit is exploratory. Its gain is not statistically significant after Holm correction and is substantially attenuated on relative returns. This does not establish a mechanical artefact.')
        ctrl=load('learning_a3_control.csv',index_col=0)
        if ctrl is not None:
            with st.expander('Control on relative returns (no market-model alpha)',expanded=True):
                table(ctrl.rename(index=MODEL_LABELS)[['auc','auc_ci_low','auc_ci_high','auc_difference','ci_low','ci_high']]
                      .rename(columns={'ci_low':'Δ lower 95% CI','ci_high':'Δ upper 95% CI'}))
with c:
    wy=load('learning_windows_by_year.csv')
    if wy is not None:
        model=st.radio('Model',['rf_full','logit_full'],format_func=MODEL_LABELS.get,horizontal=True,key='win')
        plot(line_chart(wy.year.astype(str),[(w.title(),wy[f'{model}_{w}'],col) for w,col in [('static',GRAY),('expanding',BLUE),('rolling',AQUA)]],f'Test AUC by year · {MODEL_LABELS[model]}',ytitle='ROC-AUC',ref=.5))
        if inf is not None:
            prefix='rf' if model=='rf_full' else 'logit'
            idx=[f'{prefix} expanding - static',f'{prefix} rolling - static']
            table(inf.loc[idx,['auc_difference','ci_low','ci_high','p_holm']])
        st.caption('Refit annually on matured outcomes only. Pooled AUC can depend on comparability of scores from different yearly fits. Annual estimates are descriptive.')
    else: missing('learning_windows_by_year.csv')
with d:
    curves=load('learning_curves.csv')
    if curves is not None:
        model=st.radio('Learning curve model',['rf_full','logit_full'],format_func=MODEL_LABELS.get,horizontal=True,key='lc')
        t=curves[curves.model==model].sort_values('n_train')
        plot(line_chart(t.n_train,[('Train',t.auc_train,GRAY),('Validation',t.auc_validation,BLUE),('Test',t.auc_test,ORANGE)],'AUC versus number of training events',xtitle='Most recent training events',ytitle='ROC-AUC',ref=.5))
        st.caption('History depth and market regimes change together with sample size. Training AUC is in-sample; validation and test are out-of-sample for these fits.')
        with st.expander('Learning curve values'): table(t,hide_index=True)
    cv=load('learning_cv_stability.csv')
    if cv is not None:
        section('Hyperparameter stability')
        with st.expander('All temporal cross-validation settings',expanded=True): table(cv,hide_index=True)
        st.caption('Five chronological folds, diagnostic only. Hyperparameters of the primary model remain frozen.')
footer()
