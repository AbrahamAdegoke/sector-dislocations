"""Research landing page: aggregate results only."""
import streamlit as st
import numpy as np
from utils import load, load_series, model_ci, page, plot, finding, section, table, footer

page('Predicting reversal in U.S. equity sector dislocations',
     'HEC Lausanne · Advanced Data Analytics 2026 | U.S. equity research · 1991–2026')
finding('Can information available on the event date distinguish reversals from persistence, out of sample?', 'Research question')
split=load('dataset_split.csv',index_col=0)
m=load('test_metrics.csv',index_col=0)
power=load_series('learning_power.csv')
inf=load('learning_inference.csv',index_col=0)
bt=load('backtest_results.csv')
risk=load('diagnostics_d2_metrics.csv')
risk_coef=load('diagnostics_d2_coefficients.csv',index_col=0)
risk_inf=load('diagnostics_d2_inference.csv',index_col=0)
c=st.columns(4)
c[0].metric('Equity sectors',9)
c[1].metric('Eligible events',f"{int(split['n'].sum()):,}" if split is not None else '—')
c[2].metric('Test events',f"{int(split.loc['test','n']):,}" if split is not None else '—')
c[3].metric('Holding horizon','20 sessions')
section('No robust directional predictability established','PRIMARY RESEARCH RESULT')
st.write('The study does not establish reliable out-of-sample predictability or profitable reversal trading under the primary specification. Weak effects cannot be ruled out; the exploratory extensions do not replace the primary analysis.')
left,right=st.columns([2,1])
with left:
    if m is not None:
        c=st.columns(3)
        for col,i,label in zip(c,['naive','logit_full','rf_full'],['Naive AUC','Full logit AUC','Random forest AUC']):
            col.metric(label,f"{m.loc[i,'auc']:.3f}")
        plot(model_ci(m.loc[['logit_size','logit_no_shape','logit_full','rf_full']], 'Primary test performance · nominal 95% CI'))
    else: st.info('Primary result file unavailable.')
with right:
    section('Evidence in context')
    if power is not None: st.metric('Approx. detectable AUC',f"{power['min_detectable_auc_dependence']:.3f}",help='One-sided 5%, 80% power; approximate dependence adjustment.')
    if inf is not None: st.metric('Holm rejections · learning dynamics',f"{int(inf['reject_holm'].sum())} / {len(inf)}")
    if bt is not None:
        d=bt[(bt.hedge=='beta')&(bt.cost_bps==5)&(bt.rule=='filtered')]
        if len(d): st.metric('Filtered annualised return',f"{d.ann_return.iloc[0]:.2%}",help='Index backtest, beta hedge, 5 bp per side.')
    st.caption('AUC 0.5 is the no-discrimination reference. Confidence intervals are nominal.')
section('Beyond direction: future volatility','EXPLORATORY EXTENSION')
if risk is not None and risk_coef is not None and risk_inf is not None:
    mse=risk.set_index(['sample','model'])['rmse']**2
    c=st.columns(4)
    c[0].metric('HAR vs persistence',f"{1-mse[('all test days','M1')]/mse[('all test days','M0')]:.1%}",help='Reduction of test MSE on log volatility, all test days.')
    c[1].metric('Volatility association',f"{np.expm1(risk_coef.loc['d','M2']):+.2%}",help='Conditional in-sample association of dislocation dates with the volatility forecast; not a causal effect.')
    c[2].metric('Incremental OOS R² · events',f"{risk.loc[(risk['sample']=='test event dates')&(risk['model']=='M2'),'r2_oos_M2_vs_M1'].iloc[0]:.1%}")
    c[3].metric('Holm p · events',f"{risk_inf.loc['M2 vs M1, test event dates','p_holm']:.3f}")
    st.caption('Conventional risk indicators clearly improve volatility forecasts; the incremental out-of-sample value of dislocations is not statistically established.')
section('Explore the research','THREE RESEARCH AXES')
links=[('01 · Predictability',[('pages/1_Dislocations_and_Event_Study.py','Dislocations & Event Study','Signal definition, horizons and sample construction.'),('pages/2_Predictive_Models.py','Predictive Models','Validation selection, test performance and interpretation.')]),('02 · Economic value',[('pages/3_Economic_Value_and_Robustness.py','Economic Value & Robustness','Trading results, costs and sensitivity checks.')]),('03 · Generalisation & risk',[('pages/4_Learning_Dynamics.py','Learning Dynamics','Power, interactions and temporal learning.'),('pages/5_Market_Regimes.py','Market Regimes','Unsupervised market states and conditional performance.'),('pages/6_Risk_and_Volatility.py','Risk & Volatility','Reversal amplitudes and future volatility.')])]
for col,(title,items) in zip(st.columns(3),links):
    with col:
        with st.container(border=True):
            st.markdown(f'**{title}**')
            for path,label,desc in items:
                st.page_link(path,label=label)
                st.caption(desc)
with st.expander('Sample design and data provenance'):
    if split is not None: table(split)
    st.write('Chronological split with purged outcome windows. Training through 2014, validation 2015–2019, test 2020–2026. The interface reads precomputed aggregate result files and existing figures only. Licensed data and event-level files are not served by the app.')
footer()