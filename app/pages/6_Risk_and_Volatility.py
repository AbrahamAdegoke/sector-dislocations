"""Economic diagnostics: reversal amplitudes and future volatility."""
import streamlit as st
from utils import *
page('Risk & Volatility','Beyond direction: amplitudes of reversals and information about future volatility','03 / GENERALISATION & RISK')
d1=load_series('diagnostics_d1_distribution.csv'); met=load('diagnostics_d2_metrics.csv')
inf=load('diagnostics_d2_inference.csv',index_col=0); coef=load('diagnostics_d2_coefficients.csv',index_col=0)
if d1 is None or met is None or inf is None or coef is None: missing('diagnostics_*.csv'); st.stop()
finding('Conventional volatility indicators clearly improve risk forecasts. Dislocations show a small positive in-sample association with future abnormal volatility, but their out-of-sample gain is not statistically established.')
mse=met.set_index(['sample','model'])['rmse']**2; g=coef.loc['d']
c=st.columns(4)
c[0].metric('Volatility association',f"{np.expm1(g['M2']):+.2%}",help=f"Conditional in-sample association, not a causal effect. Relative change of the exponentiated volatility forecast, 100(e^γ − 1), not percentage points. 95% CI [{np.expm1(g['ci_low']):+.2%}; {np.expm1(g['ci_high']):+.2%}]")
c[1].metric('HAR vs persistence',f"{1-mse[('all test days','M1')]/mse[('all test days','M0')]:.1%}",help='Reduction of test MSE on log volatility, all test days')
c[2].metric('Incremental OOS R² · events',f"{met.loc[met['sample']=='test event dates','r2_oos_M2_vs_M1'].iloc[0]:.1%}")
c[3].metric('Holm p · events',f"{inf.loc['M2 vs M1, test event dates','p_holm']:.3f}")
a,b,m=st.tabs(['Reversal amplitudes','Volatility forecasts','Method'])
with a:
    section('Frequency versus amplitude','Training events, 20-day horizon')
    k=st.columns(4)
    k[0].metric('Reversal share',f"{d1['reversal_share']:.1%}"); k[1].metric('Mean if reversal',f"{d1['mean_if_reversal_bp']:+.0f} bp")
    k[2].metric('Mean if persistence',f"{d1['mean_if_persistence_bp']:+.0f} bp"); k[3].metric('Mean oriented return',f"{d1['mean_bp']:+.1f} bp")
    plot(bar_chart(['Reversals','Persistence','Net mean'],[('Contribution',[d1['decomposition_reversal_bp'],d1['decomposition_persistence_bp'],d1['mean_bp']],BLUE)],
                   'E[R] = p·E[R | R > 0] + (1 − p)·E[R | R ≤ 0]',ytitle='Basis points',fmt='.1f'))
    q=pd.DataFrame({'Statistic':['5%','25%','Median','75%','95%','Std. deviation'],
                    'Basis points':[d1[x] for x in ['q05_bp','q25_bp','q50_bp','q75_bp','q95_bp','std_bp']]})
    table(q,digits=1,hide_index=True)
    show_figure('diagnostics_reversal_distribution.png','Distribution of the oriented abnormal return over t+2 … t+21 (training events)')
    st.caption(f"Descriptive, on the {int(d1['n'])} training events. Amplitudes are comparable; the negative mean comes from a reversal share below one half, without a confidence interval.")
with b:
    section('Out-of-sample volatility forecasts','Test period 2020–2026')
    names={'M0':'Persistence (M0)','M1':'HAR-type (M1)','M2':'HAR + dislocation (M2)'}
    series=[(lab,met[met['sample']==s].set_index('model').reindex(list(names))['rmse'],co) for s,lab,co in [('all test days','All test days',GRAY),('test event dates','Test event dates',ORANGE)]]
    plot(bar_chart(list(names.values()),series,'RMSE on log volatility · lower is better',ytitle='RMSE',fmt='.4f'))
    errors=met.assign(r2_oos_M2_vs_M1=met['r2_oos_M2_vs_M1'].where(met['model']=='M2'),model=met['model'].map(names)).rename(columns={'sample':'Sample','model':'Model','n':'Days','rmse':'RMSE','mae':'MAE','r2_oos_M2_vs_M1':'Incremental R² (M2 vs M1)'})
    table(errors,digits=4,hide_index=True)
    section('Paired tests on test MSE differences')
    plot(ci_chart(list(inf.index),[('ΔMSE × 1000',1e3*inf['mse_difference'],1e3*inf['ci_low'],1e3*inf['ci_high'],BLUE)],0,
                  'Test MSE differences · 95% bootstrap CI','ΔMSE on log volatility (× 10⁻³)'))
    table(inf.rename_axis('Comparison').rename(columns={'mse_difference':'MSE difference'}),digits=6)
    st.caption('Positive difference: the first named model has the lower MSE. Quarterly block bootstrap with all sectors of a quarter resampled together, 10,000 draws, Holm correction over three comparisons. The bootstrap measures the uncertainty of the fitted models on the test period, not a general structural test.')
    with st.expander('Coefficients (fit on train + validation, sector effects not shown)'):
        table(coef,digits=4)
with m:
    st.write('Target: log realised volatility of abnormal returns over t+2 … t+21, the same window as the reversal target. '
             'M0 uses the past 20-day volatility. M1 is a HAR-type regression on past volatility over 1, 5, 20 and 252 days, the VIX lagged one day and sector fixed effects. '
             'M2 adds an indicator equal to one on dislocation dates. Models are fitted on 1991–2019 and evaluated once on 2020–2026.')
    st.caption('Exploratory analysis on an already observed test set. Overlapping 20-day targets: no iid inference is reported. Associations are not causal effects.')
footer()