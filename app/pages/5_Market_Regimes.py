"""Unsupervised market states, estimated on training days only."""
import streamlit as st
from utils import *
import plotly.graph_objects as go
page('Market Regimes','Notebook 09 · PCA and K-means fitted on 1991–2014 market data; frozen thereafter','03 / GENERALISATION')
profile=load('regimes_profile.csv',index_col=0)
if profile is None: missing('regimes_profile.csv'); st.stop()
profile=profile.sort_index(); K=len(profile); names=[f'{i} · {n}' for i,n in enumerate(regime_names(K))]
pca=load('regimes_pca.csv',index_col=0); sil=load('regimes_silhouette.csv'); base=load_series('regimes_baseline.csv')
rev=load('regimes_reversal.csv'); auc=load('regimes_auc_test.csv')
finding('Regime-conditioned reversal rates differ descriptively, but estimates are uncertain. The regime-only baseline does not establish reliable predictive value.')
c=st.columns(4); c[0].metric('Market regimes',K)
if pca is not None:
    ev=pca.loc['explained_variance_ratio']; c[1].metric('Components retained',len(ev)); c[2].metric('Variance explained',f'{ev.sum():.1%}')
if base is not None: c[3].metric('Regime-only test AUC',f"{base['auc_regime']:.3f}")
a,b,c,d=st.tabs(['Regime profiles','Clustering methodology','Reversals & AUC','Regime-only baseline'])
with a:
    section('What distinguishes the regimes?')
    for col,(i,r) in zip(st.columns(K),profile.iterrows()):
        with col:
            with st.container(border=True):
                st.markdown(f'**{names[int(i)]}**')
                st.metric('Mean VIX',f"{r['vix']:.1f}")
                st.write(f"20-day market return: {r['mkt_ret_20d']:+.1%}")
                st.write(f"Annualised volatility: {r['mkt_vol_20d']:.1%}")
                st.write(f"Above 200-day MA: {r['mkt_above_ma200']:.1%} of days")
    periods=['train','val','test']; colors=[GRAY,BLUE,ORANGE]
    plot(bar_chart(names,[(p,100*profile[f'share_days_{p}'],co) for p,co in zip(periods,colors)],'Share of trading days per regime',ytitle='% of days',fmt='.1f'))
    plot(bar_chart(names,[(p,profile[f'events_per_100_sessions_{p}'],co) for p,co in zip(periods,colors)],'Eligible events per 100 trading days',ytitle='Events per 100 days',fmt='.1f'))
    with st.expander('All nine market variables — training means'):
        variables=[x for x in profile.columns if not x.startswith(('share_days_','events_'))]
        table(profile[variables].set_axis(names))
    show_figure('regimes_timeline.png','Daily regime assignment; dashed lines denote train and validation boundaries')
with b:
    st.write('Standardisation, PCA without whitening and K-means are fitted only on training days. Keep the smallest number of components reaching 80% of variance; choose K by training silhouette (2–4). Assign later days to frozen centres.')
    if sil is not None:
        fig=bar_chart([f'K = {k}' for k in sil.K],[('Silhouette',sil.silhouette,BLUE)],'Training silhouette · candidate cluster counts',ytitle='Silhouette score')
        fig.data[0].marker.color=[AQUA if k==K else GRAY for k in sil.K]; plot(fig)
    if pca is not None:
        l=pca.drop(index='explained_variance_ratio'); ev=pca.loc['explained_variance_ratio']
        fig=go.Figure(go.Heatmap(z=l.values,x=[f'{k} ({v:.0%})' for k,v in ev.items()],y=[FEATURE_LABELS.get(i,i) for i in l.index],zmin=-1,zmax=1,zmid=0,colorscale=[[0,ORANGE],[.5,'#F2F5F9'],[1,BLUE]],text=l.round(2).values,texttemplate='%{text}',colorbar=dict(title='Loading'),hovertemplate='%{y} / %{x}: %{z:.3f}<extra></extra>'))
        fig.update_yaxes(autorange='reversed'); plot(style(fig,'PCA component directions · explained variance in brackets',470))
    st.caption('Silhouette measures geometric separation, not predictive validity. These are statistical groups, not identified structural economic regimes.')
with c:
    if rev is not None:
        series=[]
        for sample,co in [('train+val',BLUE),('test',ORANGE)]:
            r=rev[rev['sample']==sample].set_index('regime').reindex(range(K))
            series.append((sample,r.reversal_share,r.ci_low,r.ci_high,co))
        plot(ci_chart(names,series,.5,'Reversal frequency · nominal 95% CI','Reversal share',percent=True))
        table(rev,hide_index=True)
    if auc is not None:
        u=auc.set_index('regime').reindex(range(K))
        plot(ci_chart(names,[('Full logit',u.auc_logit_full,u.auc_logit_full_ci_low,u.auc_logit_full_ci_high,BLUE),('Random forest',u.auc_rf_full,u.auc_rf_full_ci_low,u.auc_rf_full_ci_high,ORANGE)],.5,'Predictive performance by regime · test','ROC-AUC'))
        table(auc,hide_index=True)
        st.caption('Detectability uses an IID null-variance approximation and actual class counts. A value of 1 means the target power is not attainable under that approximation. Subgroup intervals are descriptive, not formal tests of differences.')
    st.caption('Regime-specific bootstrap CIs are computed only for groups of at least 30 events; AUC additionally requires both classes.')
with d:
    if base is not None:
        naive=base.get('auc_naive',np.nan)
        m=load('test_metrics.csv',index_col=0)
        ids=['Naive baseline','Regime-only baseline']; v=[naive,base['auc_regime']]; lo=[np.nan,base['auc_ci_low']]; hi=[np.nan,base['auc_ci_high']]
        if m is not None:
            for model in ['logit_full','rf_full']:
                ids.append(MODEL_LABELS[model]); v.append(m.loc[model,'auc']); lo.append(m.loc[model,'auc_ci_low']); hi.append(m.loc[model,'auc_ci_high'])
        fig=ci_chart(ids,[('Test AUC',v,lo,hi,AQUA)],.5,'Regime-only benchmark versus primary models','ROC-AUC'); fig.data[0].marker.color=[GRAY,AQUA,BLUE,ORANGE][:len(ids)]; plot(fig)
        c1,c2=st.columns(2); c1.metric('Brier · regime-only',f"{base['brier_regime']:.4f}"); c2.metric('Brier · naive',f"{base['brier_naive']:.4f}")
        st.write('The regime baseline assigns each event its regime’s reversal frequency estimated on train + validation. It is fixed on test; missing historical regimes use the global historical rate.')
        st.caption('Comparisons with the primary models are descriptive. Similar point estimates do not establish equivalence.')
    else: missing('regimes_baseline.csv')
footer()
