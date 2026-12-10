"""Event definition and training-only event study."""
import streamlit as st
from utils import *
page('Dislocations & Event Study','Notebooks 02–04 · Signal construction, average reaction and sample design','01 / PREDICTABILITY')
finding('No candidate horizon met the pre-specified positive-reversal confidence-bound rule; the default 20-session horizon was retained.')
a,b,c=st.tabs(['Signal construction','Event study','Sample & diagnostics'])
with a:
    section('From sector return to a reversal event')
    for col,head,body in zip(st.columns(4),['01 · Residual','02 · Dislocation','03 · Event','04 · Outcome'],['Rolling alpha/beta estimated using 252 prior trading days.','20-day cumulative abnormal return, standardised against its previous 252 values.','First |Z| > 1.5 crossing; 20-session cooldown per sector.','Opposite sign of Z over t+2 to t+21; entry at close t+1.']):
        with col:
            with st.container(border=True):
                st.markdown(f'**{head}**'); st.write(body)
    counts=load('event_counts.csv')
    if counts is not None:
        d=counts[counts['sector'].str.upper()!='TOTAL']
        opts=[x for x in d.columns if x!='sector']
        threshold=st.selectbox('Dislocation threshold',opts)
        plot(bar_chart(d.sector.str.title(),[(f'|Z| > {threshold}',d[threshold],BLUE)],'Detected events by sector',xtitle='Events',horizontal=True,height=460,fmt='.0f'))
        with st.expander('Counts at all thresholds'): table(counts,hide_index=True)
    else: missing('event_counts.csv')
    with st.expander('Rolling market exposure'): show_figure('rolling_beta.png','Rolling 252-day betas of the nine sectors')
with b:
    h=load('event_study_by_horizon.csv')
    if h is not None:
        plot(ci_chart([f'{x} sessions' for x in h.horizon],[('Mean reversal (bp)',h.mean_rev_bp,h.ci_low_bp,h.ci_high_bp,BLUE)],0,'Training event study · directional reversal','Basis points'))
        table(h,hide_index=True)
    else: missing('event_study_by_horizon.csv')
    show_figure('event_study_train.png','Average directional cumulative abnormal return after dislocations (training only)')
    st.caption('The horizon comparison uses events with outcomes available at every candidate horizon. The final 20-session dataset has a different eligibility window.')
    for name,title in [('event_study_by_direction.csv','By dislocation direction'),('event_study_by_size.csv','By dislocation magnitude'),('event_study_regression.csv','Regression on absolute Z-score')]:
        with st.expander(title):
            d=load(name); table(d,hide_index=True) if d is not None else missing(name)
with c:
    d=load('dataset_split.csv')
    if d is not None:
        plot(bar_chart(d['split'],[('Eligible events',d.n,BLUE)],'Chronological sample split',ytitle='Events',fmt='.0f'))
        table(d,hide_index=True)
    else: missing('dataset_split.csv')
    st.write('Outcome windows crossing train/validation boundaries are purged; incomplete terminal outcomes are excluded. Counts before purging and final eligible-event counts are not interchangeable.')
footer()
