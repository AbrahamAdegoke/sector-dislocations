"""Presentation-only helpers. No model fits, market downloads or event-level inputs.
Written with the help of AI tools (Claude, ChatGPT), as declared in the report.
"""
from pathlib import Path
from html import escape
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / 'results', ROOT / 'figures'
BLUE, ORANGE, AQUA, GRAY = '#2563B9', '#B65B27', '#087E83', '#748399'
TEXT, MUTED, GRID, SURFACE = '#15253B', '#52647C', '#E3E9F1', '#FFFFFF'
NAVY = '#10253D'
MODEL_LABELS = {'naive':'Naive baseline','logit_size':'Logit · size only','logit_no_shape':'Logit · no shape',
 'logit_full':'Logit · full','rf_full':'Random forest','rf_no_shape':'Random forest · no shape',
 'logit_oriented':'Logit · oriented (exploratory)'}
MODEL_COLORS = {'naive':GRAY,'logit_size':'#8DAED9','logit_no_shape':'#5B8CCC','logit_full':BLUE,
                'rf_full':ORANGE,'rf_no_shape':'#D7A17B','logit_oriented':AQUA}
FEATURE_LABELS = {'z':'Signed Z-score','abs_z':'Absolute Z-score','shock':'Shock concentration',
 'sector_vol_20d':'Sector volatility (20d)','beta':'Market beta','rel_mom_12_1':'Relative momentum (12–1m)',
 'mkt_ret_20d':'Market return (20d)','mkt_vol_20d':'Market volatility (20d)',
 'mkt_above_ma200':'Above 200-day MA','vix':'VIX','vix_chg_20d':'VIX change (20d)',
 'dispersion_20d':'Sector dispersion (20d)','dgs2':'US 2-year yield','slope':'10Y–2Y yield slope',
 'slope_chg_20d':'Yield slope change (20d)'}
COL_LABELS = {'n':'Events','n_test':'Test events','n_blocks':'Quarterly blocks','auc':'ROC-AUC','val_auc':'Validation AUC',
 'auc_ci_low':'Lower 95% CI','auc_ci_high':'Upper 95% CI','ci_low':'Lower 95% CI','ci_high':'Upper 95% CI',
 'auc_difference':'Δ AUC','p_value':'Raw p','p_holm':'Holm p','reject_holm':'Reject after Holm',
 'balanced_acc':'Balanced accuracy','brier':'Brier score','precision':'Precision','recall':'Recall',
 'ann_return':'Annualised return','ann_vol':'Annualised volatility','cagr':'CAGR','sharpe':'Sharpe ratio',
 'max_drawdown':'Maximum drawdown','total_return':'Total return','n_trades':'Trades','hit_rate':'Hit rate',
 'mean_trade_bp':'Mean trade (bp)','active_day_share':'Active days','mean_slot_allocation':'Mean slot allocation',
 'cost_bps':'Cost / side (bp)','reversal_share':'Reversal share','reversals':'Reversals','non_reversals':'Non-reversals',
 'min_detectable_auc_iid':'Approx. detectable AUC (IID)','times_selected':'Folds selected','chosen_in_05':'Chosen in NB05',
 'auc_rf_full':'RF AUC','auc_logit_full':'Logit AUC','mean_rev_bp':'Mean reversal (bp)', 'ci_low_bp':'Lower CI (bp)',
 'ci_high_bp':'Upper CI (bp)','t_stat_iid':'IID t-statistic','share_reversal':'Reversal share', 'params':'Parameters'}
PCT = {'ann_return','ann_vol','cagr','max_drawdown','total_return','hit_rate','active_day_share',
       'mean_slot_allocation','reversal_share','share_reversal','mkt_ret_20d','mkt_vol_20d','mkt_above_ma200','dispersion_20d'}
CSS = '''<style>
.block-container{max-width:1500px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#EFF3F8;border-right:1px solid #DDE5EE}
[data-testid="stSidebarNav"] a{border-radius:8px}
[data-testid="stSidebarNav"] a[aria-current="page"]{background:#DDE8F5}
[data-testid="stMetric"]{background:#fff;border:1px solid #DCE5EF;border-radius:12px;padding:16px 17px;min-height:105px;box-shadow:0 2px 8px #15253b08}
[data-testid="stMetricValue"]{font-variant-numeric:tabular-nums;font-weight:650;letter-spacing:-.035em}
[data-testid="stMetricLabel"]{color:#52647C}
[data-testid="stDataFrame"]{border-radius:9px;overflow:hidden}
.stTabs [data-baseweb="tab-list"]{gap:12px;border-bottom:1px solid #DCE5EF;flex-wrap:wrap}
.stTabs [data-baseweb="tab"]{font-weight:600;padding:10px 8px}
.stTabs [aria-selected="true"]{color:#2563B9}
[data-testid="stPlotlyChart"]{border:1px solid #E3E9F1;border-radius:12px;padding:5px;background:white}
.research-hero{background:linear-gradient(120deg,#10253D,#183B60);color:white;padding:28px 32px;border-radius:15px;margin:0 0 18px;border:1px solid #29496A}
.research-hero h1{font-size:clamp(1.6rem,3.3vw,2.55rem);font-weight:700;letter-spacing:-.035em;color:white;margin:7px 0 8px;padding:0;line-height:1.18}
.research-hero p{color:#D6E3F3;font-size:.95rem;margin:0;line-height:1.55}
.eyebrow{font-size:.72rem;font-weight:700;letter-spacing:.12em;color:#A9C8E8;text-transform:uppercase}
.section-kicker{font-size:.72rem;font-weight:700;letter-spacing:.11em;color:#52647C;text-transform:uppercase;margin:14px 0 4px}
.finding{border-left:4px solid #2563B9;background:#F0F5FB;padding:15px 18px;border-radius:0 10px 10px 0;color:#15253B;margin:12px 0 20px;line-height:1.55}
.finding strong{display:block;font-size:.75rem;letter-spacing:.08em;text-transform:uppercase;color:#52647C;margin-bottom:4px}
@media(max-width:700px){.block-container{padding:1rem}.research-hero{padding:20px}.stTabs [data-baseweb="tab-list"]{gap:3px}}
</style>'''

def page(title, subtitle, section='RESEARCH OVERVIEW'):
    st.set_page_config(page_title=f'{title} · Sector Dislocations', page_icon='▥', layout='wide')
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="research-hero"><div class="eyebrow">Sector Dislocations / {escape(section)}</div><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>', unsafe_allow_html=True)
    with st.sidebar:
        st.divider()
        st.markdown('**RESEARCH LAB**')
        st.caption('HEC Lausanne · Advanced Data Analytics 2026')
        st.caption('Historical study · frozen results\n\nNot a live signal or investment tool.')


def finding(text, label='Key finding'):
    st.markdown(f'<div class="finding"><strong>{escape(label)}</strong>{escape(text)}</div>',unsafe_allow_html=True)


def section(title, kicker=None):
    if kicker:
        st.markdown(f'<div class="section-kicker">{escape(kicker)}</div>', unsafe_allow_html=True)
    st.subheader(title)


def metric(row, label, value, help=None):
    row.metric(label, value, help=help)


@st.cache_data
def _read(path, stamp, kwargs):
    return pd.read_csv(path, **kwargs)


def load(name, **kwargs):
    # Only named result files; no raw/processed data or path traversal.
    if Path(name).name != name or not name.endswith('.csv'):
        raise ValueError('Only result CSVs are permitted')
    p = RESULTS / name
    return _read(str(p), p.stat().st_mtime_ns, kwargs) if p.is_file() else None


def load_series(name):
    frame = load(name, index_col=0)
    return None if frame is None else frame.iloc[:,0]


def missing(name):
    st.info(f'{name} is unavailable in this deployment. No replacement estimate is generated.')


def show_figure(name, caption):
    if Path(name).name != name or not name.endswith('.png'):
        raise ValueError('Only existing PNG figures are permitted')
    path = FIGURES / name
    if path.is_file():
        st.image(str(path), caption=caption, width='stretch')
    else:
        missing(f'figures/{name}')


def table(frame, digits=3, **kwargs):
    if frame is None:
        return
    d = frame.copy()
    for c in d.columns:
        if c in PCT and pd.api.types.is_numeric_dtype(d[c]):
            d[c] = d[c].map(lambda v: f'{v:.2%}' if pd.notna(v) else '—')
    for c in ['model']:
        if c in d:
            d[c] = d[c].map(lambda v: MODEL_LABELS.get(v,v))
    d = d.round(digits)
    labels = {**FEATURE_LABELS, **COL_LABELS}
    names = [labels.get(c, c) for c in d.columns]
    # A label shared by two columns keeps the raw column names (Arrow rejects duplicates).
    d.columns = [n if names.count(n) == 1 else c for c, n in zip(d.columns, names)]
    for c in d.columns:  # missing values shown as a dash rather than "None"
        if pd.api.types.is_float_dtype(d[c]) and d[c].isna().any():
            d[c] = d[c].map(lambda v: '—' if pd.isna(v) else f'{v:.{digits}f}'.rstrip('0').rstrip('.'))
    st.dataframe(d, width='stretch', **kwargs)


def style(fig, title, height=380, xtitle=None, ytitle=None):
    fig.update_layout(autosize=True,title=dict(text=title,font=dict(size=16,color=TEXT),x=.015,xanchor='left'),
      height=height,margin=dict(l=20,r=25,t=66,b=72),paper_bgcolor=SURFACE,plot_bgcolor=SURFACE,
      font=dict(color=TEXT,size=12,family='Arial, sans-serif'),hoverlabel=dict(bgcolor=NAVY,font_color='white',bordercolor=NAVY),
      legend=dict(orientation='h',yanchor='top',y=-.23,xanchor='left',x=0,font=dict(color=MUTED,size=11)))
    fig.update_xaxes(title=xtitle,gridcolor=GRID,zeroline=False,linecolor=GRID,tickfont=dict(color=MUTED),automargin=True)
    fig.update_yaxes(title=ytitle,gridcolor=GRID,zeroline=False,linecolor=GRID,tickfont=dict(color=MUTED),automargin=True)
    return fig


def plot(fig):
    st.plotly_chart(fig, width='stretch', theme=None, config={'responsive':True,'displaylogo':False,
        'modeBarButtonsToRemove':['select2d','lasso2d'],'scrollZoom':False})


def ci_chart(labels, series, ref, title, xtitle, height=None, percent=False):
    fig=go.Figure(); all_values=[ref]
    for name,est,lo,hi,color in series:
        est,lo,hi=(np.asarray(v,dtype=float) for v in (est,lo,hi))
        all_values.extend(np.r_[est,lo,hi].tolist())
        fmt='.1%' if percent else '.3f'
        details=[f'95% CI [{a:{fmt}}; {b:{fmt}}]' if np.isfinite(a) and np.isfinite(b) else 'CI unavailable' for a,b in zip(lo,hi)]
        fig.add_trace(go.Scatter(x=est,y=labels,mode='markers',name=name,orientation='h',
          marker=dict(size=10,color=color,line=dict(width=1,color=SURFACE)),
          error_x=dict(type='data',symmetric=False,array=hi-est,arrayminus=est-lo,color=color,thickness=2,width=5),
          customdata=details,hovertemplate=f'<b>%{{y}}</b><br>{name}: %{{x:{fmt}}}<br>%{{customdata}}<extra></extra>'))
    fig.add_vline(x=ref,line=dict(color=GRAY,width=1.5,dash='dash'))
    fig.update_layout(scattermode='group',scattergap=.5,showlegend=len(series)>1)
    fig.update_yaxes(autorange='reversed',showgrid=False)
    finite=np.asarray(all_values,dtype=float); finite=finite[np.isfinite(finite)]
    span=max(float(np.ptp(finite)),.04); lo=float(finite.min())-.09*span; hi=float(finite.max())+.09*span
    fig.update_xaxes(range=[lo,hi],tickformat='.0%' if percent else '.2f')
    return style(fig,title,height or max(300,140+57*len(labels)),xtitle=xtitle)


def model_ci(frame, title='Test AUC · nominal 95% CI'):
    # One trace with per-point colour preserves the common axis and row layout.
    f=frame.copy(); ids=list(f.index); labels=[MODEL_LABELS.get(i,i) for i in ids]
    fig=ci_chart(labels,[('Test AUC',f['auc'],f['auc_ci_low'],f['auc_ci_high'],BLUE)],.5,title,'ROC-AUC')
    fig.data[0].marker.color=[MODEL_COLORS.get(i,BLUE) for i in ids]
    fig.data[0].error_x.color=GRAY
    return fig


def bar_chart(x,series,title,xtitle=None,ytitle=None,horizontal=False,height=380,fmt='.3f'):
    fig=go.Figure()
    for name,values,color in series:
        kw=dict(x=values,y=x,orientation='h') if horizontal else dict(x=x,y=values)
        fig.add_trace(go.Bar(name=name,marker=dict(color=color,line=dict(width=1,color=SURFACE)),
            hovertemplate=f'<b>%{{{"y" if horizontal else "x"}}}</b><br>{name}: %{{{"x" if horizontal else "y"}:{fmt}}}<extra></extra>',**kw))
    fig.update_layout(barmode='group',showlegend=len(series)>1,bargap=.28)
    if horizontal: fig.update_yaxes(autorange='reversed',showgrid=False)
    return style(fig,title,height,xtitle,ytitle)


def line_chart(x,series,title,xtitle=None,ytitle=None,ref=None,height=380):
    fig=go.Figure()
    for name,values,color in series:
        fig.add_trace(go.Scatter(x=x,y=values,name=name,mode='lines+markers',line=dict(width=2.3,color=color),
          marker=dict(size=7,color=color),hovertemplate=f'{name}: %{{y:.3f}}<extra></extra>'))
    if ref is not None: fig.add_hline(y=ref,line=dict(color=GRAY,width=1.5,dash='dash'))
    fig.update_layout(hovermode='x unified')
    return style(fig,title,height,xtitle,ytitle)


def regime_names(k):
    return {2:['Lower VIX','Higher VIX'],3:['Lower VIX','Intermediate VIX','Higher VIX'],
            4:['Low VIX','Moderate VIX','Elevated VIX','High VIX']}.get(k,[f'Regime {i}' for i in range(k)])


def footer():
    st.divider()
    st.caption('Research outputs from notebooks 01–09 · Historical, not live · Datastream (licensed), FRED and ETF sensitivity data. '
               'No retraining or new market data in this interface. AI assistance: Claude and ChatGPT, as declared in the report.')
