"""Dislocation definition and training-period event study (notebooks 02-04)."""
import streamlit as st

from utils import load, missing, page, show_figure, table

page("Dislocations & Event Study", "Notebooks 02-04 · event definition, average reaction, final dataset")

st.markdown("""
- **Abnormal return**: sector log return minus a rolling market model (beta and alpha over the previous 252 days).
- **Dislocation**: the 20-day cumulative abnormal return (CAR) is standardised by its own previous 252 days;
  an event is the first day |Z| exceeds 1.5, with a 20-day cooldown per sector.
- **Reversal**: over days t+2 to t+21, the abnormal return has the opposite sign of Z.
- **Horizon**: H = 20 days, the default of a rule fixed before looking at the data (no horizon was significant).
""")

show_figure("rolling_beta.png", "Rolling 252-day betas of the nine sectors")
show_figure("event_study_train.png", "Average cumulative abnormal return after a dislocation (training events only)")

for name, title in [("event_counts.csv", "Number of dislocations by threshold"),
                    ("event_study_by_horizon.csv", "Event study by horizon (training period)"),
                    ("event_study_by_direction.csv", "Event study by direction of the dislocation"),
                    ("event_study_by_size.csv", "Event study by size of the dislocation"),
                    ("event_study_regression.csv", "Reversal regressed on the size of the dislocation"),
                    ("dataset_split.csv", "Final dataset: chronological split with purging")]:
    st.subheader(title)
    frame = load(name)
    table(frame, hide_index=True) if frame is not None else missing(f"results/{name}")
