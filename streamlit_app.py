"""LTE SON + RL (PPO) demo — entry point."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="LTE SON RL Demo",
    page_icon="📡",
    layout="wide",
)

pg = st.navigation(
    [
        st.Page("pages/0_Information.py", title="Information", icon="📡", default=True),
        st.Page("pages/1_Prepared_Scenarios.py", title="Prepared Scenarios", icon="🎯"),
        st.Page("pages/2_Custom_Scenario.py", title="Custom Scenario", icon="🛠️"),
        st.Page("pages/3_Train_Model.py", title="Train Model", icon="🧪"),
    ]
)
pg.run()
