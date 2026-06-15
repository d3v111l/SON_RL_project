# SON RL — LTE Self-Organizing Network Demo

PPO agent optimizes antenna tilt and transmit power on a demo LTE cluster; network KPIs are predicted by a surrogate model with physics residual.

## Quick start (Streamlit demo)

**Windows — one click:**

1. Double-click `Start_SON_Demo.bat` → browser opens at http://localhost:8501
2. Or run `Create_Desktop_Shortcut.bat` once for a desktop shortcut
3. Headless (no console): `Start_SON_Demo.vbs`

**Manual:**

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
.venv\Scripts\streamlit run streamlit_app.py
```

Pages: **Information** · **Prepared Scenarios** · **Custom Scenario** · **Train Model**

## Required data & models

The demo needs:

- `data/processed/` — PM/CM tables and demo cluster geometry
- `data/saved_scenarios/` — user-saved custom scenarios (optional)
- `runs/surrogate/kpi_surrogate.pt` — KPI surrogate
- PPO checkpoints listed in `src/ui/loaders.py` (`MODEL_CATALOG`)

Default model in UI: **v4 · Incident FT (фінал)**. Recommended scenarios for v4: blackout, overload, interference.

## Repository layout

```
SON_RL_proj_v2/
├── streamlit_app.py, pages/     # Streamlit demo
├── src/                         # env, models, training, eval, ui
├── data/processed/              # network data (required)
├── runs/                        # surrogate + PPO checkpoints
├── requirements.txt
├── Start_SON_Demo.bat / .vbs
└── README.md
```

Large model `.zip` files (~40–50 MB each) may need [Git LFS](https://git-lfs.com/) for GitHub.

> Extra diploma docs, scripts, and raw `dataset.csv` are in `_to_remove_after_test/` until you verify the demo — delete that folder before pushing to GitHub.

## Re-training (optional)

Training modules live under `src/training/`. Raw PM/CM export (`dataset.csv`) is not in the repo; use existing `data/processed/` or regenerate with `python -m src.data.prepare_data --input dataset.csv` if you have the raw file locally.
