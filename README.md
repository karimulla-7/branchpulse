# BranchPulse: Intelligent Branch Service Load & Customer Experience Optimizer

## Files
| File | What it does |
|---|---|
| `generate_data.py` | Creates synthetic data in a `data/` folder |
| `core.py` | Forecast model, bottleneck detection, recommendations, what-if |
| `app.py` | The dashboard (Streamlit) |
| `requirements.txt` | Libraries to install |

## Run it (4 steps)
1. Put all 4 files in one folder, for example `Desktop\branchpulse`.
2. Open a terminal in that folder (`cd Desktop\branchpulse`) and install libraries:
   `pip install -r requirements.txt`
3. Create the data: `python generate_data.py`
4. Start the dashboard: `streamlit run app.py`
   (a browser tab opens; if not, open http://localhost:8501)

Optional check of the logic without the dashboard: `python core.py`

## Demo script (4 minutes)
1. Problem: long waits, uneven load, staff overload.
2. Forecast tab: show the heatmap for tomorrow.
3. In the sidebar, set "Staff absent today" to 2 for one branch, which creates a bottleneck.
4. Alerts tab: the overloaded hours appear in red.
5. Recommendations tab: read the action and the "Why?" box, then click Accept.
6. What-if tab: add 1-2 staff and show the wait dropping.
7. Feedback tab: complaints about waiting match the busy branches.
8. Close with Responsible AI (anonymized, human decides) and scalability.

## Task split for 2 members
- Member A: data and model (`generate_data.py`, `train_model` and `forecast_day` in `core.py`), plus the forecast and metrics slides.
- Member B: dashboard and recommendations (`app.py`, `recommend` in `core.py`), plus the demo and the architecture slide.
- Both: practise the demo together twice.
