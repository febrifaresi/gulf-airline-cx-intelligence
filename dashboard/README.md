# Dashboard (Streamlit)

Five pages: **Overview → Service aspects → The hub transfer → Voice of the passenger → Data & method**. Sidebar filters (airline, year, cabin, traveller type) recompute every chart built from reviews. Model results (SHAP, gap decomposition, what-ifs, regressions) are fixed outputs of the notebooks.

`dashboard/data/` holds only ratings, flags and aggregates (no review text, ~330 KB), so the folder is committed and deployed. It is produced by:

```bash
python src/export_dashboard_data.py
```

## Run locally
```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

## Deploy free on Streamlit Community Cloud
1. Push the repo to GitHub (public).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, click **Create app**.
3. Repository: your repo · Branch: `main` · Main file path: `dashboard/app.py`.
4. Optional: pick a custom subdomain (e.g. `gulf-airline-cx`), then **Deploy**.

Streamlit Cloud installs `dashboard/requirements.txt` (the file next to the entrypoint), not the heavier root `requirements.txt`. Every push to `main` redeploys the app.

After deploying, put the app URL in the main README.
