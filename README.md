# Electricity Theft Detection & Abnormal Consumption Analytics

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Upload `app.py`, `pipeline.py`, `requirements.txt`, and `README.md` to the root of your GitHub repository.
2. Select that repository in Streamlit Community Cloud.
3. Set **Main file path** to `app.py`.
4. Deploy or reboot the app.

Keep `app.py` and `pipeline.py` in the same root folder. `app.py` imports `pipeline.py` directly.
