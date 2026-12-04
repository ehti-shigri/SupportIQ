# SupportIQ — Streamlit Application

SupportIQ classifies customer-support messages using a saved TF-IDF + Logistic Regression model and provides rule-based department and priority recommendations.

## Included
- `app.py` — Streamlit application
- `models/supportiq_model.pkl` — trained scikit-learn pipeline
- `models/intent_to_category.pkl` — intent/category mapping
- `models/supportiq_metadata.pkl` — evaluation metadata
- `requirements.txt` — Python dependencies

## Run locally
Use Python 3.10–3.12 in a virtual environment:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository.
2. Upload the contents of this folder, preserving the `models/` folder.
3. In Streamlit Community Cloud, select the repository and `app.py`.
4. Deploy.

## CSV format
Upload a CSV with a column named `message`. The app skips blank rows and provides a downloadable analysis CSV.

## Important limitations
- Gmail integration is not included.
- The app does not send emails or generate replies.
- Department and priority are rule-based recommendations, not trained ML outputs.
- The reported test scores come from the held-out split of the Bitext dataset. They do not guarantee real-world performance.
- The dataset is synthetic English customer-support text. Validate on representative real messages before business use.
- Only load trusted `.pkl` files. Pickle/joblib files can execute code during loading.
