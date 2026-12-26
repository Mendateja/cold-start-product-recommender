# Cold-Start Product Recommendation System

## Features
- New user: popularity-based recommendations with category and budget filters.
- New product: TF-IDF + cosine similarity using product metadata.
- Existing user: category-affinity + popularity hybrid baseline, excluding products already interacted with.

## Dataset
`products.csv` (100 products), `users.csv` (50 demo users), `interactions.csv` (synthetic views, cart events, purchases and ratings). All records are synthetic, not real customer data.

## Run on Windows
1. Extract the ZIP and open this folder in VS Code.
2. In the terminal:
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
3. Open the localhost URL printed in the terminal (usually http://localhost:8501).

## Structure
- `app.py`: Streamlit user interface
- `src/recommender.py`: recommendation algorithms
- `data/`: three CSV datasets
- `requirements.txt`: dependencies

## Future improvements
Add implicit matrix factorization, time-based train/test split, Precision@K, Recall@K and NDCG@K evaluation, and a feedback loop. The existing-user recommender here is an educational baseline, not a production-grade collaborative filtering model.
