# Customer Segmentation — KMeans Clustering ✅

**Short description:** This project explores customer data and builds a concise clustering pipeline using KMeans to segment customers by behavior and demographics. The analysis and artifacts are in `analysis_model.ipynb`.

---

## Contents 🔧

- `analysis_model.ipynb` — notebook with EDA, feature engineering, preprocessing, model training (KMeans), PCA visualization, and artifact export.
- `customer_segmentation.csv` — source dataset.
- `kmeans_model.pkl`, `scaler.pkl` — model and scaler artifacts produced by the notebook.

---

## What I did (summary) ✅

- Cleaned data and handled missing values.
- Engineered features: **Age**, **Total_Children**, **Total_spending**, **Customer_Since**.
- Scaled inputs with `StandardScaler` and used the Elbow method to select k (k=4).
- Trained `KMeans` (k=4), visualized clusters with PCA, saved `kmeans_model.pkl` and `scaler.pkl`.


## Key variables / files 🔍

- Features used: `Age`, `Income`, `Total_spending`, `NumWebPurchases`, `NumStorePurchases`, `NumWebVisitsMonth`, `Recency`.
- Model variable: `Kmeans` (predictions saved in `df['Cluster']`).
- PCA columns: `df['PCA1']`, `df['PCA2']` for visualization.


## Results (brief) 📊

- Elbow plot suggests **k = 4** clusters.
- See `cluster_summary = df.groupby('Cluster')[features].mean()` in the notebook for per-cluster characteristics.



