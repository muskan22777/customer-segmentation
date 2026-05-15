# 👥 Customer Segmentation using K-Means Clustering

> Segment 2,000 customers into meaningful groups (Champions, Loyal, At Risk, Lost) using RFM Analysis and K-Means Clustering, with an interactive Streamlit dashboard.

---

## 🖥️ Demo

| Dashboard | Segment Analysis | Predict Segment |
|-----------|-----------------|-----------------|
| KPIs, PCA, RFM charts | Deep dive per segment | Enter customer → get segment |

---

## 🚀 Features

- ✅ **RFM Analysis** — Recency, Frequency, Monetary value based segmentation
- ✅ **K-Means Clustering** — Optimal K=4 found using Elbow Method + Silhouette Score
- ✅ **4 Customer Segments** — Champions, Loyal, At Risk, Lost
- ✅ **PCA Visualization** — 2D cluster scatter plot
- ✅ **Segment Predictor** — Predict segment for any new customer
- ✅ **Business Recommendations** — Actionable strategies per segment
- ✅ **Interactive Dashboard** — Filter by city, segment, download data

---

## 🛠️ Tech Stack

| Area | Tools |
|------|-------|
| Language | Python 3.10+ |
| ML | Scikit-learn (KMeans, PCA, StandardScaler) |
| Data | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Web App | Streamlit |
| Version Control | Git & GitHub |

---

## 📁 Project Structure

```
customer_segmentation/
│
├── data/
│   ├── customer_data.csv          # Raw customer data (2,000 records)
│   └── customer_segmented.csv     # Data with predicted segments
│
├── models/
│   ├── kmeans_model.pkl           # Trained K-Means model
│   ├── scaler.pkl                 # StandardScaler
│   ├── feature_names.pkl          # Feature list
│   └── cluster_labels.pkl         # Cluster → Segment name mapping
│
├── notebooks/
│   └── eda.py                     # Exploratory Data Analysis
│
├── screenshots/
│   ├── elbow_curve.png
│   ├── segment_distribution.png
│   ├── rfm_boxplots.png
│   ├── pca_clusters.png
│   ├── segment_heatmap.png
│   └── city_segments.png
│
├── app.py                         # Streamlit web application
├── train_model.py                 # Model training script
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Run

```bash
# 1. Clone repository
git clone https://github.com/muskan22777/customer-segmentation.git
cd customer-segmentation

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train model
python train_model.py

# 4. Run web app
streamlit run app.py
```

---

## 📊 Segment Profiles

| Segment | Recency | Frequency | Avg Spend | Action |
|---------|---------|-----------|-----------|--------|
| 🏆 Champions | < 30 days | 15-50 orders | ₹5K–₹20K | Reward & retain |
| 💛 Loyal Customers | 10-60 days | 8-20 orders | ₹2K–₹7K | Keep engaging |
| ⚠️ At Risk | 60-150 days | 3-10 orders | ₹500–₹3K | Re-engage now |
| ❌ Lost Customers | > 150 days | 1-5 orders | ₹100–₹1K | Win-back campaign |

---

## 🔍 Key Insights

- 🏆 **Champions** (20%) generate **~55% of total revenue**
- ⚠️ **25% of customers** are at risk — immediate re-engagement needed
- 🛒 **Electronics & Fashion** are top categories for Champions
- 📍 **Mumbai & Delhi** have the highest customer concentration

---

## 👩‍💻 Author

**Muskan**
- 🎓 B.Tech Big Data Analytics — Chandigarh University (2023–2027)
- 🔗 [LinkedIn](https://linkedin.com/in/muskan-608a4a353/)
- 💻 [GitHub](https://github.com/muskan22777)

---

## 📄 License

Open source under the [MIT License](LICENSE).
