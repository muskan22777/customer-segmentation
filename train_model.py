"""
Customer Segmentation using K-Means Clustering
Author: Muskan
Description: Segment customers using RFM analysis and K-Means clustering.
             Identifies Champions, Loyal, At-Risk, and Lost customers.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import pickle
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("   CUSTOMER SEGMENTATION - K-MEANS CLUSTERING")
print("=" * 60)

# ── 1. Load & Explore ─────────────────────────────────────────
df = pd.read_csv('data/customer_data.csv')
print(f"\n✅ Data loaded: {df.shape[0]} customers, {df.shape[1]} features")
print(f"\n📋 Dataset Info:")
print(df.describe().round(2))

# ── 2. RFM Feature Selection ──────────────────────────────────
print("\n🔧 Preparing RFM features...")
rfm_features = ['Recency_Days', 'Frequency', 'Monetary_Value',
                 'Satisfaction_Score', 'Tenure_Months', 'Age']

X = df[rfm_features].copy()

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save scaler
with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# ── 3. Find Optimal K (Elbow Method) ─────────────────────────
print("\n📊 Finding optimal number of clusters...")
inertias    = []
sil_scores  = []
K_range     = range(2, 9)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, km.labels_))
    print(f"   K={k} → Inertia: {km.inertia_:.0f} | Silhouette: {silhouette_score(X_scaled, km.labels_):.4f}")

# ── 4. Train Final Model (K=4) ────────────────────────────────
print("\n🤖 Training K-Means with K=4...")
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Save model
with open('models/kmeans_model.pkl', 'wb') as f:
    pickle.dump(kmeans, f)
with open('models/feature_names.pkl', 'wb') as f:
    pickle.dump(rfm_features, f)

# ── 5. Label Clusters ─────────────────────────────────────────
cluster_stats = df.groupby('Cluster')[rfm_features].mean()
print("\n📊 Cluster Profiles:")
print(cluster_stats.round(2))

# Auto-label based on Monetary + Frequency + Recency
def label_cluster(row):
    if row['Monetary_Value'] > 8000 and row['Frequency'] > 20:
        return 'Champions'
    elif row['Monetary_Value'] > 3000 and row['Frequency'] > 8:
        return 'Loyal Customers'
    elif row['Recency_Days'] > 100:
        return 'Lost Customers'
    else:
        return 'At Risk'

cluster_labels = {i: label_cluster(cluster_stats.loc[i]) for i in cluster_stats.index}
df['Segment'] = df['Cluster'].map(cluster_labels)
print("\n🏷️  Cluster Labels:", cluster_labels)

# Save labelled data
df.to_csv('data/customer_segmented.csv', index=False)
with open('models/cluster_labels.pkl', 'wb') as f:
    pickle.dump(cluster_labels, f)

# ── 6. Generate All Plots ─────────────────────────────────────
print("\n📊 Generating plots...")
sns.set_style("whitegrid")
COLORS = ['#8B1A1A', '#C0392B', '#E74C3C', '#F1948A']

# Plot 1 – Elbow Curve
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(K_range, inertias, 'o-', color='#8B1A1A', linewidth=2, markersize=8)
ax1.axvline(x=4, color='grey', linestyle='--', alpha=0.7, label='Optimal K=4')
ax1.set_xlabel('Number of Clusters (K)')
ax1.set_ylabel('Inertia')
ax1.set_title('Elbow Method – Optimal K', fontweight='bold')
ax1.legend()

ax2.plot(K_range, sil_scores, 's-', color='#8B1A1A', linewidth=2, markersize=8)
ax2.axvline(x=4, color='grey', linestyle='--', alpha=0.7, label='Optimal K=4')
ax2.set_xlabel('Number of Clusters (K)')
ax2.set_ylabel('Silhouette Score')
ax2.set_title('Silhouette Score vs K', fontweight='bold')
ax2.legend()
plt.tight_layout()
plt.savefig('screenshots/elbow_curve.png', dpi=150)
plt.close()

# Plot 2 – Segment Distribution
fig, ax = plt.subplots(figsize=(8, 5))
seg_counts = df['Segment'].value_counts()
bars = ax.bar(seg_counts.index, seg_counts.values, color=COLORS)
ax.set_title('Customer Segment Distribution', fontweight='bold', fontsize=13)
ax.set_ylabel('Number of Customers')
for bar, val in zip(bars, seg_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
            f'{val}\n({val/len(df)*100:.1f}%)', ha='center', fontsize=10)
sns.despine()
plt.tight_layout()
plt.savefig('screenshots/segment_distribution.png', dpi=150)
plt.close()

# Plot 3 – RFM Box Plots
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
for ax, feat, title in zip(axes,
    ['Recency_Days', 'Frequency', 'Monetary_Value'],
    ['Recency (Days)', 'Frequency (Orders)', 'Monetary Value (₹)']):
    data_plot = [df[df['Segment']==seg][feat].values for seg in seg_counts.index]
    bp = ax.boxplot(data_plot, patch_artist=True, labels=seg_counts.index)
    for patch, color in zip(bp['boxes'], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_title(title, fontweight='bold')
    ax.tick_params(axis='x', rotation=15)
plt.suptitle('RFM Analysis by Customer Segment', fontweight='bold', fontsize=13)
plt.tight_layout()
plt.savefig('screenshots/rfm_boxplots.png', dpi=150)
plt.close()

# Plot 4 – PCA 2D Scatter
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
fig, ax = plt.subplots(figsize=(9, 6))
for i, (seg, color) in enumerate(zip(seg_counts.index, COLORS)):
    mask = df['Segment'] == seg
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
               c=color, label=seg, alpha=0.6, s=40, edgecolors='white', linewidth=0.3)
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
ax.set_title('Customer Segments – PCA Visualization', fontweight='bold', fontsize=13)
ax.legend(title='Segment', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('screenshots/pca_clusters.png', dpi=150, bbox_inches='tight')
plt.close()

# Plot 5 – Heatmap
fig, ax = plt.subplots(figsize=(10, 5))
heatmap_data = df.groupby('Segment')[rfm_features].mean()
heatmap_norm = (heatmap_data - heatmap_data.min()) / (heatmap_data.max() - heatmap_data.min())
sns.heatmap(heatmap_norm, annot=heatmap_data.round(1), fmt='g',
            cmap='Reds', ax=ax, linewidths=0.5, cbar_kws={'label': 'Normalized Score'})
ax.set_title('Segment Feature Heatmap', fontweight='bold', fontsize=13)
plt.tight_layout()
plt.savefig('screenshots/segment_heatmap.png', dpi=150)
plt.close()

# Plot 6 – City wise segment
fig, ax = plt.subplots(figsize=(12, 5))
city_seg = df.groupby(['City', 'Segment']).size().unstack(fill_value=0)
city_seg.plot(kind='bar', ax=ax, color=COLORS, edgecolor='white')
ax.set_title('Customer Segments by City', fontweight='bold', fontsize=13)
ax.set_xlabel('City')
ax.set_ylabel('Number of Customers')
ax.legend(title='Segment', bbox_to_anchor=(1.05, 1))
ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig('screenshots/city_segments.png', dpi=150, bbox_inches='tight')
plt.close()

print("   ✅ All plots saved!")

# ── 7. Summary ────────────────────────────────────────────────
print("\n" + "="*60)
print("   SEGMENTATION COMPLETE!")
print("="*60)
print(f"\n   Total Customers  : {len(df):,}")
print(f"   Segments Found   : 4")
print(f"   Silhouette Score : {silhouette_score(X_scaled, kmeans.labels_):.4f}")
print("\n   Segment Breakdown:")
for seg, count in df['Segment'].value_counts().items():
    avg_val = df[df['Segment']==seg]['Monetary_Value'].mean()
    print(f"   {seg:20s} → {count:4d} customers | Avg Value: ₹{avg_val:,.0f}")
