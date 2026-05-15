"""
Customer Segmentation Web App
Author: Muskan
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# ── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem; font-weight: bold; color: #8B1A1A;
        text-align: center; padding: 10px 0 4px 0;
    }
    .sub-header { text-align: center; color: #666; margin-bottom: 20px; }
    .metric-card {
        background: #fff8f8; border-left: 4px solid #8B1A1A;
        padding: 14px; border-radius: 6px; margin: 5px 0;
    }
    .metric-label { font-size: 0.82rem; color: #666; }
    .metric-value { font-size: 1.55rem; font-weight: bold; color: #8B1A1A; }
    .segment-card {
        padding: 14px; border-radius: 8px; margin: 6px 0;
        border: 1px solid #eee;
    }
    .section-title {
        font-size: 1.15rem; font-weight: bold; color: #8B1A1A;
        border-bottom: 2px solid #8B1A1A; padding-bottom: 4px; margin: 14px 0 10px 0;
    }
</style>
""", unsafe_allow_html=True)

COLORS = ['#8B1A1A', '#C0392B', '#E74C3C', '#F1948A']
SEG_COLORS = {
    'Champions':       '#8B1A1A',
    'Loyal Customers': '#C0392B',
    'At Risk':         '#E74C3C',
    'Lost Customers':  '#F1948A',
}
SEG_EMOJI = {
    'Champions':       '🏆',
    'Loyal Customers': '💛',
    'At Risk':         '⚠️',
    'Lost Customers':  '❌',
}

# ── Load Data & Models ────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv('data/customer_segmented.csv')
    return df

@st.cache_resource
def load_models():
    with open('models/kmeans_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('models/feature_names.pkl', 'rb') as f:
        features = pickle.load(f)
    with open('models/cluster_labels.pkl', 'rb') as f:
        labels = pickle.load(f)
    return model, scaler, features, labels

df = load_data()
model, scaler, features, cluster_labels = load_models()

# ── Header ────────────────────────────────────────────────────
st.markdown('<div class="main-header">👥 Customer Segmentation System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">RFM Analysis + K-Means Clustering | 2,000 Customers</div>', unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────
st.sidebar.title("🔧 Navigation")
page = st.sidebar.radio("Go to", [
    "📊 Dashboard",
    "🔍 Segment Analysis",
    "🔮 Predict Customer Segment",
    "📁 Customer Data"
])

# ══════════════════════════════════════════════════════════════
# PAGE 1 – DASHBOARD
# ══════════════════════════════════════════════════════════════
if page == "📊 Dashboard":

    # KPI row
    total     = len(df)
    champions = len(df[df['Segment'] == 'Champions'])
    at_risk   = len(df[df['Segment'] == 'At Risk'])
    avg_val   = df['Monetary_Value'].mean()
    total_rev = df['Monetary_Value'].sum()

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, label, value in zip(
        [c1, c2, c3, c4, c5],
        ['👥 Total Customers', '🏆 Champions', '⚠️ At Risk',
         '💰 Avg Customer Value', '💵 Total Revenue'],
        [f'{total:,}', f'{champions}', f'{at_risk}',
         f'₹{avg_val:,.0f}', f'₹{total_rev/1e6:.1f}M']
    ):
        col.markdown(f"""<div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # Segment distribution + PCA
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-title">📊 Segment Distribution</div>', unsafe_allow_html=True)
        seg_counts = df['Segment'].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(seg_counts.index, seg_counts.values,
                      color=[SEG_COLORS.get(s, '#8B1A1A') for s in seg_counts.index])
        ax.set_ylabel('Number of Customers')
        for bar, val in zip(bars, seg_counts.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                    f'{val} ({val/total*100:.0f}%)', ha='center', fontsize=9)
        sns.despine()
        st.pyplot(fig); plt.close()

    with col2:
        st.markdown('<div class="section-title">🔵 PCA Cluster Visualization</div>', unsafe_allow_html=True)
        X_scaled = scaler.transform(df[features])
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X_scaled)
        fig, ax = plt.subplots(figsize=(6, 4))
        for seg, color in SEG_COLORS.items():
            mask = df['Segment'] == seg
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                       c=color, label=seg, alpha=0.5, s=25,
                       edgecolors='white', linewidth=0.2)
        ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
        ax.legend(fontsize=7, title='Segment')
        ax.set_title('2D Cluster View (PCA)', fontweight='bold')
        st.pyplot(fig); plt.close()

    # RFM Charts
    st.markdown('<div class="section-title">📈 RFM Comparison by Segment</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    for col, feat, title in zip(
        [col1, col2, col3],
        ['Recency_Days', 'Frequency', 'Monetary_Value'],
        ['Avg Recency (Days) ↓ Better', 'Avg Frequency ↑ Better', 'Avg Spend (₹) ↑ Better']
    ):
        with col:
            seg_avg = df.groupby('Segment')[feat].mean().sort_values()
            fig, ax = plt.subplots(figsize=(4, 3))
            ax.barh(seg_avg.index, seg_avg.values,
                    color=[SEG_COLORS.get(s, '#8B1A1A') for s in seg_avg.index])
            ax.set_title(title, fontsize=9, fontweight='bold')
            sns.despine()
            st.pyplot(fig); plt.close()

    # City distribution
    st.markdown('<div class="section-title">🗺️ Segments by City</div>', unsafe_allow_html=True)
    city_seg = df.groupby(['City', 'Segment']).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(12, 4))
    city_seg.plot(kind='bar', ax=ax,
                  color=[SEG_COLORS.get(c, '#8B1A1A') for c in city_seg.columns],
                  edgecolor='white')
    ax.set_xlabel('City'); ax.set_ylabel('Customers')
    ax.set_title('Customer Segments by City', fontweight='bold')
    ax.legend(title='Segment', bbox_to_anchor=(1.01, 1))
    ax.tick_params(axis='x', rotation=30)
    sns.despine()
    plt.tight_layout()
    st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════
# PAGE 2 – SEGMENT ANALYSIS
# ══════════════════════════════════════════════════════════════
elif page == "🔍 Segment Analysis":
    st.markdown('<div class="section-title">🔍 Deep Dive by Segment</div>', unsafe_allow_html=True)

    selected = st.selectbox("Select Segment", df['Segment'].unique())
    seg_df   = df[df['Segment'] == selected]

    emoji = SEG_EMOJI.get(selected, '👤')
    st.markdown(f"### {emoji} {selected} — {len(seg_df)} Customers")

    # Recommendations
    tips = {
        'Champions':       "🎯 Reward them! Offer loyalty programs, early access to new products.",
        'Loyal Customers': "💛 Keep engaging! Send personalised offers and birthday discounts.",
        'At Risk':         "⚠️ Re-engage now! Send win-back emails with special discounts.",
        'Lost Customers':  "❌ Last chance! Offer heavy discounts or surveys to understand why they left.",
    }
    st.info(tips.get(selected, ""))

    # KPIs
    c1, c2, c3, c4 = st.columns(4)
    for col, label, val in zip(
        [c1, c2, c3, c4],
        ['Avg Recency', 'Avg Frequency', 'Avg Spend', 'Avg Satisfaction'],
        [f"{seg_df['Recency_Days'].mean():.0f} days",
         f"{seg_df['Frequency'].mean():.1f} orders",
         f"₹{seg_df['Monetary_Value'].mean():,.0f}",
         f"{seg_df['Satisfaction_Score'].mean():.1f}/10"]
    ):
        col.metric(label, val)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-title">🛍️ Preferred Categories</div>', unsafe_allow_html=True)
        cat_counts = seg_df['Preferred_Category'].value_counts()
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.pie(cat_counts.values, labels=cat_counts.index,
               autopct='%1.1f%%', colors=COLORS + ['#F5B7B1'],
               startangle=90)
        ax.set_title(f'Category Preference – {selected}', fontweight='bold')
        st.pyplot(fig); plt.close()

    with col2:
        st.markdown('<div class="section-title">👤 Gender Split</div>', unsafe_allow_html=True)
        gender_counts = seg_df['Gender'].value_counts()
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.pie(gender_counts.values, labels=gender_counts.index,
               autopct='%1.1f%%', colors=['#8B1A1A', '#F1948A'],
               startangle=90)
        ax.set_title(f'Gender Distribution – {selected}', fontweight='bold')
        st.pyplot(fig); plt.close()

    # Age distribution
    st.markdown('<div class="section-title">📅 Age Distribution</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.hist(seg_df['Age'], bins=20, color='#8B1A1A', edgecolor='white', alpha=0.85)
    ax.set_xlabel('Age'); ax.set_ylabel('Count')
    ax.set_title(f'Age Distribution – {selected}', fontweight='bold')
    sns.despine()
    st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════
# PAGE 3 – PREDICT
# ══════════════════════════════════════════════════════════════
elif page == "🔮 Predict Customer Segment":
    st.markdown('<div class="section-title">🔮 Predict Segment for a New Customer</div>', unsafe_allow_html=True)
    st.info("Enter customer details to predict which segment they belong to.")

    col1, col2 = st.columns(2)
    with col1:
        recency   = st.slider("📅 Recency (days since last purchase)", 1, 365, 30)
        frequency = st.slider("🛒 Frequency (total orders)", 1, 50, 10)
        monetary  = st.number_input("💰 Total Spend (₹)", 100, 50000, 3000)
    with col2:
        satisfaction = st.slider("⭐ Satisfaction Score (1-10)", 1, 10, 7)
        tenure       = st.slider("📆 Tenure (months as customer)", 1, 60, 12)
        age          = st.slider("👤 Age", 18, 70, 30)

    if st.button("🚀 Predict Segment", use_container_width=True):
        row = pd.DataFrame([[recency, frequency, monetary,
                              satisfaction, tenure, age]], columns=features)
        row_scaled = scaler.transform(row)
        cluster    = model.predict(row_scaled)[0]
        segment    = cluster_labels[cluster]
        emoji      = SEG_EMOJI.get(segment, '👤')
        color      = SEG_COLORS.get(segment, '#8B1A1A')

        st.markdown(f"""
        <div style='background:{color}22; border-left:5px solid {color};
                    padding:20px; border-radius:8px; margin:10px 0;'>
            <h2 style='color:{color}; margin:0'>{emoji} {segment}</h2>
            <p style='margin:6px 0 0 0; color:#333'>
                This customer is predicted to be a <b>{segment}</b>.
            </p>
        </div>
        """, unsafe_allow_html=True)

        tips = {
            'Champions':       "🎯 VIP treatment! Offer loyalty rewards and exclusive deals.",
            'Loyal Customers': "💛 Keep them happy! Send personalised offers regularly.",
            'At Risk':         "⚠️ Act fast! Send a re-engagement campaign with a discount.",
            'Lost Customers':  "❌ Last attempt! Heavy discount or feedback survey.",
        }
        st.warning(f"**Recommended Action:** {tips.get(segment, '')}")

        # Comparison radar
        st.markdown('<div class="section-title">📊 How this customer compares</div>', unsafe_allow_html=True)
        seg_avg   = df[df['Segment'] == segment][features].mean()
        all_avg   = df[features].mean()
        compare   = pd.DataFrame({
            'Your Customer': [recency, frequency, monetary, satisfaction, tenure, age],
            f'{segment} Avg': seg_avg.values,
            'Overall Avg':    all_avg.values,
        }, index=features)
        st.dataframe(compare.style.format('{:.1f}'), use_container_width=True)

# ══════════════════════════════════════════════════════════════
# PAGE 4 – DATA
# ══════════════════════════════════════════════════════════════
elif page == "📁 Customer Data":
    st.markdown('<div class="section-title">📁 Customer Dataset</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        seg_f = st.multiselect("Filter by Segment", df['Segment'].unique())
    with col2:
        city_f = st.multiselect("Filter by City", df['City'].unique())

    show = df.copy()
    if seg_f:  show = show[show['Segment'].isin(seg_f)]
    if city_f: show = show[show['City'].isin(city_f)]

    st.write(f"**Showing {len(show):,} customers**")
    st.dataframe(show, use_container_width=True)

    csv = show.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Download CSV", csv, "customers_segmented.csv", "text/csv")

# Footer
st.markdown("---")
st.markdown("<center>Built with ❤️ by Muskan | Customer Segmentation ML Project</center>",
            unsafe_allow_html=True)
