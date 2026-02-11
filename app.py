import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as sch

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# ------------------------------------------------
# Page Config
# ------------------------------------------------
st.set_page_config(
    page_title="News Topic Discovery Dashboard",
    page_icon="🟣",
    layout="wide"
)

# Fix opacity
st.markdown("""
<style>
html, body, [class*="css"] {
opacity:1 !important;
filter:none !important;
}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------
# Load CSS
# ------------------------------------------------
with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ------------------------------------------------
# LOAD DATASET (AUTO)
# ------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("all-data.csv", encoding="latin1")
    return df

df = load_data()

# ------------------------------------------------
# SIDEBAR CONTROLS
# ------------------------------------------------
with st.sidebar:
    st.markdown("## 📝 Text Vectorization")

    max_features = st.slider("TF-IDF Features",100,2000,1000)
    remove_stop = st.checkbox("Remove Stopwords", True)

    ngram_option = st.selectbox(
        "N-gram Range",
        ["Unigrams","Bigrams","Unigrams + Bigrams"]
    )

    st.markdown("## 🌳 Clustering Settings")

    linkage_method = st.selectbox(
        "Linkage Method",
        ["ward","complete","average","single"]
    )

    dendro_size = st.slider("Articles for Dendrogram",20,200,100)

# ------------------------------------------------
# TITLE
# ------------------------------------------------
st.markdown("""
<div class="title-box">
<h1>🟣 News Topic Discovery Dashboard</h1>
<p>This system automatically groups similar news articles using Hierarchical Clustering.</p>
</div>
""", unsafe_allow_html=True)

st.subheader("Dataset Preview")
st.dataframe(df.head())

# ------------------------------------------------
# AUTO DETECT TEXT COLUMN
# ------------------------------------------------
text_col = df.select_dtypes(include='object').columns[1]
texts = df[text_col].dropna()

# ------------------------------------------------
# TF-IDF
# ------------------------------------------------
if ngram_option=="Unigrams": ngram=(1,1)
elif ngram_option=="Bigrams": ngram=(2,2)
else: ngram=(1,2)

vectorizer = TfidfVectorizer(
    max_features=max_features,
    stop_words="english" if remove_stop else None,
    ngram_range=ngram
)

X = vectorizer.fit_transform(texts).toarray()

# ------------------------------------------------
# DENDROGRAM
# ------------------------------------------------
if st.button("🟦 Generate Dendrogram", use_container_width=True):

    st.markdown("<div class='loan-section'><h2>Dendrogram</h2></div>", unsafe_allow_html=True)

    subset = X[:dendro_size]
    fig, ax = plt.subplots(figsize=(12,5))
    sch.dendrogram(sch.linkage(subset, method=linkage_method), ax=ax)
    plt.xlabel("Articles")
    plt.ylabel("Distance")
    st.pyplot(fig)

# ------------------------------------------------
# CLUSTERING
# ------------------------------------------------
st.markdown("### Select clusters after inspecting dendrogram")
n_clusters = st.slider("Number of Clusters",2,10,5)

if st.button("🟩 Apply Clustering", use_container_width=True):

    hc = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method)
    labels = hc.fit_predict(X)

    # PCA for visualization
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    # Scatter plot
    st.markdown("<div class='loan-section'><h2>Cluster Visualization</h2></div>", unsafe_allow_html=True)
    fig2, ax2 = plt.subplots()
    ax2.scatter(X_pca[:,0], X_pca[:,1], c=labels)
    st.pyplot(fig2)

    # Silhouette Score
    score = silhouette_score(X_pca, labels)
    st.markdown(f"<div class='loan-section'><h2>📊 Silhouette Score: {score:.3f}</h2></div>", unsafe_allow_html=True)

    # Cluster Summary
    st.markdown("<div class='loan-section'><h2>Cluster Summary</h2></div>", unsafe_allow_html=True)

    terms = vectorizer.get_feature_names_out()
    cluster_data=[]

    for i in range(n_clusters):
        idx=np.where(labels==i)
        mean_tfidf=np.mean(X[idx],axis=0)
        top=np.argsort(mean_tfidf)[-10:]
        words=[terms[j] for j in top]
        cluster_data.append([i,len(idx[0]),", ".join(words)])

    summary_df=pd.DataFrame(cluster_data,columns=["Cluster","Articles","Top Keywords"])
    st.dataframe(summary_df)

    st.markdown("""
    <div class='loan-section'>
    Articles grouped in same cluster share similar vocabulary and themes.
    These clusters help in automatic tagging and content organization.
    </div>
    """, unsafe_allow_html=True)
