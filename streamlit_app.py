
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# =========================================================
# PAGE CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).parent
VIS_DIR = BASE_DIR / "Visualizations"
DATA_DIR = BASE_DIR / "Dataset"
RESULTS_DIR = BASE_DIR / "Results"
MODELS_DIR = BASE_DIR / "Models"

st.set_page_config(
    page_title="Netflix Analytics | Clustering Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# THEME AND CUSTOM STYLING
# =========================================================

st.markdown("""
<style>
    .stApp {
        background-color: #101010;
        color: #F5F5F5;
    }

    [data-testid="stSidebar"] {
        background-color: #171717;
        border-right: 1px solid #333333;
    }

    h1, h2, h3 {
        color: #FFFFFF;
    }

    .hero {
        background: linear-gradient(120deg, #290909, #171717 65%, #101010);
        border: 1px solid #542020;
        border-radius: 18px;
        padding: 34px;
        margin-bottom: 24px;
    }

    .hero-label {
        color: #E50914;
        font-size: 13px;
        font-weight: 800;
        letter-spacing: 3px;
    }

    .hero-title {
        color: #FFFFFF;
        font-size: 38px;
        font-weight: 850;
        margin: 12px 0;
    }

    .hero-description {
        color: #D0D0D0;
        font-size: 16px;
        line-height: 1.7;
    }

    .section-label {
        color: #E50914;
        font-weight: 800;
        letter-spacing: 2px;
        font-size: 12px;
    }

    .metric-card {
        background: #1C1C1C;
        border: 1px solid #333333;
        border-radius: 13px;
        padding: 18px;
        min-height: 110px;
    }

    .metric-name {
        color: #AAAAAA;
        font-size: 13px;
    }

    .metric-value {
        color: #FFFFFF;
        font-size: 29px;
        font-weight: 800;
        margin-top: 8px;
    }

    .info-card {
        background: #1C1C1C;
        border: 1px solid #333333;
        border-radius: 13px;
        padding: 20px;
        margin-bottom: 12px;
    }

    .red-text {
        color: #E50914;
        font-weight: 800;
    }

    a {
        color: #FF5555 !important;
    }

    hr {
        border-color: #333333;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

@st.cache_data
def load_dataset():
    file_path = DATA_DIR / "netflix_titles.csv"

    if file_path.exists():
        return pd.read_csv(file_path)

    return None


@st.cache_data
def load_result(file_path):
    return pd.read_csv(file_path)


def metric_card(label, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-name">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def get_png_files():
    if not VIS_DIR.exists():
        return []
    return sorted(VIS_DIR.glob("*.png"))


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown(
        '<div class="hero-label">NETFLIX ANALYTICS</div>',
        unsafe_allow_html=True
    )

    st.title("🎬 Clustering Studio")

    st.caption("Unsupervised Machine Learning Project")

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Dataset Analysis",
            "Visualizations",
            "Model Comparison",
            "Clustering Results",
            "Saved Models",
            "About Project"
        ],
        label_visibility="visible"
    )

    st.markdown("---")

    st.markdown("**PROJECT STATUS**")
    st.success("Completed")

    st.markdown(
        "[GitHub Repository ↗](https://github.com/shadyyayushh/Netflix-Movies-TV-Shows-Clustering)"
    )


# =========================================================
# HOME
# =========================================================

if page == "Home":

    st.markdown("""
    <div class="hero">
        <div class="hero-label">DATA SCIENCE • MACHINE LEARNING</div>
        <div class="hero-title">
            Discover the Patterns<br>Behind Netflix Content.
        </div>
        <div class="hero-description">
            An end-to-end analysis of Netflix Movies and TV Shows
            using exploratory data analysis, feature engineering,
            dimensionality reduction and unsupervised clustering.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-label">PROJECT AT A GLANCE</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("TOTAL TITLES", "7,787")

    with c2:
        metric_card("MOVIES", "5,377")

    with c3:
        metric_card("TV SHOWS", "2,410")

    with c4:
        metric_card("CLUSTERING MODELS", "03")

    st.markdown(" ")

    st.header("About the Project")

    st.write("""
    The project explores patterns in the Netflix content catalogue
    and groups similar titles using unsupervised machine learning.

    It combines data preprocessing, exploratory analysis, text
    feature extraction, dimensionality reduction and clustering
    model evaluation.
    """)

    st.markdown("### Machine Learning Algorithms")

    a, b, c = st.columns(3)

    with a:
        st.markdown("""
        <div class="info-card">
            <h3>01 · K-Means</h3>
            <p>Centroid-based clustering for content segmentation.</p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="info-card">
            <h3>02 · Agglomerative</h3>
            <p>Hierarchical clustering using a bottom-up approach.</p>
        </div>
        """, unsafe_allow_html=True)

    with c:
        st.markdown("""
        <div class="info-card">
            <h3>03 · DBSCAN</h3>
            <p>Density-based clustering with noise detection.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Project Resources")

    left, right = st.columns(2)

    with left:
        st.link_button(
            "View GitHub Repository",
            "https://github.com/shadyyayushh/Netflix-Movies-TV-Shows-Clustering"
        )

    with right:
        st.link_button(
            "Open Google Colab Notebook",
            "https://colab.research.google.com/drive/1yTqpSIrVB3rpv-MB7ldaHC7wkllRxHMr?usp=drive_link"
        )


# =========================================================
# DATASET ANALYSIS
# =========================================================

elif page == "Dataset Analysis":

    st.title("Dataset Analysis")
    st.caption("Explore the Netflix dataset and its content distribution.")

    df = load_dataset()

    if df is not None:

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card("TOTAL RECORDS", f"{len(df):,}")

        with c2:
            metric_card("TOTAL FEATURES", str(len(df.columns)))

        with c3:
            metric_card(
                "MISSING VALUES",
                f"{int(df.isna().sum().sum()):,}"
            )

        st.markdown("### Dataset Preview")

        st.dataframe(df.head(20), width="stretch")

        if "type" in df.columns:

            st.markdown("### Content Type Distribution")

            type_counts = (
                df["type"].value_counts()
                .rename_axis("Content Type")
                .reset_index(name="Titles")
            )

            fig = px.pie(
                type_counts,
                names="Content Type",
                values="Titles",
                hole=0.55,
                color_discrete_sequence=["#E50914", "#777777"]
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#101010",
                plot_bgcolor="#101010"
            )

            st.plotly_chart(fig, width="stretch")

        st.markdown("### Missing Values")

        missing = (
            df.isna().sum()
            .reset_index()
        )

        missing.columns = ["Feature", "Missing Values"]
        missing = missing[missing["Missing Values"] > 0]
        missing = missing.sort_values(
            "Missing Values",
            ascending=False
        )

        if not missing.empty:

            fig = px.bar(
                missing,
                x="Feature",
                y="Missing Values",
                color="Missing Values",
                color_continuous_scale=["#661111", "#E50914"]
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#101010",
                plot_bgcolor="#101010"
            )

            st.plotly_chart(fig, width="stretch")

        else:
            st.success("No missing values found.")

    else:
        st.warning(
            "Dataset not found. Check Dataset/netflix_titles.csv."
        )


# =========================================================
# VISUALIZATION GALLERY
# =========================================================

elif page == "Visualizations":

    st.title("Visualization Gallery")
    st.caption("Explore the visualizations generated during the project.")

    images = get_png_files()

    if images:

        image_names = [
            img.stem.replace("_", " ").title()
            for img in images
        ]

        selected_category = st.selectbox(
            "Choose a visualization",
            image_names
        )

        selected_index = image_names.index(selected_category)
        selected_image = images[selected_index]

        st.markdown(
            f"### {selected_category}"
        )

        st.image(
            str(selected_image),
            width="stretch"
        )

        st.caption(selected_image.name)

        st.markdown("---")
        st.markdown("### Browse All Visualizations")

        cols = st.columns(2)

        for index, image_file in enumerate(images):

            with cols[index % 2]:

                with st.expander(
                    image_file.stem.replace("_", " ").title()
                ):
                    st.image(
                        str(image_file),
                        width="stretch"
                    )

    else:
        st.warning("No visualization images found.")


# =========================================================
# MODEL COMPARISON
# =========================================================

elif page == "Model Comparison":

    st.title("Model Performance Comparison")

    st.caption(
        "Evaluation of the three unsupervised clustering algorithms."
    )

    comparison = pd.DataFrame({
        "Model": [
            "K-Means (K=5)",
            "Tuned K-Means (K=2)",
            "Agglomerative (K=5)",
            "Optimized DBSCAN"
        ],
        "Silhouette Score": [
            0.2890,
            0.4685,
            0.2588,
            0.7268
        ],
        "Davies-Bouldin Index": [
            1.1205,
            1.0315,
            1.1437,
            0.2857
        ],
        "Calinski-Harabasz Score": [
            1987.6445,
            1761.6364,
            1793.27,
            273.23
        ]
    })

    st.dataframe(
        comparison,
        width="stretch",
        hide_index=True
    )

    metric = st.selectbox(
        "Select evaluation metric",
        [
            "Silhouette Score",
            "Davies-Bouldin Index",
            "Calinski-Harabasz Score"
        ]
    )

    fig = px.bar(
        comparison,
        x="Model",
        y=metric,
        color="Model",
        title=f"Model Comparison — {metric}",
        color_discrete_sequence=[
            "#E50914", "#A52A2A", "#777777", "#C9A0A0"
        ]
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#101010",
        plot_bgcolor="#101010",
        showlegend=False
    )

    st.plotly_chart(fig, width="stretch")

    st.markdown("### Final Model Selection")

    st.success(
        "K-Means with K=5 was selected for practical content "
        "segmentation and cluster interpretation."
    )

    st.info("""
    Tuned K-Means with K=2 achieved a higher Silhouette Score.
    K-Means with K=5 was retained for more detailed segmentation.

    Optimized DBSCAN metrics were calculated after excluding
    noise points, so they are not directly comparable with
    metrics calculated over all samples.
    """)


# =========================================================
# CLUSTERING RESULTS
# =========================================================

elif page == "Clustering Results":

    st.title("Clustering Results")

    if RESULTS_DIR.exists():

        result_files = sorted(RESULTS_DIR.glob("*.csv"))

        if result_files:

            selected_file = st.selectbox(
                "Select a results file",
                result_files,
                format_func=lambda x: x.name
            )

            try:

                result_df = load_result(str(selected_file))

                st.markdown(
                    f"### {selected_file.stem.replace('_', ' ').title()}"
                )

                c1, c2 = st.columns(2)

                with c1:
                    metric_card("ROWS", f"{len(result_df):,}")

                with c2:
                    metric_card("COLUMNS", str(len(result_df.columns)))

                st.dataframe(
                    result_df,
                    width="stretch"
                )

                st.download_button(
                    "Download Results CSV",
                    data=selected_file.read_bytes(),
                    file_name=selected_file.name,
                    mime="text/csv"
                )

            except Exception as error:
                st.error(f"Unable to load file: {error}")

        else:
            st.warning("No result CSV files found.")

    else:
        st.error("Results folder not found.")


# =========================================================
# SAVED MODELS
# =========================================================

elif page == "Saved Models":

    st.title("Saved Machine Learning Models")

    st.write(
        "Download the trained clustering models and preprocessing objects."
    )

    if MODELS_DIR.exists():

        model_files = sorted(MODELS_DIR.glob("*.pkl"))

        if model_files:

            for model_file in model_files:

                with st.container(border=True):

                    left, right = st.columns([3, 1])

                    with left:
                        st.markdown(
                            f"**{model_file.name}**"
                        )

                        st.caption(
                            f"File size: {model_file.stat().st_size / 1024:.1f} KB"
                        )

                    with right:
                        st.download_button(
                            "Download",
                            data=model_file.read_bytes(),
                            file_name=model_file.name,
                            mime="application/octet-stream",
                            key=model_file.name
                        )

        else:
            st.warning("No model files found.")

    else:
        st.error("Models folder not found.")


# =========================================================
# ABOUT PROJECT
# =========================================================

elif page == "About Project":

    st.title("About the Project")

    st.markdown("""
    <div class="info-card">
        <div class="section-label">PROJECT DETAILS</div>
        <h2>Netflix Movies & TV Shows Clustering</h2>
        <p>
        An end-to-end unsupervised machine learning project
        completed as part of the Labmentix AI/ML Internship Program.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Technical Stack")

    st.write("""
    - Python
    - Pandas and NumPy
    - Matplotlib and Seaborn
    - Scikit-learn
    - TF-IDF Vectorization
    - TruncatedSVD
    - Streamlit
    - Plotly
    """)

    st.markdown("### Project Author")

    st.subheader("Ayush Kushwaha")

    st.markdown(
        "[GitHub Profile](https://github.com/shadyyayushh)"
    )

    st.markdown(
        "[Project Repository](https://github.com/shadyyayushh/Netflix-Movies-TV-Shows-Clustering)"
    )

    st.markdown(
        "[Google Colab Notebook](https://colab.research.google.com/drive/1yTqpSIrVB3rpv-MB7ldaHC7wkllRxHMr?usp=drive_link)"
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center; color:#999999; padding:15px;">
    <span style="color:#E50914; font-weight:800;">
        NETFLIX CLUSTERING STUDIO
    </span>
    <br><br>
    Built with Python, Streamlit and Machine Learning
    <br>
    Developed by Ayush Kushwaha | Labmentix AI/ML Internship
</div>
""", unsafe_allow_html=True)
