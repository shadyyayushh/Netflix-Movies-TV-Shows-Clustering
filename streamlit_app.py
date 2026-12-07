
from pathlib import Path

import pandas as pd
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).parent

st.set_page_config(
    page_title="Netflix Clustering Dashboard",
    page_icon="🎬",
    layout="wide"
)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🎬 Netflix Movies & TV Shows Clustering")
st.subheader("Exploratory Data Analysis & Unsupervised Machine Learning")

st.markdown("""
An interactive dashboard presenting the analysis of Netflix content
using Exploratory Data Analysis, feature engineering, and clustering
algorithms.
""")

st.markdown("---")

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Overview",
        "Visualizations",
        "Model Comparison",
        "Clustering Results",
        "Saved Models"
    ]
)

# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Titles", "7,787")
    col2.metric("Movies", "5,377")
    col3.metric("TV Shows", "2,410")

    st.markdown("### Project Information")

    st.write("""
    This project analyses Netflix Movies and TV Shows using
    unsupervised machine learning.

    Three clustering algorithms were implemented:

    - K-Means Clustering
    - Agglomerative Clustering
    - DBSCAN

    The project includes data cleaning, exploratory analysis,
    feature engineering, TF-IDF text processing, dimensionality
    reduction, hyperparameter tuning, and model evaluation.
    """)

    st.markdown("### Technologies Used")

    st.write(
        "Python | Pandas | NumPy | Matplotlib | Seaborn | "
        "Scikit-learn | TF-IDF | TruncatedSVD"
    )

    st.markdown("### Project Repository")

    st.markdown(
        "[View GitHub Repository](https://github.com/shadyyayushh/Netflix-Movies-TV-Shows-Clustering)"
    )

    st.markdown("### Google Colab Notebook")

    st.markdown(
        "[Open Notebook in Google Colab](https://colab.research.google.com/drive/1yTqpSIrVB3rpv-MB7ldaHC7wkllRxHMr?usp=drive_link)"
    )

# --------------------------------------------------
# VISUALIZATIONS
# --------------------------------------------------

elif page == "Visualizations":

    st.header("Exploratory Data Analysis & Visualizations")

    visualization_dir = BASE_DIR / "Visualizations"

    if visualization_dir.exists():

        images = sorted(visualization_dir.glob("*.png"))

        if images:

            selected_image = st.selectbox(
                "Choose a visualization",
                images,
                format_func=lambda x: x.stem.replace("_", " ").title()
            )

            st.subheader(
                selected_image.stem.replace("_", " ").title()
            )

            st.image(
                str(selected_image),
                use_container_width=True
            )

            st.caption(
                f"Visualization file: {selected_image.name}"
            )

        else:
            st.warning("No PNG visualizations found.")

    else:
        st.error("Visualizations folder not found.")

# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

elif page == "Model Comparison":

    st.header("Clustering Model Performance")

    comparison = pd.DataFrame({
        "Algorithm": [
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
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Selected Final Model")

    st.success(
        "K-Means Clustering with K=5 was selected for "
        "practical content segmentation and interpretation."
    )

    st.info(
        "Optimized DBSCAN metrics were calculated after "
        "excluding noise points. Its metrics should not be "
        "directly compared with scores calculated on all samples."
    )

# --------------------------------------------------
# CLUSTERING RESULTS
# --------------------------------------------------

elif page == "Clustering Results":

    st.header("Clustering Results")

    results_dir = BASE_DIR / "Results"

    if results_dir.exists():

        csv_files = sorted(results_dir.glob("*.csv"))

        if csv_files:

            selected_csv = st.selectbox(
                "Select a results file",
                csv_files,
                format_func=lambda x: x.name
            )

            try:
                df = pd.read_csv(selected_csv)

                st.subheader(selected_csv.stem.replace("_", " ").title())

                st.write(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")

                st.dataframe(
                    df,
                    use_container_width=True
                )

                st.download_button(
                    label="Download CSV",
                    data=df.to_csv(index=False).encode("utf-8"),
                    file_name=selected_csv.name,
                    mime="text/csv"
                )

            except Exception as e:
                st.error(f"Unable to read this CSV: {e}")

        else:
            st.warning("No CSV result files found.")

    else:
        st.error("Results folder not found.")

# --------------------------------------------------
# SAVED MODELS
# --------------------------------------------------

elif page == "Saved Models":

    st.header("Saved Machine Learning Models")

    models_dir = BASE_DIR / "Models"

    if models_dir.exists():

        model_files = sorted(models_dir.glob("*.pkl"))

        if model_files:

            st.write(
                "The following trained models and preprocessing "
                "objects are available in the repository."
            )

            for model_file in model_files:

                st.markdown(f"**{model_file.name}**")

                st.download_button(
                    label=f"Download {model_file.name}",
                    data=model_file.read_bytes(),
                    file_name=model_file.name,
                    mime="application/octet-stream",
                    key=model_file.name
                )

        else:
            st.warning("No saved model files found.")

    else:
        st.error("Models folder not found.")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    "<center>Developed by Ayush Kushwaha | "
    "Labmentix AI/ML Internship Project</center>",
    unsafe_allow_html=True
)
