# Netflix Movies & TV Shows Clustering

### Exploratory Data Analysis and Unsupervised Machine Learning

An end-to-end Machine Learning project that analyses Netflix Movies and TV Shows using Exploratory Data Analysis, statistical analysis, feature engineering, and unsupervised clustering algorithms.

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Unsupervised-orange)
![Scikit-learn](https://img.shields.io/badge/Scikit--Learn-ML-yellow?logo=scikitlearn)
![Status](https://img.shields.io/badge/Status-Completed-success)

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Dataset Description](#dataset-description)
- [Technologies and Libraries](#technologies-and-libraries)
- [Project Workflow](#project-workflow)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Feature Engineering and Preprocessing](#feature-engineering-and-preprocessing)
- [Machine Learning Models](#machine-learning-models)
- [Model Performance Comparison](#model-performance-comparison)
- [Final Model Selection](#final-model-selection)
- [Model Explainability](#model-explainability)
- [Project Structure](#project-structure)
- [Installation and Usage](#installation-and-usage)
- [Saved Models and Results](#saved-models-and-results)
- [Key Learnings](#key-learnings)
- [Conclusion](#conclusion)
- [Acknowledgement](#acknowledgement)
- [Author](#author)

---

## 🚀 Live Project

**Live Dashboard:** [Open Netflix Movies & TV Shows Clustering Dashboard](https://netflix-clustering-dashboard.streamlit.app/)

**GitHub Repository:** [View Source Code](https://github.com/shadyyayushh/Netflix-Movies-TV-Shows-Clustering)

**Google Colab Notebook:** [Open Project Notebook](https://colab.research.google.com/drive/1yTqpSIrVB3rpv-MB7ldaHC7wkllRxHMr?usp=drive_link)

## Project Overview

This project focuses on analysing the Netflix Movies and TV Shows catalogue using Exploratory Data Analysis (EDA), statistical hypothesis testing, feature engineering, text preprocessing, and unsupervised machine learning.

The primary objective is to discover meaningful patterns and similarities among Netflix titles and group them into clusters using different machine learning algorithms.

Three clustering algorithms were implemented and evaluated:

1. K-Means Clustering
2. Agglomerative Clustering
3. DBSCAN

The models were compared using internal clustering evaluation metrics, and the final model was selected based on practical usefulness and cluster interpretability.

**Project Type:** AI/ML Internship Project  
**Organization:** Labmentix  
**Domain:** Artificial Intelligence and Machine Learning

---

## Problem Statement

Netflix maintains a large catalogue of movies and television shows with different genres, release years, durations, countries, ratings, and descriptions.

Analysing this information manually makes it difficult to identify meaningful patterns and similarities between titles.

The objective of this project is to analyse the Netflix catalogue and apply unsupervised machine learning techniques to group similar content.

The project aims to understand content distribution, identify patterns, compare clustering algorithms, and evaluate the usefulness of different clustering configurations for catalogue segmentation and content exploration.

---

## Project Objectives

- Understand the structure and characteristics of the Netflix dataset.
- Perform data cleaning and preprocessing.
- Identify missing values, duplicates, and potential outliers.
- Conduct Exploratory Data Analysis using visualizations.
- Perform statistical hypothesis testing.
- Apply feature engineering to create meaningful numerical features.
- Process textual descriptions using TF-IDF.
- Apply dimensionality reduction using TruncatedSVD.
- Implement K-Means, Agglomerative Clustering, and DBSCAN.
- Perform hyperparameter optimization.
- Evaluate and compare clustering models.
- Interpret clusters and analyse their characteristics.
- Save trained models and preprocessing objects for future use.

---

## Dataset Description

The project uses the Netflix Movies and TV Shows dataset.

**Dataset File:** `netflix_titles.csv`

| Dataset Information | Details |
|---|---:|
| Total Records | 7,787 |
| Original Features | 12 |
| Movies | 5,377 |
| TV Shows | 2,410 |
| Duplicate Records | 0 |
| Features After Engineering | 16 |

### Dataset Features

- `show_id`
- `type`
- `title`
- `director`
- `cast`
- `country`
- `date_added`
- `release_year`
- `rating`
- `duration`
- `listed_in`
- `description`

The dataset contains information about Netflix titles, including their content type, release year, genre, duration, country, and descriptions.

**Dataset Access:** [View Dataset](Dataset/netflix_titles.csv)

---

## Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Google Colab | Development environment |
| Pandas | Data manipulation |
| NumPy | Numerical computing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning |
| TF-IDF Vectorizer | Text feature extraction |
| TruncatedSVD | Dimensionality reduction |
| SciPy | Statistical analysis |
| Joblib | Model persistence |

---

## Project Workflow

### 1. Data Collection and Understanding

- Loaded the Netflix dataset.
- Examined dataset dimensions and column names.
- Inspected data types and statistical summaries.
- Analysed missing values and duplicate records.

### 2. Data Cleaning and Preprocessing

- Handled missing values in relevant columns.
- Converted date-related columns into appropriate formats.
- Extracted year and month from `date_added`.
- Separated movie duration and TV show seasons.
- Identified potential outliers using the IQR method.

### 3. Exploratory Data Analysis

Performed visual analysis to understand:

- Movies vs TV Shows distribution.
- Content ratings.
- Release-year trends.
- Monthly and yearly content additions.
- Movie durations.
- TV show seasons.
- Popular genres.
- Country-wise content distribution.

### 4. Statistical Analysis

Conducted statistical hypothesis testing to investigate selected relationships and patterns in the Netflix dataset.

### 5. Feature Engineering and Text Processing

- Created additional numerical features.
- Processed textual descriptions.
- Applied TF-IDF vectorization.
- Scaled numerical features.
- Applied TruncatedSVD for dimensionality reduction.
- Prepared the final feature representation for clustering.

### 6. Model Building

Implemented three unsupervised machine learning algorithms:

- K-Means Clustering
- Agglomerative Clustering
- DBSCAN

### 7. Hyperparameter Optimization

Tested different clustering configurations to identify suitable parameters and improve clustering performance.

### 8. Model Evaluation

Evaluated the models using:

- Silhouette Score
- Davies-Bouldin Index
- Calinski-Harabasz Score

### 9. Model Interpretation

- Analysed cluster distributions.
- Compared content types across clusters.
- Examined genre and release-year patterns.
- Used a Random Forest surrogate model and permutation importance to investigate transformed features associated with K-Means cluster assignments.

---

## Exploratory Data Analysis

The following visualizations highlight important patterns and characteristics discovered in the Netflix dataset.

### 1. Movies and TV Shows Distribution

![Movies and TV Shows Distribution](Visualizations/03_movies_tv_shows_distribution.png)

### 2. Content Ratings Distribution

![Content Ratings Distribution](Visualizations/04_content_ratings_distribution.png)

### 3. Yearly Content Additions

![Yearly Content Additions](Visualizations/05_yearly_content_additions.png)

### 4. Monthly Content Additions

![Monthly Content Additions](Visualizations/06_monthly_content_additions.png)

### 5. Release Year Distribution

![Release Year Distribution](Visualizations/07_release_year_distribution.png)

### 6. Movie Duration Distribution

![Movie Duration Distribution](Visualizations/08_movie_duration_distribution.png)

### 7. TV Show Seasons Distribution

![TV Show Seasons Distribution](Visualizations/09_tv_show_seasons_distribution.png)

### 8. Top 10 Genres

![Top 10 Genres](Visualizations/10_top_10_genres.png)

### 9. Top 10 Countries

![Top 10 Countries](Visualizations/11_top_10_countries.png)

### 10. Content Ratings by Type

![Content Ratings by Type](Visualizations/13_content_ratings_by_type.png)

---

## Feature Engineering and Preprocessing

Feature engineering and preprocessing were performed to convert the dataset into a suitable numerical representation for machine learning.

The following techniques were used:

- Numerical feature extraction.
- Categorical feature preparation.
- Text preprocessing.
- TF-IDF vectorization.
- Feature scaling.
- Truncated Singular Value Decomposition (SVD).

### Engineered Features Correlation

![Engineered Features Correlation](Visualizations/18_engineered_features_correlation_heatmap.png)

### Transformed Numerical Feature Distributions

![Transformed Numerical Feature Distributions](Visualizations/19_transformed_numerical_feature_distributions.png)

### SVD Explained Variance

![SVD Explained Variance](Visualizations/20_svd_explained_variance.png)

---

## Machine Learning Models

### 1. K-Means Clustering

K-Means is an unsupervised clustering algorithm that partitions data points into a predefined number of clusters based on their similarity and distance from cluster centroids.

The project evaluated multiple values of K and selected a practical five-cluster configuration for the final segmentation.

**Initial K-Means (K=5):**

- Silhouette Score: 0.2890
- Davies-Bouldin Index: 1.1205
- Calinski-Harabasz Score: 1987.6445

**Tuned K-Means (K=2):**

- Silhouette Score: 0.4685
- Davies-Bouldin Index: 1.0315
- Calinski-Harabasz Score: 1761.6364

#### K-Means Evaluation Metrics

![K-Means Evaluation Metrics](Visualizations/22_kmeans_evaluation_metrics.png)

#### K-Means Hyperparameter Tuning

![K-Means Hyperparameter Tuning](Visualizations/23_kmeans_hyperparameter_tuning.png)

#### Content Type Distribution Across K-Means Clusters

![Content Type Distribution Across K-Means Clusters](Visualizations/25_content_type_distribution_across_kmeans_clusters.png)

### 2. Agglomerative Clustering

Agglomerative Clustering is a hierarchical unsupervised learning algorithm that follows a bottom-up approach. It starts with individual data points and progressively merges similar clusters.

The project used Ward linkage and evaluated different clustering configurations.

**Agglomerative Clustering (K=5):**

- Silhouette Score: 0.2588
- Davies-Bouldin Index: 1.1437
- Calinski-Harabasz Score: 1793.27

#### Agglomerative Evaluation Metrics

![Agglomerative Evaluation Metrics](Visualizations/26_agglomerative_evaluation_metrics.png)

#### Agglomerative Tuning Metrics Comparison

![Agglomerative Tuning Metrics Comparison](Visualizations/29_agglomerative_tuning_metrics_comparison.png)

### 3. DBSCAN Clustering

DBSCAN (Density-Based Spatial Clustering of Applications with Noise) is a density-based clustering algorithm that identifies groups of closely located data points while marking outliers as noise.

The project explored different values of `eps` and `min_samples` to improve clustering performance.

#### DBSCAN Evaluation Metrics

![DBSCAN Evaluation Metrics](Visualizations/30_dbscan_evaluation_metrics.png)

#### Optimized DBSCAN Evaluation Metrics

![Optimized DBSCAN Evaluation Metrics](Visualizations/32_optimized_dbscan_evaluation_metrics.png)

---

## Model Performance Comparison

The following table presents the evaluation results obtained during model development.

| Algorithm / Configuration | Silhouette Score | Davies-Bouldin Index | Calinski-Harabasz Score |
|---|---:|---:|---:|
| K-Means (K=5) | 0.2890 | 1.1205 | 1987.6445 |
| Tuned K-Means (K=2) | 0.4685 | 1.0315 | 1761.6364 |
| Agglomerative (K=5) | 0.2588 | 1.1437 | 1793.27 |
| Optimized DBSCAN | 0.7268 | 0.2857 | 273.23 |

**Important Note:** Optimized DBSCAN metrics were calculated after excluding noise points. Its resulting clusters were highly imbalanced:

- Cluster 0: 6,190 records
- Cluster 1: 12 records
- Noise points: 27 records

Therefore, its evaluation metrics should not be directly compared with models evaluated on all samples without considering the different noise-handling approach.

---

## Final Model Selection

**K-Means Clustering with K=5** was selected as the final model for practical content segmentation and cluster interpretation.

Although tuned K-Means with K=2 achieved a higher Silhouette Score, the five-cluster configuration was retained to explore more detailed content groupings.

The final selection considered:

- Clustering performance.
- Practical usefulness.
- Cluster segmentation.
- Interpretability of results.

The final model selection was based on the overall project objective rather than choosing a model solely by its highest individual evaluation metric.

---

## Model Explainability

A Random Forest surrogate model was trained to approximate the K-Means cluster assignments.

Permutation importance was used to investigate which transformed features contributed most to the surrogate model's predictions.

This provides an additional way to examine the feature representation associated with the clustering output.

The importance values refer to transformed feature dimensions and should not be interpreted directly as original Netflix dataset columns.

---

## Project Structure

```text
Netflix-Movies-TV-Shows-Clustering/
│
├── Dataset/
│   └── netflix_titles.csv
│
├── Notebook/
│   └── Netflix_Movies_TV_Shows_Clustering.ipynb
│
├── Visualizations/
│   ├── 03_movies_tv_shows_distribution.png
│   ├── 04_content_ratings_distribution.png
│   ├── 05_yearly_content_additions.png
│   ├── 06_monthly_content_additions.png
│   ├── 07_release_year_distribution.png
│   ├── 08_movie_duration_distribution.png
│   ├── 09_tv_show_seasons_distribution.png
│   ├── 10_top_10_genres.png
│   ├── 11_top_10_countries.png
│   ├── 13_content_ratings_by_type.png
│   ├── 18_engineered_features_correlation_heatmap.png
│   ├── 19_transformed_numerical_feature_distributions.png
│   ├── 20_svd_explained_variance.png
│   ├── 22_kmeans_evaluation_metrics.png
│   ├── 23_kmeans_hyperparameter_tuning.png
│   ├── 25_content_type_distribution_across_kmeans_clusters.png
│   ├── 26_agglomerative_evaluation_metrics.png
│   ├── 29_agglomerative_tuning_metrics_comparison.png
│   ├── 30_dbscan_evaluation_metrics.png
│   └── 32_optimized_dbscan_evaluation_metrics.png
│
├── Models/
│   ├── netflix_kmeans_model.pkl
│   ├── netflix_agglomerative_model.pkl
│   ├── netflix_dbscan_model.pkl
│   ├── netflix_scaler.pkl
│   └── netflix_svd.pkl
│
├── Results/
│   ├── agglomerative_cluster_assignments.csv
│   ├── agglomerative_hyperparameter_tuning.csv
│   ├── dbscan_cluster_assignments.csv
│   ├── dbscan_hyperparameter_tuning.csv
│   ├── final_model_comparison.csv
│   ├── kmeans_cluster_assignments.csv
│   └── kmeans_evaluation_comparison.csv
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/shadyyayushh/Netflix-Movies-TV-Shows-Clustering.git
```

### 2. Navigate to the Project Directory

```bash
cd Netflix-Movies-TV-Shows-Clustering
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Open the Notebook

```bash
jupyter notebook
```

Open the notebook from the `Notebook` folder and execute the cells sequentially.

### Google Colab

The project can also be accessed through Google Colab:

[Open Project Notebook in Google Colab](https://colab.research.google.com/drive/1yTqpSIrVB3rpv-MB7ldaHC7wkllRxHMr?usp=drive_link)

---

## Saved Models and Results

All trained clustering models and preprocessing objects are saved using Joblib.

### 1. Saved Machine Learning Models

| Model / File | Description | Link |
|---|---|---|
| K-Means Model | Trained K-Means clustering model | [View / Download](Models/netflix_kmeans_model.pkl) |
| Agglomerative Model | Trained Agglomerative clustering model | [View / Download](Models/netflix_agglomerative_model.pkl) |
| DBSCAN Model | Trained DBSCAN clustering model | [View / Download](Models/netflix_dbscan_model.pkl) |
| Scaler | Numerical feature scaling object | [View / Download](Models/netflix_scaler.pkl) |
| SVD | Dimensionality reduction object | [View / Download](Models/netflix_svd.pkl) |

**Models Folder:** [Explore All Saved Models](Models/)

### 2. Clustering Results

| Result File | Description | Link |
|---|---|---|
| K-Means Cluster Assignments | Cluster labels generated by K-Means | [View CSV](Results/kmeans_cluster_assignments.csv) |
| K-Means Evaluation Comparison | K-Means evaluation results | [View CSV](Results/kmeans_evaluation_comparison.csv) |
| Agglomerative Cluster Assignments | Agglomerative cluster labels | [View CSV](Results/agglomerative_cluster_assignments.csv) |
| Agglomerative Hyperparameter Tuning | Agglomerative tuning results | [View CSV](Results/agglomerative_hyperparameter_tuning.csv) |
| DBSCAN Cluster Assignments | DBSCAN cluster labels | [View CSV](Results/dbscan_cluster_assignments.csv) |
| DBSCAN Hyperparameter Tuning | DBSCAN tuning results | [View CSV](Results/dbscan_hyperparameter_tuning.csv) |
| Final Model Comparison | Comparison of clustering models | [View CSV](Results/final_model_comparison.csv) |

**Results Folder:** [Explore All Results](Results/)

### 3. Other Project Resources

- [Open Complete Jupyter Notebook](Notebook/Netflix_Movies_TV_Shows_Clustering.ipynb)
- [Explore All Visualizations](Visualizations/)
- [View Dataset](Dataset/netflix_titles.csv)
- [Open Google Colab Notebook](https://colab.research.google.com/drive/1yTqpSIrVB3rpv-MB7ldaHC7wkllRxHMr?usp=drive_link)

---

## Key Learnings

Through this project, I gained practical experience in:

- Working with real-world datasets.
- Data cleaning and preprocessing.
- Exploratory Data Analysis.
- Statistical hypothesis testing.
- Feature engineering.
- Text preprocessing using TF-IDF.
- Dimensionality reduction using TruncatedSVD.
- Unsupervised machine learning.
- K-Means, Agglomerative Clustering, and DBSCAN.
- Hyperparameter optimization.
- Clustering evaluation and comparison.
- Model explainability.
- Saving and reusing trained machine learning models.
- Organising and documenting an end-to-end ML project.

---

## Conclusion

This project demonstrates the application of unsupervised machine learning to a real-world entertainment catalogue.

By combining exploratory data analysis, statistical testing, text feature extraction, dimensionality reduction, and multiple clustering algorithms, the project identifies patterns and similarities among Netflix Movies and TV Shows.

The comparison of K-Means, Agglomerative Clustering, and DBSCAN provided practical insights into clustering performance, cluster distribution, and model selection.

K-Means with five clusters was selected as the final practical model for content segmentation and interpretation.

This project provided valuable hands-on experience in developing and evaluating an end-to-end machine learning workflow.

---

## Acknowledgement

This project was completed as part of the **Labmentix AI/ML Internship Program**.

I would like to thank the Labmentix team and mentors for the learning opportunity, guidance, and practical exposure to machine learning concepts and real-world project development.

---

## Author

**Ayush Kushwaha**

- GitHub: [@shadyyayushh](https://github.com/shadyyayushh)
- Project Repository: [Netflix Movies & TV Shows Clustering](https://github.com/shadyyayushh/Netflix-Movies-TV-Shows-Clustering)
- Domain: Artificial Intelligence & Machine Learning

---

<p align="center">
  <b>If you find this project interesting, consider giving the repository a ⭐</b>
</p>
