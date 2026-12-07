# Netflix-Movies-TV-Shows-Clustering
An Unsupervised Machine Learning project to analyse and cluster Netflix Movies and TV Shows using K-Means, Agglomerative Clustering, and DBSCAN.
# Netflix Movies & TV Shows Clustering

An Unsupervised Machine Learning project that explores and groups Netflix Movies and TV Shows based on content-related features, using clustering algorithms to identify patterns and similarities in the catalogue.

## Project Overview

This project focuses on analysing Netflix Movies and TV Shows using Exploratory Data Analysis (EDA), statistical analysis, feature engineering, and unsupervised machine learning.

The objective is to discover meaningful patterns in Netflix content and group similar titles using clustering techniques. Three clustering algorithms — K-Means, Agglomerative Clustering, and DBSCAN — are implemented, evaluated, and compared.

The project was completed as part of the **AI/ML Internship at Labmentix**.

## Problem Statement

Netflix has a large catalogue of movies and television shows with different genres, release years, durations, countries, and other attributes. Analysing this data manually can make it difficult to identify similarities and meaningful content patterns.

The goal of this project is to:

- Perform data cleaning and exploratory data analysis.
- Identify trends and patterns in Netflix content.
- Transform categorical and textual information into machine-readable features.
- Apply unsupervised learning algorithms to group similar titles.
- Evaluate and compare different clustering models.
- Interpret the resulting clusters to understand content distribution and similarities.

## Dataset

The project uses the Netflix Movies and TV Shows dataset.

| Dataset Information | Details |
|---|---|
| Total Records | 7,787 |
| Original Features | 12 |
| Movies | 5,377 |
| TV Shows | 2,410 |
| Duplicate Records | 0 |
| Features After Engineering | 16 |

**Dataset columns include:**

`show_id`, `type`, `title`, `director`, `cast`, `country`, `date_added`, `release_year`, `rating`, `duration`, `listed_in`, and `description`.

## Technologies and Libraries

- **Language:** Python
- **Environment:** Google Colab / Jupyter Notebook
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Text Processing:** TF-IDF Vectorizer
- **Dimensionality Reduction:** TruncatedSVD
- **Model Persistence:** Joblib

## Project Workflow

### 1. Data Collection and Understanding
- Loaded the Netflix dataset.
- Examined dataset dimensions, column names, and data types.
- Analysed missing values and duplicate records.

### 2. Data Cleaning and Preprocessing
- Handled missing values in relevant columns.
- Converted date-related columns into appropriate formats.
- Extracted year and month information from `date_added`.
- Separated movie duration and TV show seasons.
- Identified potential outliers using the IQR method.

### 3. Exploratory Data Analysis (EDA)
Performed visual analysis to understand:

- Movies vs. TV Shows distribution.
- Content release-year trends.
- Popular ratings and genres.
- Country-wise content distribution.
- Movie duration and TV show season patterns.
- Trends in Netflix content additions.

### 4. Statistical Analysis
Conducted hypothesis testing to investigate relationships and patterns in the dataset.

### 5. Feature Engineering and Text Processing
- Prepared numerical, categorical, and textual features.
- Applied TF-IDF vectorization to text data.
- Scaled numerical features.
- Applied TruncatedSVD for dimensionality reduction.

### 6. Model Building

Implemented three unsupervised clustering algorithms:

- K-Means Clustering
- Agglomerative Clustering
- DBSCAN

### 7. Hyperparameter Optimization and Evaluation

Evaluated the models using:

- Silhouette Score
- Davies-Bouldin Index
- Calinski-Harabasz Index

### 8. Model Interpretation
- Analysed cluster distributions.
- Compared Movies and TV Shows across clusters.
- Examined genre and release-year patterns.
- Used a Random Forest surrogate model with permutation importance to investigate the transformed features associated with K-Means cluster assignments.

### 9. Model Saving
Saved trained models and preprocessing objects using Joblib for future reuse.

## Model Performance

The following results were obtained during model evaluation.

| Algorithm / Configuration | Silhouette Score | Davies-Bouldin Index | Calinski-Harabasz Score |
|---|---:|---:|---:|
| K-Means (K=5) | 0.2890 | 1.1205 | 1987.6445 |
| Tuned K-Means (K=2) | 0.4685 | 1.0315 | 1761.6364 |
| Agglomerative (K=5) | 0.2588 | 1.1437 | 1793.27 |
| Optimized DBSCAN | 0.7268 | 0.2857 | 273.23 |

**Note:** The optimized DBSCAN metrics were calculated after excluding noise points. Its resulting clusters were highly imbalanced, with 6,190 samples in one cluster, 12 in another, and 27 noise points. Therefore, its scores should not be directly compared with scores calculated using all samples.

## Final Model Selection

**K-Means Clustering (K=5)** was selected as the final model for practical cluster interpretation and content segmentation.

Although tuned K-Means with K=2 achieved a higher Silhouette Score, K=5 was retained as the final choice to explore more detailed content groupings.

The model comparison considered not only evaluation metrics but also the usefulness and interpretability of the resulting clusters.

## Saved Model Artifacts

The project saves the following trained models and preprocessing objects:

- `netflix_kmeans_model.pkl`
- `netflix_agglomerative_model.pkl`
- `netflix_dbscan_model.pkl`
- `netflix_scaler.pkl`
- `netflix_svd.pkl`

Additional results, cluster assignments, evaluation tables, and visualizations are saved as project outputs.

## How to Run the Project

### Option 1: Google Colab

1. Open the project notebook.
2. Upload or connect the Netflix dataset.
3. Run the notebook cells sequentially.
4. Review the EDA visualizations, clustering results, and model evaluations.

### Option 2: Run Locally

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

Navigate to the project directory:

```bash
cd Netflix-Movies-TV-Shows-Clustering
```

Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the project notebook and execute the cells.

## Key Learnings

- Practical experience with unsupervised machine learning.
- Data cleaning and preprocessing of real-world datasets.
- Exploratory data analysis and statistical hypothesis testing.
- Text feature extraction using TF-IDF.
- Feature scaling and dimensionality reduction.
- Clustering model development and hyperparameter tuning.
- Model evaluation, comparison, and interpretation.
- Saving and reusing machine learning models.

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
│
├── Models/
│   ├── netflix_kmeans_model.pkl
│   ├── netflix_agglomerative_model.pkl
│   ├── netflix_dbscan_model.pkl
│   ├── netflix_scaler.pkl
│   └── netflix_svd.pkl
│
├── Results/
│
├── Documentation/
│
└── README.md
```

*The folder structure represents the intended project organisation; include only files and folders that are actually present in your repository.*

## Conclusion

This project demonstrates how unsupervised machine learning can be applied to a real-world entertainment dataset to discover similarities and patterns in content.

By combining exploratory analysis, text processing, dimensionality reduction, and multiple clustering algorithms, the project provides practical experience in building and evaluating an end-to-end machine learning workflow.

## Acknowledgement

This project was completed as part of the **Labmentix AI/ML Internship Program**.

---

**Author:** Ayush Kushwaha  
**GitHub:** [shadyyayushh](https://github.com/shadyyayushh)  
**Domain:** Artificial Intelligence & Machine Learning  
**Project:** Netflix Movies & TV Shows Clustering
