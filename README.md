# Clustering Cyclist Archetypes

🏆 **First Place Winner** - Illinois Data Science Club Data Dive Competition

A data science project that uses machine learning (DBSCAN clustering) to identify distinct cyclist archetypes from GoldenCheetah training data. The project collects real-world cycling performance data, applies unsupervised learning techniques to discover 10 distinct rider profiles, and visualizes archetype characteristics through radar charts.

## Project Structure

### Notebooks (Run in Order)

1. **`01_data_collection.ipynb`**: 
   - Fetches athlete metadata from GoldenCheetah OpenData API
   - Filters athletes by age, activity count, and activity frequency
   - Aggregates per-athlete metrics from activity data
   - Outputs: `data/rider_summary_from_json.csv`, `Preprocessed_Data/athlete_ids_filtered.csv`

2. **`02_data_cleaning_visualization.ipynb`**: 
   - Cleans and prepares data for clustering
   - Handles missing values, performs feature selection
   - Outputs: `data/df_selected.csv` (cleaned dataset ready for clustering)

3. **`03_clustering_analysis.ipynb`**: 
   - Performs DBSCAN clustering on cleaned data
   - Optimizes clustering parameters
   - Generates cluster profiles and z-scores
   - Outputs: `results/df_clustered_final.csv`, `results/cluster_zscores.csv`, `results/clustering_summary_report.json`

4. **`04_archetype_visualization.ipynb`**: 
   - Generates radar charts for each cluster archetype
   - Assigns traditional cycling archetype names (Sprinter, Climber, etc.) based on domain knowledge
   - Outputs: Radar charts saved to `radar_charts/` folder

### Helper Files

- **`preprocessing.py`**: Helper functions for data preprocessing, scaling, and dimensionality reduction

### Data Folders

- **`data/`**: Intermediate data files
  - `rider_summary_from_json.csv`: Aggregated per-athlete metrics (from data collection)
  - `df_selected.csv`: Cleaned and feature-selected dataset (from data cleaning)

- **`results/`**: Final clustering and archetype results
  - `df_clustered_final.csv`: Final dataset with cluster assignments (from clustering)
  - `cluster_zscores.csv`: Z-scores for each cluster (for archetype interpretation)
  - `cluster_distinguishing_features.csv`: Features that distinguish each cluster
  - `clustering_summary_report.json`: Summary of clustering results
  - `archetype_mapping.csv`: Archetype name mappings
  - `archetype_mapping.json`: Archetype name mappings (JSON format)

- **`radar_charts/`**: Contains all generated radar chart visualizations

- **`Preprocessed_Data/`**: Contains intermediate processed data files
  - `athlete_ids_filtered.csv`: Filtered athlete IDs from data collection

## Workflow Summary

1. **Data Collection**: Fetch and filter athlete data from GoldenCheetah OpenData API
2. **Data Cleaning**: Remove missing values, select relevant features
3. **Clustering**: Apply DBSCAN to identify distinct cyclist archetypes
4. **Visualization**: Generate radar charts and assign archetype names

## Key Features

- **No Pre-filtering of Outliers**: All athletes are kept to represent the full database; DBSCAN naturally identifies outliers
- **Domain-Driven Feature Selection**: Features selected based on cycling performance knowledge
- **Archetype Identification**: Manual interpretation of clusters using traditional cycling archetypes (Sprinter, Climber, Puncheur, etc.)
