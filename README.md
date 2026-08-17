# Customer Segmentation using Machine Learning

## Overview
This project performs customer segmentation using the Mall Customers dataset and K-Means clustering. It is designed as a professional portfolio-ready project with a modular Python codebase and an interactive Streamlit dashboard.

## Problem Statement
The objective is to identify meaningful customer segments based on demographics and spending behavior, then translate these segments into actionable marketing strategies.

## Objectives
- Load and validate the Mall Customers dataset
- Clean and preprocess the customer data
- Explore customer behavior with descriptive analysis and visualizations
- Select features, scale data, and evaluate clustering solutions
- Train K-Means to generate interpretable customer segments
- Profile segments and generate business recommendations
- Deploy an interactive Streamlit dashboard for exploration and new customer assignment

## Dataset
The dataset should be placed in the `data/` folder with the name `Mall_Customers.csv`. If the file is missing, the application and training script will prompt for the dataset location.

Expected columns:
- `CustomerID`
- `Gender`
- `Age`
- `Annual Income (k$)`
- `Spending Score (1-100)`

## Technologies
- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn, Plotly
- Streamlit
- Joblib

## Machine Learning Approach
1. Load and validate the dataset
2. Clean data, remove duplicates, and standardize categories
3. Compare segmentation feature options
4. Scale numerical and categorical features
5. Use Elbow and Silhouette analysis to choose K
6. Train K-Means clustering
7. Profile segments and produce business insights

## K Selection Methodology
The optimal number of clusters (K) is determined using a multi-method validation approach:
- **Elbow Method**: Inertia (within-cluster sum of squares) is plotted against K values (2-10). The elbow curve visualization is saved to `outputs/figures/elbow_plot.png` to identify the "elbow point" where inertia reduction diminishes.
- **Silhouette Score**: Measures cluster cohesion and separation; higher scores indicate better-defined clusters.
- **Davies-Bouldin Index**: Measures average similarity between each cluster and its most similar cluster; lower values indicate better separation.

The final K is selected by maximizing the silhouette score, with the elbow curve and Davies-Bouldin index serving as confirmation metrics. This multi-faceted approach ensures robust, interpretable customer segments.

## Project Structure
- `data/` — dataset storage
- `models/` — saved preprocessing pipeline and clustering model
- `src/` — modular data loading, preprocessing, EDA, clustering, profiling utilities
- `app.py` — Streamlit dashboard
- `train.py` — training pipeline and model serialization
- `requirements.txt` — Python package dependencies
- `README.md` — project documentation

## Setup & Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Step 1: Clone the repository
```bash
git clone <repository-url>
cd Customer\ Segmentation
```

### Step 2: Create a virtual environment
**On macOS/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**On Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**On Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

### Step 3: Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Prepare the dataset
1. Download the Mall Customers dataset (CSV format)
2. Place it in the `data/` folder
3. Ensure the filename is `Mall_Customers.csv` or update the path in the scripts
4. Verify it contains columns: `CustomerID`, `Gender`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`

### Step 5: Train the model
```bash
python train.py
```
This will:
- Load and validate the dataset
- Preprocess features (scaling, encoding)
- Evaluate K values (2-10) using elbow method and silhouette analysis
- Train K-Means with optimal K
- Save model artifacts to `models/` folder
- Export cluster profiles and assignments to `outputs/` folder
- Generate elbow curve plot

### Step 6: Launch the Streamlit dashboard
```bash
streamlit run app.py
```
The dashboard will open at `http://localhost:8501` with the following pages:
- **Overview** — KPI cards and project summary
- **Dataset Explorer** — Data preview and statistics
- **Segmentation Analysis** — 2D/3D cluster visualizations
- **Segment Profiles** — Cluster statistics and segment assignments
- **Business Insights** — Marketing recommendations per segment
- **New Customer Assignment** — Predict segment for new customer profiles

## How to Run

## Results
The project generates customer segments based on Age, Annual Income, and Spending Score. The final dashboard presents cluster visualizations, segment profiles, and business recommendations.

## Business Insights
- High-value customers are recommended for premium loyalty offers.
- Potential loyal customers benefit from targeted promotions.
- Young spenders may respond best to digital channel engagement.
- Balanced customers need broad retention campaigns.

## Troubleshooting

### "Dataset CSV not found" error
- **Solution**: Ensure `Mall_Customers.csv` is placed in the `data/` folder. Check the filename exactly matches.

### Streamlit not found
- **Solution**: Make sure you've activated the virtual environment and installed requirements:
  ```bash
  source .venv/bin/activate  # macOS/Linux
  pip install streamlit
  ```

### "Model artifacts are missing" error
- **Solution**: Run `python train.py` first to generate model files in the `models/` folder.

### Sklearn feature names warning
- **Note**: The warning "X does not have valid feature names" is a known sklearn behavior and does not affect functionality.

### Port 8501 already in use
- **Solution**: Run streamlit on a different port:
  ```bash
  streamlit run app.py --server.port 8502
  ```

## Project Outputs

After running `python train.py`, the following files are generated:

**Models (in `models/` folder):**
- `kmeans_model.pkl` — Trained K-Means clustering model
- `preprocessing_pipeline.pkl` — Data preprocessing and feature scaling pipeline
- `cluster_profile.pkl` — Segment statistics and metadata
- `kmeans_evaluation.pkl` — K-value evaluation metrics
- `feature_names.pkl` — Selected feature names
- `clustered_data.pkl` — Full dataset with cluster assignments

**Exports (in `outputs/` folder):**
- `clustered_data.csv` — Original data with assigned cluster IDs
- `cluster_profile.csv` — Segment summary (count, average age/income/spending, percentages)
- `figures/elbow_plot.png` — Elbow curve for K selection validation

## Future Improvements
- Add more data sources and behavioral features
- Compare K-Means with hierarchical or DBSCAN clustering
- Add automated dashboard upload and reporting
- Use advanced segmentation techniques such as mixture models or deep clustering
