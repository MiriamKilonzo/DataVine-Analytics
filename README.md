# DataVine Analytics: Machine Learning Case Studies

A collection of three independent machine learning case studies, each applying a different core technique to a small, well-known dataset.

## Projects

### 1. Wine Classification
A k-Nearest Neighbors classifier trained on the Wine dataset's chemical measurements, using PCA for dimensionality reduction and GridSearchCV for hyperparameter tuning (optimal k and distance metric).

**Result:** 100% test accuracy using k=18 and Euclidean distance, after PCA reduced 13 features to 10 components (~96% variance retained).

### 2. Feed Recommendation System
A cosine-similarity-based recommender built on the Chickwts dataset, suggesting similar agricultural feed types based on their average effect on chick weight.

**Result:** Recommendations were generated using PCA (1 component) + cosine similarity as specified, alongside a raw-distance comparison that highlights a real limitation of using cosine similarity in a single dimension.

### 3. Regional Crime Pattern Analysis
K-Means and Gaussian Mixture Model clustering applied to the USArrests dataset, using selected crime-rate features and PCA to identify regional patterns.

**Result:** Both K-Means and GMM independently converged on a 2-cluster split (via corrected elbow-method and BIC analysis), with high agreement between the two methods.

## Structure

- `DataVine_Analytics.ipynb` — full analysis, organized into four parts (data preparation, k-NN classification, recommendation system, clustering)

## Tools

Python, pandas, numpy, scikit-learn, matplotlib, seaborn, [rdatasets](https://pypi.org/project/rdatasets/) (for Chickwts and USArrests)

## Setup

```bash
pip install pandas numpy scikit-learn matplotlib seaborn rdatasets
```