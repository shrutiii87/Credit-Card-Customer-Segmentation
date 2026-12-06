
# 💳 Credit Card Customer Segmentation

<img width="1200" height="400" alt="download" src="https://github.com/user-attachments/assets/53a5b188-1156-4d26-914c-fcb42c5937ac" />

---



This project is built on unsupervised clustering in machine learning. It covers K-Means, Agglomerative Hierarchical Clustering and DBSCAN, compares how each algorithm groups credit card holders by their spending, cash advance, payment and credit-limit behaviour, selects parameters with the elbow method, silhouette score and k-distance plots, and turns the resulting segments into business actions that help the bank decide which customers to target and how. The final scaler and K-Means model are saved with `joblib` and wrapped in a `predict_segment()` function for scoring new cardholders.

---

## 📄 Problem Statement

<tr>
<td width="60%" valign="top">
<p>A bank holds behavioural data on 8,950 credit card holders but treats them all alike, so rewards, credit-limit and collection strategies are not matched to how different customers actually use their cards..</p>

<p><strong>Clustering</strong>Clustering: group cardholders into segments with similar usage behaviour (no target column)..</p>

<p> The task is to explore and clean the data, engineer behavioural features, handle outliers and skew, scale the features, build K-Means, Hierarchical and DBSCAN models, choose their parameters, compare them using internal metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz), profile each segment, and recommend a business action and an algorithm for deployment..</p>
</td>
<td width="40%" align="center" valign="middle">

<img width="341" height="501" alt="5ee9b2b9-edaa-43f9-9960-26ddae6d0656" src="https://github.com/user-attachments/assets/b1ffac98-76b9-42b9-957c-fc781a1ce22b" />


</td>
</tr>
</table>
---

## 📂 Project Files

| 📄 File / Folder | 📌 Description |
|------------------|----------------|
| 📓 `Credit_Card_Customer_Segmentation.ipynb` | Main notebook: EDA, feature engineering, preprocessing, clustering, comparison and deployment |
| 📊 `CC_GENERAL.csv` | Credit card customer dataset (8,950 records, 18 columns) |
| 📦 `cc_scaler.pkl` | Saved `StandardScaler` fitted on the 22 final features |
| 📦 `cc_segmentation_model.pkl` | Saved final K-Means model (k = 4) |
| 📝 `report.md` | Short summary report (business problem, method, results, segments, next steps) |
| 📘 `README.md` | Project documentation and workflow guide |

---

## 🛠 Tools Used

<div>
<img src="https://img.shields.io/badge/Python-172B4D?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/Jupyter%20Notebook-244A73?style=for-the-badge&logo=jupyter&logoColor=white"/>
<img src="https://img.shields.io/badge/Pandas-315C87?style=for-the-badge&logo=pandas&logoColor=white"/>
<img src="https://img.shields.io/badge/NumPy-3B6F9C?style=for-the-badge&logo=numpy&logoColor=white"/>
<img src="https://img.shields.io/badge/scikit--learn-477FA8?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
<img src="https://img.shields.io/badge/SciPy-568DB5?style=for-the-badge&logo=scipy&logoColor=white"/>
<img src="https://img.shields.io/badge/Matplotlib-315C87?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/Seaborn-244A73?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/K--Means-172B4D?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/Hierarchical-315C87?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/DBSCAN-477FA8?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/PCA-3B6F9C?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/joblib-568DB5?style=for-the-badge&logoColor=white"/>
</div>

---

## 📷 watch the explanation 

<a href="https://drive.google.com/file/d/15vDFUJr9X7zrzNdIjUDwq5qZUcjsZ44Z/view?usp=sharing" target="_blank">
  <img src="https://img.shields.io/badge/WATCH-VIDEO-477FA8?style=for-the-badge&logo=google-drive&logoColor=white" alt="Watch Video"/>
</a>

---

## 🧬 Dataset Structure: Credit Card Customer Dataset

| Field Name | Data Type | Description | Notes |
|------------|-----------|-------------|-------|
| `CUST_ID` | Object | Unique identifier for each cardholder | Identifier only, dropped |
| `BALANCE` | Float | Balance left in the account | Capped and log-transformed |
| `BALANCE_FREQUENCY` | Float | How often the balance is updated (0–1) | Used as is |
| `PURCHASES` | Float | Total purchase amount | Capped and log-transformed |
| `ONEOFF_PURCHASES` | Float | Largest single purchases | Log-transformed |
| `INSTALLMENTS_PURCHASES` | Float | Purchases made in instalments | Log-transformed |
| `CASH_ADVANCE` | Float | Cash drawn against the card | Capped and log-transformed |
| `PURCHASES_FREQUENCY` | Float | How often purchases are made (0–1) | Used as is |
| `ONEOFF_PURCHASES_FREQUENCY` | Float | How often one-off purchases are made (0–1) | Used as is |
| `PURCHASES_INSTALLMENTS_FREQUENCY` | Float | How often instalment purchases are made (0–1) | Used as is |
| `CASH_ADVANCE_FREQUENCY` | Float | How often cash advances are taken (0–1) | Used as is |
| `CASH_ADVANCE_TRX` | Integer | Number of cash advance transactions | Used as is |
| `PURCHASES_TRX` | Integer | Number of purchase transactions | Used as is |
| `CREDIT_LIMIT` | Float | Credit limit of the card | 1 missing (median); capped and log-transformed |
| `PAYMENTS` | Float | Total payments made | Capped and log-transformed |
| `MINIMUM_PAYMENTS` | Float | Minimum payments due | 313 missing (median); log-transformed |
| `PRC_FULL_PAYMENT` | Float | Share of months paid in full (0–1) | Used as is |
| `TENURE` | Integer | Months as a cardholder (6–12) | Used as is |

**Engineered features:** `PURCHASE_UTILISATION`, `Monthly_Avg_Purchase`, `Monthly_Avg_Cash_Advance`, `Limit_Usage`, `Payment_to_Minpayment_Ratio`. This gives 22 modelling features.

---

## 🧪 Part 1: Data Loading & Exploratory Data Analysis

<img width="1200" height="400" alt="download" src="https://github.com/user-attachments/assets/e9e85f95-34b0-4f33-94f2-9c490f19924e" />


---

### 1. Load the data and inspect shape, info and missing values.

```python
df = pd.read_csv("CC GENERAL.csv")
df.info()
df.isnull().sum()
```

🎯 Insight: The dataset has 8,950 rows and 18 columns. Only `CREDIT_LIMIT` (1 missing) and `MINIMUM_PAYMENTS` (313 missing) have gaps. There are no duplicate rows.

---

### 2. Drop the identifier and impute missing values.

```python
df.drop("CUST_ID", axis=1, inplace=True)
df["CREDIT_LIMIT"] = df["CREDIT_LIMIT"].fillna(df["CREDIT_LIMIT"].median())
df["MINIMUM_PAYMENTS"] = df["MINIMUM_PAYMENTS"].fillna(df["MINIMUM_PAYMENTS"].median())
```

🎯 Insight: `CUST_ID` says nothing about behaviour. The median is used for imputation because these columns are highly skewed and the mean would be pulled up by extreme values.

---

### 3. Univariate distributions and correlation heatmap.

```python
sns.histplot(df[col], bins=30)   # log x-axis for BALANCE, PURCHASES, CASH_ADVANCE, CREDIT_LIMIT, PAYMENTS
sns.boxplot(x=df["TENURE"])
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
```

🎯 Insight: The monetary columns are strongly right-skewed. `PURCHASES` and `ONEOFF_PURCHASES` are the most correlated pair (0.92), followed by `PURCHASES_FREQUENCY` and `PURCHASES_INSTALLMENTS_FREQUENCY` (0.86) and `CASH_ADVANCE_FREQUENCY` and `CASH_ADVANCE_TRX` (0.80).

---

### 4. Customer-level analysis.

```python
df["PURCHASE_UTILISATION"] = df["PURCHASES"] / df["CREDIT_LIMIT"]
top10 = df.nlargest(10, "CASH_ADVANCE")
(df["PURCHASES"] == 0).sum()
```

🎯 Insight: **2,044 customers (22.84%) never made a purchase.** The top 10 cash-advance customers draw between 20,277 and 47,137 in cash, and their average purchases (1,691) are higher than the overall average (1,003).

---

## 🔧 Part 2: Feature Engineering & Preprocessing

<img width="1200" height="400" alt="download" src="https://github.com/user-attachments/assets/d6feae0f-bf9a-47cd-ac63-b885d935e220" />


---

### 5. Engineer behavioural features.

```python
df["Monthly_Avg_Purchase"] = df["PURCHASES"] / df["TENURE"]
df["Monthly_Avg_Cash_Advance"] = df["CASH_ADVANCE"] / df["TENURE"]
df["Limit_Usage"] = df["BALANCE"] / df["CREDIT_LIMIT"].replace(0, np.nan)
df["Payment_to_Minpayment_Ratio"] = df["PAYMENTS"] / (df["MINIMUM_PAYMENTS"] + 1)
```

🎯 Insight: Dividing by tenure makes customers with different account ages comparable. `Limit_Usage` captures credit utilisation and the payment ratio captures repayment discipline. All four are highly skewed (skewness 4.9 to 36.9).

---

### 6. Cap outliers with the IQR method.

```python
upper_limit = Q3 + 3 * IQR
df[col] = df[col].clip(upper=upper_limit)
```

| Column | Upper Cap |
|--------|-----------|
| `BALANCE` | 7,831.71 |
| `PURCHASES` | 4,321.62 |
| `CASH_ADVANCE` | 4,455.28 |
| `CREDIT_LIMIT` | 21,200.00 |
| `PAYMENTS` | 6,454.71 |

🎯 Insight: A wide 3 × IQR fence only trims the most extreme values, so genuine high-value customers are kept while distance-based algorithms are protected from a handful of huge points.

---

### 7. Log-transform the skewed monetary columns.

```python
df[monetary_columns_all] = np.log1p(df[monetary_columns_all])
```

🎯 Insight: `log1p` is applied to 10 monetary columns. It handles zeros safely and turns the long right tails into near-bell shapes.

---

### 8. Scale the features and test PCA.

```python
scaler = StandardScaler()
cc_scaled = scaler.fit_transform(features)      # shape (8950, 22)
pca = PCA(n_components=0.95)
```

🎯 Insight: K-Means, Ward linkage and DBSCAN are all distance-based, so every feature is brought to mean 0 and standard deviation 1. PCA keeps 13 components for 95.4% of the variance. Clustering uses the full 22-feature scaled data so segments stay easy to interpret.

---

## 🔵 Part 3: K-Means Clustering

<img width="1200" height="400" alt="download" src="https://github.com/user-attachments/assets/6d00c01c-c189-4bd1-afe7-4f4f83a42079" />

---

### 9. Elbow method and silhouette score for k = 2 to 10.

```python
kmeans = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
inertia_values.append(kmeans.inertia_)
silhouette_scores.append(silhouette_score(cc_scaled, labels))
```

🎯 Insight: Inertia falls smoothly from 151,746 (k = 2) to 87,917 (k = 10) with the elbow marked at k = 4. The silhouette score is highest at k = 2 (0.240) and falls to 0.201 at k = 4. k = 4 was chosen because it gives the business a more useful number of segments than a simple 2-way split.

---

### 10. Fit the final K-Means model.

```python
kmeans_final = KMeans(n_clusters=4, init="k-means++", n_init=20, max_iter=500, random_state=42)
kmeans_final.fit(cc_scaled)
```

🎯 Insight: The four clusters are well balanced: 2,848, 2,355, 2,163 and 1,584 customers.

---

### 11. Cluster profile table.

Approximate averages in original currency units, computed from the model's cluster assignments:

| Cluster | Segment | Customers | Avg Balance | Avg Purchases | Avg Cash Advance | Avg Credit Limit | Avg Payments |
|---------|---------|-----------|-------------|---------------|------------------|------------------|--------------|
| 0 | Cash-Advance Dependents | 2,355 | 2,145 | 14 | 1,923 | 3,944 | 1,611 |
| 1 | Premium Spenders | 2,163 | 1,513 | 2,744 | 57 | 5,737 | 2,622 |
| 2 | Revolving Hybrid Users | 1,584 | 3,134 | 1,138 | 2,548 | 5,491 | 2,595 |
| 3 | Low-Engagement Users | 2,848 | 250 | 424 | 25 | 3,452 | 680 |

🎯 Insight: Cluster 0 almost never purchases (84% have zero purchases) but takes cash advances often. Cluster 1 buys frequently, avoids cash advances and has the highest credit limits. Cluster 2 carries the highest balances and mixes purchases with heavy cash advances, and only 3% of its members pay in full. Cluster 3 has tiny balances and light use.

---

## 🌳 Part 4: Agglomerative Hierarchical Clustering

<img width="1200" height="400" alt="download" src="https://github.com/user-attachments/assets/dddcae79-ee45-45c6-b7d0-423ab2f93e6c" />


---

### 12. Dendrogram with Ward linkage.

```python
linkage_matrix = linkage(cc_scaled, method="ward")
dendrogram(linkage_matrix, truncate_mode="level", p=5)
```

| Cut distance | Clusters |
|--------------|----------|
| 100 | 8 |
| 150 | 3 |
| 200 | 2 |
| 250 | 2 |
| 300 | 1 |

🎯 Insight: Cutting the tree at Ward distance 150 gives 3 clusters. For a fair comparison with K-Means, 4 clusters were used when comparing linkage methods.

---

### 13. Compare linkage methods and fit the final model.

```python
for method in ["ward", "complete", "average"]:
    agg = AgglomerativeClustering(n_clusters=4, linkage=method)
```

| Linkage | Silhouette Score |
|---------|------------------|
| Ward | 0.168 |
| Complete | 0.636 |
| **Average** | **0.699** |

🎯 Insight: Average linkage has the highest silhouette, but its cluster sizes are 8,941, 6, 2 and 1. A high score here comes from isolating a few extreme customers, not from finding useful segments.

---

### 14. K-Means vs Hierarchical.

🎯 Insight: Almost all customers (8,941) fall into a single hierarchical cluster, which contains every K-Means cluster. The three tiny hierarchical clusters (9 customers in total) are outliers picked out of K-Means clusters 0 and 3.

---

## 🔴 Part 5: DBSCAN Clustering

<img width="1200" height="400" alt="download" src="https://github.com/user-attachments/assets/8e53bc6b-7717-4492-bc21-766450f0de21" />


---

### 15. k-NN distance plot to estimate eps.

```python
neighbors = NearestNeighbors(n_neighbors=5).fit(cc_scaled)
k_distances = np.sort(distances[:, 4])
knee = KneeLocator(range(1, len(k_distances) + 1), k_distances, curve="convex", direction="increasing")
```

🎯 Insight: The knee of the sorted 5th-neighbour distance curve gives eps = 3.5168.

---

### 16. Fit DBSCAN with the knee-based eps.

```python
dbscan = DBSCAN(eps=3.5168, min_samples=5, metric="euclidean")
```

🎯 Insight: DBSCAN finds **2 clusters and 61 noise points (0.68%)**. The final clusters have 8,884 and 5 customers, so the first cluster holds almost everyone.

---

### 17. Grid search over eps and min_samples.

```python
eps_values = [0.3, 0.5, 0.7, 1.0, 1.5]
min_samples_values = [3, 5, 8, 10]
```

| eps | min_samples = 3 | 5 | 8 | 10 |
|-----|-----------------|---|---|----|
| 0.3 | 0.378 | 0.269 | N/A | N/A |
| **0.5** | 0.065 | 0.147 | 0.321 | **0.387** |
| 0.7 | -0.085 | -0.076 | 0.080 | 0.119 |
| 1.0 | -0.233 | -0.089 | 0.058 | 0.105 |
| 1.5 | -0.349 | -0.200 | -0.039 | -0.097 |

🎯 Insight: The best silhouette (0.387, noise excluded) is at eps = 0.5 and min_samples = 10. Silhouette is computed on non-noise points only. N/A means the setting did not produce at least two clusters. Larger eps values merge everything into one dense mass in the 22-dimensional space.

---

## 📊 Part 6: Algorithm Comparison & Business Insights

<img width="1200" height="400" alt="download" src="https://github.com/user-attachments/assets/6cec99b8-ffb0-4f21-83cd-ec0f3dbaf44f" />


---

### 18. Internal metrics comparison.

| Algorithm | Hyperparameters | Clusters | Silhouette | Davies-Bouldin | Calinski-Harabasz | Noise % |
|-----------|-----------------|----------|------------|----------------|-------------------|---------|
| K-Means | k = 4, k-means++, n_init = 20 | 4 | 0.2006 | 1.7423 | **1,894.15** | 0 |
| Agglomerative | n_clusters = 4, average linkage | 4 | **0.6990** | **0.3477** | 146.42 | 0 |
| DBSCAN | eps = 3.5168, min_samples = 5 | 2 | 0.5418 | 0.4559 | 39.08 | 0.68 |

🎯 Insight: Agglomerative and DBSCAN look better on silhouette and Davies-Bouldin, but both place almost every customer in one cluster. K-Means has the lowest silhouette but the highest Calinski-Harabasz score and the only balanced, business-usable segments.

---

### 19. K-Means stability check.

```python
for state in [0, 7, 21, 42, 99]:
    KMeans(n_clusters=4, n_init=20, max_iter=500, random_state=state)
```

| Random State | Silhouette |
|--------------|------------|
| 0 | 0.20067 |
| 7 | 0.20065 |
| 21 | 0.20113 |
| 42 | 0.20064 |
| 99 | 0.20067 |

🎯 Insight: Mean ± std = **0.2008 ± 0.0002**. K-Means is highly stable across random seeds.

---

### 20. Targeted business recommendations.

| Customer Segment | Recommended Business Action |
|------------------|-----------------------------|
| Premium Spenders | Premium rewards, exclusive offers and higher-value benefits |
| Revolving Hybrid Users | Suitable repayment plans, balance-transfer or instalment conversion offers, and close monitoring of cash-advance exposure |
| Cash-Advance Dependents | Repayment plans, early risk monitoring and incentives to use the card for purchases |
| Low-Engagement Users | Reactivation offers, shopping discounts and usage-based rewards |

---

### 21. Recommended algorithm for deployment.

🎯 Insight: Deploy **K-Means (k = 4)**. It gives balanced, interpretable segments, is very stable across runs and scores best on Calinski-Harabasz. The higher silhouette scores of Agglomerative and DBSCAN come from isolating a few outliers, so they are better suited to outlier detection than to segmentation.

---

## 🚀 Part 7: Pipeline & Deployment

<img width="1200" height="400" alt="download" src="https://github.com/user-attachments/assets/f298b429-4b82-4227-9d3b-e5c326f24767" />


---

### 22. Save the pipeline.

```python
joblib.dump(scaler, "cc_scaler.pkl")
joblib.dump(kmeans_final, "cc_segmentation_model.pkl")
```

---

### 23. Score a new cardholder.

```python
def predict_segment(new_cardholder):
    new_data = pd.DataFrame([new_cardholder], columns=features.columns)
    scaled_data = scaler.transform(new_data)
    cluster = best_model.predict(scaled_data)[0]
    return cluster, persona_names[cluster]
```

🎯 Insight: `predict_segment()` expects the 22 features **after** capping and log transformation, because the scaler was fitted on transformed data. A production API should apply imputation, capping and `log1p` internally first.

> **Note:** The persona names in the notebook's `persona_names` dictionary (cluster 0 = "Regular Users", cluster 2 = "Cash Advance Users") differ from the data-driven names used in this README. The profile table in Part 3 shows that cluster 0 is the cash-advance-only group and cluster 2 is the revolving hybrid group.

---

## 📂 Project Workflow

1. Data Loading → Load the CSV and inspect structure
2. Cleaning → Drop `CUST_ID`, impute missing values, check duplicates
3. EDA → Histograms, boxplot, correlation heatmap, customer-level analysis
4. Feature Engineering → Monthly averages, limit usage, payment ratio
5. Preprocessing → IQR capping, `log1p`, StandardScaler, optional PCA
6. K-Means → Elbow method, silhouette score, k = 4, cluster profiles
7. Hierarchical → Dendrogram, Ward / Complete / Average linkage, comparison with K-Means
8. DBSCAN → k-distance knee, grid search, noise points
9. Comparison → Internal metrics table and K-Means stability check
10. Deployment → Save scaler and model, `predict_segment()`

---

## 🔮 Future Work

- Add trend features (month-over-month spend and balance change), merchant categories, repayment delinquency and demographics.
- Use a labelled subset (defaulters, churners, reward responders) for semi-supervised refinement of the segments.
- Serve `predict_segment()` through a real-time scoring API (for example FastAPI) and monitor segment drift.

---

## ⚙️ Installation & Setup

```bash
# clone the repository
git clone https://github.com/yourusername/credit-card-customer-segmentation.git
cd credit-card-customer-segmentation

# create an isolated environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# install dependencies
pip install pandas numpy scikit-learn scipy matplotlib seaborn kneed joblib jupyter

# launch the notebook
jupyter notebook "Credit_Card_Customer_Segmentation.ipynb"
```

---

## 🙏 Thank You

Thank you for taking the time to explore this project!
Your feedback, suggestions, and contributions are always welcome.

⭐ If you found this project helpful, don't forget to star the repository and share it with others.
