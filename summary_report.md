# Credit Card Customer Segmentation: Summary Report


## 1. Business problem and dataset

<img width="2640" height="864" alt="939767231_29373830578937906_7850245217968133479_n" src="https://github.com/user-attachments/assets/7233631c-b153-4ecd-910a-4a81651e64bb" />


---

The bank wants to know how its cardholders actually use their cards, so that rewards, credit-limit and collections strategies can be targeted instead of one-size-fits-all. The dataset has **8,950 cardholders and 17 behavioural variables**: balance, purchases, cash advances, payments, credit limit, tenure and several frequency measures. Data quality was good: no duplicates, one missing `CREDIT_LIMIT` and 313 missing `MINIMUM_PAYMENTS` (median-imputed). **22.8% of customers never made a purchase**.

## 2. Feature engineering and preprocessing



---

I added four behavioural features: `Monthly_Avg_Purchase` and `Monthly_Avg_Cash_Advance` (spend divided by tenure, so customers with different account ages are comparable), `Limit_Usage` (balance ÷ credit limit, a utilisation/risk signal) and `Payment_to_Minpayment_Ratio` (repayment discipline). `PURCHASE_UTILISATION` (purchases ÷ limit) was also added.

The monetary fields were heavily right-skewed (skewness up to 37), and distance-based clustering would be dominated by a few extreme customers. I therefore **capped five core columns at Q3 + 3·IQR, applied `log1p` to ten monetary columns, and standardised all 22 features** (mean 0, std 1). PCA (13 components, 95% variance) was explored, but clustering used the full scaled data for interpretability.

## 3. Algorithm performance

| Algorithm | Clusters | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---|---|---|---|
| K-Means (k=4) | 4 | 0.201 | 1.742 | **1,894** |
| Agglomerative (average) | 4 | **0.699** | **0.348** | 146 |
| DBSCAN (eps=3.52, min_samples=5) | 2 (+0.7% noise) | 0.542 | 0.456 | 39 |

Agglomerative linkage scored best on silhouette and Davies-Bouldin, but this **did not match business intuition**. Its clusters have 8,941, 6, 2 and 1 customers, so it only isolates outliers. DBSCAN behaves the same way (8,884 customers in one cluster, 5 in the other). K-Means has the weakest silhouette, but the highest Calinski-Harabasz score, balanced segments, and very stable results (silhouette 0.2008 ± 0.0002 across five seeds). I chose **K-Means (k=4)**. Silhouette peaked at k=2 (0.240), but four segments are more useful to the business.

## 4. Cardholder segments (K-Means)

- **Premium Spenders (24%):** Highest limits and the most purchases (about 2,700 on average), with frequent one-off and instalment buying. They barely use cash advances, and about a quarter pay in full.
- **Revolving Hybrid Users (18%):** Highest balances (about 3,100) and the lowest full-payment rate (3%). They combine regular purchases (about 1,100) with large cash advances (about 2,500) and carry debt.
- **Cash-Advance Dependents (26%):** They almost never purchase (84% have zero purchases) but borrow cash often (about 1,900 on average), with roughly 60% limit utilisation. This is the highest-risk, interest-generating group.
- **Low-Engagement Users (32%):** Tiny balances (about 250), modest purchases (about 420), no cash advances, and 26% pay in full. They are low risk but under-using the card.

## 5. Next steps
- **More features:** Add trend features (month-over-month spend and balance change), merchant categories, repayment delinquency and demographics, so segments reflect behaviour over time rather than one snapshot.
- **Semi-supervised refinement:** Use a labelled subset (known defaulters, churners or reward-responders) to validate and tune segments. Alternatively, train a classifier on the K-Means labels to sharpen the boundaries.
- **Real-time scoring API:** Wrap `predict_segment()` and the saved `cc_scaler.pkl` and `cc_segmentation_model.pkl` in a FastAPI service. It should take raw inputs and apply the same imputation, capping and log transforms internally, and the segments should be monitored for drift and retrained periodically.
