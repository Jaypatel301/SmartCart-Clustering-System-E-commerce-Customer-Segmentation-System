# SmartCart Clustering System |E-commerce Customer segmentation

## Problem Statement

SmartCart is an e-commerce platform seeking to replace generic marketing strategies with customer segmentation. This project uses unsupervised machine learning to discover customer groups based on demographics, spending, purchasing frequency, engagement and loyalty-related indicators. The goal is to support personalized marketing and retention strategies.

## Dataset

The original CSV contains 2,240 customer records and 22 attributes. Income has 24 missing values; the other columns have no missing values.

| Feature group | Attributes |
|---|---|
| Demographics | ID, Year_Birth, Education, Marital_Status, Income, Kidhome, Teenhome, Dt_Customer |
| Spending | MntWines, MntFruits, MntMeatProducts, MntFishProducts, MntSweetProducts, MntGoldProds |
| Purchase frequency | NumDealsPurchases, NumWebPurchases, NumCatalogPurchases, NumStorePurchases, NumWebVisitsMonth |
| Engagement and feedback | Recency, Complain, Response |

## Tools and Technologies

Python, Pandas, Matplotlib, Seaborn, Scikit-learn, Kneed and Jupyter Notebook.

## Steps Followed

1. Loaded the customer CSV using Pandas and inspected its shape and sample records.
2. Replaced missing Income values with the median income.
3. Engineered Age (`2026 - Year_Birth`), Customer_Tenure_Days (latest enrollment date minus customer enrollment date), Total_Spending (sum of six spending columns), and Total_Children (Kidhome + Teenhome).
4. Consolidated education into Undergraduate, Graduate and Postgraduate; mapped marital status into Alone and Partner using the notebook's category mapping.
5. Dropped ID and original columns replaced by engineered features.
6. Explored relationships with pair plots and removed records with Age >= 90 or Income >= 600,000. The resulting dataset contains 2,236 customers.
7. Created a correlation heatmap for numeric features.
8. Applied OneHotEncoder to Education and Living_With, producing 18 features.
9. Standardized features using StandardScaler.
10. Applied PCA with two components for visualization and three components for subsequent clustering. The first two components explain approximately 34.55% of variance.
11. Tested K-Means for k = 1 to 10, collected within-cluster sum of squares (WCSS), and used KneeLocator to identify an elbow at k = 4.
12. Applied K-Means with four clusters to the three-component PCA representation.
13. Applied AgglomerativeClustering with four clusters and Ward linkage to the same PCA representation.
14. Used agglomerative labels for cluster characterization, customer counts, income/spending plots and group-wise feature means.

## Visualizations

### Pairplot

<img width="1476" height="1476" alt="pairplot" src="https://github.com/user-attachments/assets/0d33c690-e0ad-498e-994f-252be29f6d74" />

### Correlation Heatmap

<img width="785" height="659" alt="correlation-heatmap" src="https://github.com/user-attachments/assets/849c51f2-3c29-415d-a4a0-13bdc444db78" />

### Pca 2D

<img width="546" height="416" alt="pca-2d" src="https://github.com/user-attachments/assets/89212b94-b911-417e-ae7d-121541944f47" />

### Pca 3D

<img width="491" height="502" alt="pca-3d" src="https://github.com/user-attachments/assets/4395013c-a254-4c54-9beb-9f1e4de1ad66" />

### Elbow Method

<img width="589" height="432" alt="elbow-method" src="https://github.com/user-attachments/assets/dc0ee226-282b-49d8-96b0-a1a12cf956e4" />

### Kmeans Clusters

<img width="491" height="482" alt="kmeans-clusters" src="https://github.com/user-attachments/assets/52510ee4-4990-4b46-b2f5-6a335beceae7" />

### Agglomerative Clusters

<img width="491" height="482" alt="agglomerative-clusters" src="https://github.com/user-attachments/assets/0c2310db-6c16-4fd0-a910-928ae6596253" />

### Cluster Count

<img width="571" height="432" alt="cluster-count" src="https://github.com/user-attachments/assets/80d461fd-f4b5-4b3f-b698-130334c9a4ab" />

### Income Spending

<img width="598" height="433" alt="income-spending" src="https://github.com/user-attachments/assets/b44781c6-0627-416b-a3c1-06a1502301d5" />

## Cluster Characterization

The following results are from the saved notebook's agglomerative cluster summary. Labels are arbitrary identifiers.

| Cluster | Mean income | Mean spending | Mean web visits/month | Response rate | Mean children |
|---|---:|---:|---:|---:|---:|
| 0 | 39,680.58 | 221.96 | 6.31 | 7.62% | 1.24 |
| 1 | 72,808.45 | 1,236.59 | 3.58 | 16.67% | 0.51 |
| 2 | 36,960.14 | 165.70 | 6.66 | 14.19% | 1.27 |
| 3 | 70,722.68 | 1,190.39 | 3.73 | 32.01% | 0.46 |

## Key Insights and Potential Business Applications

- Cluster 0: Lower-spending customers with frequent web visits and the lowest recorded response rate; test targeted offers.
- Cluster 1: Highest average income and spending; consider loyalty and premium offers.
- Cluster 2: Lowest average spending and highest web visit frequency; investigate conversion barriers.
- Cluster 3: High spending and highest recorded response rate; consider personalized campaigns.

These are descriptive interpretations, not validated predictions of churn or future campaign response. Response was included in the clustering features.

## Evaluation and Limitations

The elbow method and visualizations support exploratory selection of four clusters. The notebook does not report silhouette, Davies-Bouldin or Calinski-Harabasz scores, so it does not establish which algorithm performs better. The final K-Means model does not set a random seed, so its results may vary across runs. Age uses a fixed 2026 reference year, whereas tenure uses the latest enrollment date. Future improvements include quantitative cluster validation, stability analysis and consistent reference dates.

## Project Structure

```text
SmartCart-Clustering-System/
├── README.md
├── SmartCart_Clustering.ipynb
├── smartcart_customers.csv
├── requirements.txt
└── images/
    └── average-spending-by-cluster.png  # Additional chart
```

## Skills Demonstrated

Data preprocessing, feature engineering, exploratory data analysis, categorical encoding, feature scaling, dimensionality reduction, K-Means, hierarchical clustering, cluster profiling and business interpretation.



## Average Customer Spending by Cluster

<img width="1929" height="849" alt="average-spending-by-cluster" src="https://github.com/user-attachments/assets/df84f260-04e9-4eec-83a2-aef5bdad3589" />

Cluster 1 has the highest average spending (1,236.59), followed by Cluster 3 (1,190.39). Clusters 0 (221.96) and 2 (165.70) represent lower-spending segments.
