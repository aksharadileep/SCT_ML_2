# 🎯 Customer Segmentation using K-Means Clustering

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-red.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.7+-orange.svg)

---

## 📋 Project Overview

This project implements a **K-Means Clustering Algorithm** to segment customers of a retail store based on their purchase history using the **Mall Customer Dataset**.

**Task:** SCT_ML_2  
**Track:** Machine Learning Internship

---

## 👩‍💻 Author

**Akshara Dileep**

- 📧 Email: aksharadileep16@gmail.com  
- 🔗 GitHub: https://github.com/aksharadileep  
- 🔗 LinkedIn: https://linkedin.com/in/akshara-dileep-005-

---

## 📊 Dataset Information

| Property | Value |
|----------|-------|
| Source | Mall Customer Dataset |
| Total Customers | 200 |
| Features | CustomerID, Gender, Age, Annual Income, Spending Score |

---

## 📈 Exploratory Data Analysis (EDA)

![EDA Analysis](eda_analysis.png)

*Complete EDA showing Age Distribution, Income Distribution, Spending Score Distribution, and Gender Distribution*

---

## 🔍 Finding Optimal Number of Clusters

![Optimal K Analysis](optimal_k_analysis.png)

*Elbow Method and Silhouette Score analysis to determine K=5 as optimal*

### Silhouette Scores:

| K | Silhouette Score |
|---|-----------------|
| 2 | 0.321 |
| 3 | 0.467 |
| 4 | 0.494 |
| **5** | **0.555** ✓ |
| 6 | 0.540 |

---

## 🎨 Customer Segmentation Results

### Cluster Visualization

![Customer Clusters](customer_clusters.png)

*5 distinct customer segments based on Annual Income vs Spending Score*

### Cluster Distribution

![Cluster Distribution](cluster_distribution.png)

*Distribution of 200 customers across 5 clusters*

### Boxplot Analysis

![Boxplot Analysis](cluster_boxplots.png)

*Income and Spending Score distribution patterns across clusters*

---

## 📊 Cluster Profiles

| Cluster | Name | Count | Avg Income | Avg Spending | Strategy |
|---------|------|-------|------------|--------------|----------|
| **0** | Standard Customers | 81 (40.5%) | $55k | 50 | Upselling & Cross-selling |
| **1** | Premium Spenders | 39 (19.5%) | $87k | 82 | VIP Programs & Exclusive Offers |
| **2** | Aspiring Spenders | 22 (11.0%) | $26k | 79 | Engagement Campaigns |
| **3** | Careful Spenders | 35 (17.5%) | $88k | 17 | Value-based Marketing |
| **4** | Budget Customers | 23 (11.5%) | $26k | 21 | Economy Products |

---

## 📈 Statistical Summary

| Cluster | Customers | Avg Age | Avg Income | Avg Spending | % |
|---------|-----------|---------|------------|--------------|---|
| Cluster 0 | 81 | 42.7 | $55k | 50 | 40.5% |
| Cluster 1 | 39 | 32.7 | $87k | 82 | 19.5% |
| Cluster 2 | 22 | 25.3 | $26k | 79 | 11.0% |
| Cluster 3 | 35 | 41.1 | $88k | 17 | 17.5% |
| Cluster 4 | 23 | 45.2 | $26k | 21 | 11.5% |

---

## 💼 Business Recommendations

### 1. 💎 Premium Spenders (Cluster 1)
- Exclusive premium products and VIP loyalty programs  
- Personalized shopping experiences  
- Early access to new collections  

### 2. 🛡️ Careful Spenders (Cluster 3)
- Targeted discount campaigns and bundle offers  
- Cashback and reward programs  
- Value-for-money product showcases  

### 3. 🎯 Aspiring Spenders (Cluster 2)
- Social media engagement campaigns  
- Installment payment options  
- Aspirational marketing content  

### 4. 💰 Budget Customers (Cluster 4)
- Economy product categories  
- Cost-saving deals and basic packages  
- Value and affordability focus  

### 5. 📊 Standard Customers (Cluster 0)
- Upselling and cross-selling opportunities  
- Loyalty rewards and satisfaction programs  
- Gradual product upgrades  

---

## 🚀 How to Run

```bash
# Clone repository
git clone https://github.com/aksharadileep/SCT_ML_2.git
cd SCT_ML_2

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn plotly

# Run analysis
python customer_segmentation.py

# View dashboard
open CUSTOMER_SEGMENTATION_DASHBOARD.html
```

---

## 📁 Project Files

```
SCT_ML_2/
├── data/Mall_Customers.csv
├── customer_segmentation.py
├── dashboard_generator.py
├── CUSTOMER_SEGMENTATION_DASHBOARD.html
├── customer_segments_results.csv
├── cluster_statistics.csv
├── eda_analysis.png
├── optimal_k_analysis.png
├── customer_clusters.png
├── cluster_distribution.png
├── cluster_boxplots.png
└── README.md
```

---

## 🎯 Key Achievements

- ✅ Optimal K=5 identified using Elbow Method  
- ✅ Silhouette Score: 0.555 (Excellent cluster separation)  
- ✅ 5 distinct customer segments with actionable insights  
- ✅ Interactive dashboard for visualization  
- ✅ Business recommendations for each segment  

---

## 📄 License

This project is part of the Machine Learning Internship at SkillCraft Technology.

---

## 📞 Contact

**Akshara P D**

- 📧 aksharadileep16@gmail.com  
- 🔗 https://github.com/aksharadileep  
- 🔗 https://linkedin.com/in/akshara-dileep-005-