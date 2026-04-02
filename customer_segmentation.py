# dashboard_generator.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
import os
import base64
from io import BytesIO

warnings.filterwarnings('ignore')

print("="*80)
print("🎯 CUSTOMER SEGMENTATION DASHBOARD GENERATOR")
print("="*80)

# Load data
df = pd.read_csv('data/Mall_Customers.csv')
df.columns = df.columns.str.strip()
df.rename(columns={
    'Annual Income (k$)': 'Annual_Income',
    'Spending Score (1-100)': 'Spending_Score'
}, inplace=True)

# Perform clustering
features = ['Annual_Income', 'Spending_Score']
X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Find optimal K (using K=5 based on your results)
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Calculate statistics
cluster_stats = df.groupby('Cluster').agg({
    'CustomerID': 'count',
    'Age': 'mean',
    'Annual_Income': 'mean',
    'Spending_Score': 'mean'
}).round(2)
cluster_stats.columns = ['Count', 'Avg_Age', 'Avg_Income', 'Avg_Spending']
cluster_stats['Percentage'] = (cluster_stats['Count'] / len(df) * 100).round(1)

# Silhouette score
kmeans_test = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
kmeans_test.fit(X_scaled)
silhouette_avg = silhouette_score(X_scaled, kmeans_test.labels_)

print(f"✅ Data loaded: {len(df)} customers")
print(f"✅ Clustering completed: {optimal_k} clusters")
print(f"✅ Silhouette Score: {silhouette_avg:.3f}")

# Convert plots to base64 for embedding
def fig_to_base64(fig):
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode()

# Create EDA plots
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

axes[0,0].hist(df['Age'], bins=20, color='skyblue', edgecolor='black')
axes[0,0].set_title('Age Distribution', fontweight='bold')
axes[0,0].axvline(df['Age'].mean(), color='red', linestyle='--')

axes[0,1].hist(df['Annual_Income'], bins=20, color='lightgreen', edgecolor='black')
axes[0,1].set_title('Annual Income Distribution', fontweight='bold')
axes[0,1].axvline(df['Annual_Income'].mean(), color='red', linestyle='--')

axes[1,0].hist(df['Spending_Score'], bins=20, color='lightcoral', edgecolor='black')
axes[1,0].set_title('Spending Score Distribution', fontweight='bold')
axes[1,0].axvline(df['Spending_Score'].mean(), color='red', linestyle='--')

gender_counts = df['Gender'].value_counts()
axes[1,1].pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%')
axes[1,1].set_title('Gender Distribution', fontweight='bold')

plt.tight_layout()
eda_base64 = fig_to_base64(fig)
plt.close()

# Create clusters scatter plot
fig, ax = plt.subplots(figsize=(10, 8))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
for i in range(optimal_k):
    cluster_data = df[df['Cluster'] == i]
    ax.scatter(cluster_data['Annual_Income'], cluster_data['Spending_Score'],
               c=colors[i], label=f'Cluster {i}', s=80, alpha=0.7, edgecolors='black')
ax.set_xlabel('Annual Income (k$)')
ax.set_ylabel('Spending Score (1-100)')
ax.set_title('Customer Segments - K-Means Clustering')
ax.legend()
ax.grid(True, alpha=0.3)
scatter_base64 = fig_to_base64(fig)
plt.close()

# Create cluster distribution bar chart
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(cluster_stats.index, cluster_stats['Count'], color=colors, edgecolor='black')
ax.set_xlabel('Cluster')
ax.set_ylabel('Number of Customers')
ax.set_title('Customer Distribution Across Clusters')
for bar, count in zip(bars, cluster_stats['Count']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
            f'{int(count)}', ha='center', va='bottom', fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
bar_base64 = fig_to_base64(fig)
plt.close()

# Create boxplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
df.boxplot(column='Annual_Income', by='Cluster', ax=ax1)
ax1.set_title('Income Distribution by Cluster')
df.boxplot(column='Spending_Score', by='Cluster', ax=ax2)
ax2.set_title('Spending Distribution by Cluster')
plt.suptitle('')
boxplot_base64 = fig_to_base64(fig)
plt.close()

print("✅ All visualizations converted")

# Create the HTML Dashboard
html_content = f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Customer Segmentation Dashboard | SCT_ML_2</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }}
        .container {{ max-width: 1400px; margin: 0 auto; }}
        
        .header {{
            background: white;
            border-radius: 15px;
            padding: 30px;
            margin-bottom: 25px;
            text-align: center;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }}
        .header h1 {{ color: #667eea; font-size: 2.5em; margin-bottom: 10px; }}
        .header p {{ color: #666; font-size: 1.1em; }}
        .badge {{
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white;
            padding: 5px 15px;
            border-radius: 20px;
            display: inline-block;
            margin-top: 10px;
        }}
        
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 20px;
            margin-bottom: 25px;
        }}
        .stat-card {{
            background: white;
            border-radius: 15px;
            padding: 20px;
            text-align: center;
            transition: transform 0.3s;
            cursor: pointer;
        }}
        .stat-card:hover {{ transform: translateY(-5px); }}
        .stat-card h3 {{ color: #667eea; font-size: 0.9em; margin-bottom: 10px; }}
        .stat-number {{ font-size: 2.5em; font-weight: bold; color: #333; }}
        
        .grid-2 {{
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 25px;
            margin-bottom: 25px;
        }}
        .card {{
            background: white;
            border-radius: 15px;
            padding: 20px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }}
        .card h2 {{
            color: #667eea;
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 2px solid #667eea;
        }}
        .card img {{ width: 100%; border-radius: 10px; }}
        
        .profile-card {{
            background: #f8f9fa;
            padding: 15px;
            margin: 10px 0;
            border-radius: 10px;
            border-left: 4px solid;
        }}
        .profile-card strong {{ font-size: 1.1em; }}
        
        table {{
            width: 100%;
            border-collapse: collapse;
        }}
        th {{
            background: #667eea;
            color: white;
            padding: 12px;
        }}
        td {{
            padding: 10px;
            text-align: center;
            border-bottom: 1px solid #ddd;
        }}
        tr:hover {{ background: #f5f5f5; }}
        
        .recommendations {{
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white;
            padding: 25px;
            border-radius: 15px;
            margin-top: 25px;
        }}
        .recommendations h3 {{ margin-bottom: 15px; font-size: 1.5em; }}
        .recommendations ul {{ list-style: none; padding-left: 0; }}
        .recommendations li {{
            padding: 10px 0;
            padding-left: 30px;
            position: relative;
        }}
        .recommendations li:before {{
            content: "★";
            position: absolute;
            left: 0;
            font-weight: bold;
        }}
        
        .footer {{
            text-align: center;
            color: white;
            margin-top: 25px;
            padding: 20px;
            background: rgba(0,0,0,0.3);
            border-radius: 15px;
        }}
        
        @media (max-width: 768px) {{
            .stats-grid {{ grid-template-columns: repeat(2, 1fr); }}
            .grid-2 {{ grid-template-columns: 1fr; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎯 Customer Segmentation Dashboard</h1>
            <p>K-Means Clustering Analysis | Mall Customer Dataset</p>
            <div class="badge">Task SCT_ML_2 | Machine Learning Internship</div>
        </div>
        
        <!-- Stats Cards -->
        <div class="stats-grid">
            <div class="stat-card">
                <h3>Total Customers</h3>
                <div class="stat-number">{len(df)}</div>
            </div>
            <div class="stat-card">
                <h3>Customer Segments</h3>
                <div class="stat-number">{optimal_k}</div>
            </div>
            <div class="stat-card">
                <h3>Optimal K Value</h3>
                <div class="stat-number">{optimal_k}</div>
            </div>
            <div class="stat-card">
                <h3>Silhouette Score</h3>
                <div class="stat-number">{silhouette_avg:.3f}</div>
            </div>
        </div>
        
        <!-- EDA Visualizations -->
        <div class="card" style="margin-bottom: 25px;">
            <h2>📊 Exploratory Data Analysis</h2>
            <img src="data:image/png;base64,{eda_base64}" alt="EDA Analysis">
        </div>
        
        <!-- Main Visualizations -->
        <div class="grid-2">
            <div class="card">
                <h2>🔍 Customer Segments</h2>
                <img src="data:image/png;base64,{scatter_base64}" alt="Customer Clusters">
            </div>
            <div class="card">
                <h2>📈 Cluster Distribution</h2>
                <img src="data:image/png;base64,{bar_base64}" alt="Cluster Distribution">
            </div>
        </div>
        
        <!-- Boxplots -->
        <div class="card" style="margin-bottom: 25px;">
            <h2>📊 Distribution Analysis by Cluster</h2>
            <img src="data:image/png;base64,{boxplot_base64}" alt="Boxplot Analysis">
        </div>
        
        <!-- Cluster Profiles and Statistics -->
        <div class="grid-2">
            <div class="card">
                <h2>💡 Cluster Profiles</h2>
                <div id="profiles"></div>
            </div>
            <div class="card">
                <h2>📋 Detailed Statistics</h2>
                <div id="stats-table"></div>
            </div>
        </div>
        
        <!-- Business Recommendations -->
        <div class="recommendations">
            <h3>💼 Business Recommendations</h3>
            <ul>
                <li><strong>Cluster 0 (Standard Customers):</strong> Focus on upselling and cross-selling opportunities. Maintain satisfaction with loyalty programs.</li>
                <li><strong>Cluster 1 (Premium Spenders):</strong> Offer exclusive premium products, VIP services, and personalized marketing campaigns.</li>
                <li><strong>Cluster 2 (Aspiring Spenders):</strong> Implement engagement campaigns, installment plans, and aspirational marketing strategies.</li>
                <li><strong>Cluster 3 (Careful Spenders):</strong> Target with value-based marketing, discount offers, and bundle deals.</li>
                <li><strong>Cluster 4 (Budget Customers):</strong> Focus on economy products, basic service packages, and cost-effective solutions.</li>
            </ul>
        </div>
        
        <div class="footer">
            <p>Built with Python, Scikit-learn, Matplotlib, Seaborn | Machine Learning Project</p>
            <p>Task: SCT_ML_2 - Customer Segmentation using K-Means Clustering</p>
            <p style="margin-top: 10px;">📊 All visualizations are interactive and based on real Mall Customer Dataset</p>
        </div>
    </div>
    
    <script>
        // Cluster Profiles Data
        const clusterProfiles = {{
            0: "Standard Customers - Average income ({cluster_stats.loc[0, 'Avg_Income']:.0f}k$) & spending ({cluster_stats.loc[0, 'Avg_Spending']:.0f})",
            1: "Premium Spenders - High income ({cluster_stats.loc[1, 'Avg_Income']:.0f}k$) & high spending ({cluster_stats.loc[1, 'Avg_Spending']:.0f})",
            2: "Aspiring Spenders - Low income ({cluster_stats.loc[2, 'Avg_Income']:.0f}k$) but high spending ({cluster_stats.loc[2, 'Avg_Spending']:.0f})",
            3: "Careful Spenders - High income ({cluster_stats.loc[3, 'Avg_Income']:.0f}k$) but low spending ({cluster_stats.loc[3, 'Avg_Spending']:.0f})",
            4: "Budget Customers - Low income ({cluster_stats.loc[4, 'Avg_Income']:.0f}k$) & low spending ({cluster_stats.loc[4, 'Avg_Spending']:.0f})"
        }};
        
        const colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'];
        let profilesHtml = '';
        for (let i = 0; i < 5; i++) {{
            profilesHtml += `<div class="profile-card" style="border-left-color: ${{colors[i]}}">
                                <strong>Cluster ${{i}}: ${{clusterProfiles[i].split(' - ')[0]}}</strong><br>
                                <small>${{clusterProfiles[i].split(' - ')[1]}}</small>
                                <br><span style="color: #666;">📊 {int(cluster_stats.loc[i, 'Count'])} customers ({cluster_stats.loc[i, 'Percentage']:.1f}%)</span>
                            </div>`;
        }}
        document.getElementById('profiles').innerHTML = profilesHtml;
        
        // Statistics Table
        const statsData = {cluster_stats.to_dict('records')};
        let statsHtml = '<table><thead><tr><th>Cluster</th><th>Customers</th><th>Avg Age</th><th>Avg Income</th><th>Avg Spending</th><th>%</th></tr></thead><tbody>';
        for (let i = 0; i < statsData.length; i++) {{
            statsHtml += `<tr>
                <td><strong>Cluster ${{i}}</strong></td>
                <td>${{statsData[i]['Count']}}</td>
                <td>${{statsData[i]['Avg_Age'].toFixed(1)}}</td>
                <td>$${{statsData[i]['Avg_Income'].toFixed(0)}}k</td>
                <td>${{statsData[i]['Avg_Spending'].toFixed(0)}}</td>
                <td>${{statsData[i]['Percentage'].toFixed(1)}}%</td>
            </tr>`;
        }}
        statsHtml += '</tbody></table>';
        document.getElementById('stats-table').innerHTML = statsHtml;
    </script>
</body>
</html>
'''

# Save the dashboard
with open('CUSTOMER_SEGMENTATION_DASHBOARD.html', 'w', encoding='utf-8') as f:
    f.write(html_content)

print("\n" + "="*80)
print("✅ DASHBOARD CREATED SUCCESSFULLY!")
print("="*80)
print("\n📁 File saved: CUSTOMER_SEGMENTATION_DASHBOARD.html")
print("\n🚀 To view your dashboard:")
print("   1. Double-click on 'CUSTOMER_SEGMENTATION_DASHBOARD.html'")
print("   2. Or open it in any web browser")
print("\n📊 Dashboard includes:")
print("   • All EDA visualizations")
print("   • Cluster scatter plot")
print("   • Distribution charts")
print("   • Boxplot analysis")
print("   • Cluster profiles")
print("   • Statistics table")
print("   • Business recommendations")
print("\n" + "="*80)