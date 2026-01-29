import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
plt.style.use('default')
sns.set_palette("husl")

# Load data
print("Loading data...")
df = pd.read_csv("Integrated_Sales_Data.csv")

# Basic data exploration
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"Data types:\n{df.dtypes}")
print(f"Missing values:\n{df.isnull().sum()}")
print(f"Unique sources: {df['source'].unique() if 'source' in df.columns else 'No source column'}")

# Create output directory for plots
import os
if not os.path.exists('eda_plots'):
    os.makedirs('eda_plots')

# 1. SALES OVERVIEW AND DISTRIBUTION
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Sales Overview and Distribution Analysis', fontsize=20, fontweight='bold')

# Sales distribution histogram
axes[0,0].hist(df['sales'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
axes[0,0].axvline(df['sales'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["sales"].mean():.2f}')
axes[0,0].axvline(df['sales'].median(), color='green', linestyle='--', linewidth=2, label=f'Median: {df["sales"].median():.2f}')
axes[0,0].set_title('Overall Sales Distribution', fontsize=14, fontweight='bold')
axes[0,0].set_xlabel('Sales Amount')
axes[0,0].set_ylabel('Frequency')
axes[0,0].legend()
axes[0,0].grid(True, alpha=0.3)

# Sales boxplot
box_plot = axes[0,1].boxplot(df['sales'], patch_artist=True)
box_plot['boxes'][0].set_facecolor('lightcoral')
axes[0,1].set_title('Sales Distribution (Boxplot)', fontsize=14, fontweight='bold')
axes[0,1].set_ylabel('Sales Amount')
axes[0,1].grid(True, alpha=0.3)

# Q-Q plot for normality check
stats.probplot(df['sales'], dist="norm", plot=axes[1,0])
axes[1,0].set_title('Q-Q Plot (Normality Check)', fontsize=14, fontweight='bold')
axes[1,0].grid(True, alpha=0.3)

# Sales statistics summary
sales_stats = df['sales'].describe()
axes[1,1].axis('off')
stats_text = f"""
Sales Statistics Summary:
━━━━━━━━━━━━━━━━━━━━━━━━
Count:     {sales_stats['count']:,.0f}
Mean:      ${sales_stats['mean']:,.2f}
Median:    ${sales_stats['50%']:,.2f}
Std Dev:   ${sales_stats['std']:,.2f}
Min:       ${sales_stats['min']:,.2f}
Max:       ${sales_stats['max']:,.2f}
Q1:        ${sales_stats['25%']:,.2f}
Q3:        ${sales_stats['75%']:,.2f}
IQR:       ${sales_stats['75%'] - sales_stats['25%']:,.2f}
Skewness:  {stats.skew(df['sales']):.3f}
Kurtosis:  {stats.kurtosis(df['sales']):.3f}
"""
axes[1,1].text(0.1, 0.9, stats_text, transform=axes[1,1].transAxes, fontsize=12, 
               verticalalignment='top', fontfamily='monospace',
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))

plt.tight_layout()
plt.savefig('eda_plots/01_sales_overview.png', dpi=300, bbox_inches='tight')
plt.close()

# 2. SOURCE COMPARISON (if source column exists)
if 'source' in df.columns:
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Sales Comparison by Source', fontsize=20, fontweight='bold')
    
    # Sales distribution by source
    for i, source in enumerate(df['source'].unique()):
        source_data = df[df['source'] == source]['sales']
        axes[0,0].hist(source_data, bins=40, alpha=0.6, label=f'{source} (n={len(source_data)})', 
                      edgecolor='black', linewidth=0.5)
    axes[0,0].set_title('Sales Distribution by Source', fontsize=14, fontweight='bold')
    axes[0,0].set_xlabel('Sales Amount')
    axes[0,0].set_ylabel('Frequency')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # Box plot comparison
    sns.boxplot(data=df, x='source', y='sales', ax=axes[0,1])
    axes[0,1].set_title('Sales Comparison (Boxplot)', fontsize=14, fontweight='bold')
    axes[0,1].set_xlabel('Source')
    axes[0,1].set_ylabel('Sales Amount')
    axes[0,1].grid(True, alpha=0.3)
    
    # Violin plot
    sns.violinplot(data=df, x='source', y='sales', ax=axes[1,0])
    axes[1,0].set_title('Sales Distribution Shape by Source', fontsize=14, fontweight='bold')
    axes[1,0].set_xlabel('Source')
    axes[1,0].set_ylabel('Sales Amount')
    axes[1,0].grid(True, alpha=0.3)
    
    # Statistical comparison
    source_stats = df.groupby('source')['sales'].agg(['count', 'mean', 'median', 'std', 'min', 'max'])
    axes[1,1].axis('off')
    
    # Format statistics table
    stats_text = "Source Comparison Statistics:\n" + "="*50 + "\n"
    for source in source_stats.index:
        stats_text += f"\n{source}:\n"
        stats_text += f"  Count:  {source_stats.loc[source, 'count']:,}\n"
        stats_text += f"  Mean:   ${source_stats.loc[source, 'mean']:,.2f}\n"
        stats_text += f"  Median: ${source_stats.loc[source, 'median']:,.2f}\n"
        stats_text += f"  Std:    ${source_stats.loc[source, 'std']:,.2f}\n"
        stats_text += f"  Range:  ${source_stats.loc[source, 'min']:,.2f} - ${source_stats.loc[source, 'max']:,.2f}\n"
    
    axes[1,1].text(0.1, 0.9, stats_text, transform=axes[1,1].transAxes, fontsize=11, 
                   verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('eda_plots/02_source_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

# 3. CATEGORICAL ANALYSIS (if categorical columns exist)
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
if 'source' in categorical_cols:
    categorical_cols.remove('source')

if categorical_cols:
    for col in categorical_cols[:2]:  # Analyze first 2 categorical columns
        if df[col].nunique() <= 20:  # Only if reasonable number of categories
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle(f'Sales Analysis by {col.replace("_", " ").title()}', fontsize=20, fontweight='bold')
            
            # Category frequency
            category_counts = df[col].value_counts().head(10)
            axes[0,0].bar(range(len(category_counts)), category_counts.values, color='lightgreen', edgecolor='black')
            axes[0,0].set_title(f'Top 10 {col.replace("_", " ").title()} Frequency', fontsize=14, fontweight='bold')
            axes[0,0].set_xlabel(col.replace("_", " ").title())
            axes[0,0].set_ylabel('Count')
            axes[0,0].set_xticks(range(len(category_counts)))
            axes[0,0].set_xticklabels(category_counts.index, rotation=45, ha='right')
            axes[0,0].grid(True, alpha=0.3)
            
            # Average sales by category
            avg_sales = df.groupby(col)['sales'].mean().sort_values(ascending=False).head(10)
            axes[0,1].bar(range(len(avg_sales)), avg_sales.values, color='orange', edgecolor='black')
            axes[0,1].set_title(f'Average Sales by {col.replace("_", " ").title()}', fontsize=14, fontweight='bold')
            axes[0,1].set_xlabel(col.replace("_", " ").title())
            axes[0,1].set_ylabel('Average Sales')
            axes[0,1].set_xticks(range(len(avg_sales)))
            axes[0,1].set_xticklabels(avg_sales.index, rotation=45, ha='right')
            axes[0,1].grid(True, alpha=0.3)
            
            # Box plot by category (top 8 categories)
            top_categories = df[col].value_counts().head(8).index
            df_subset = df[df[col].isin(top_categories)]
            sns.boxplot(data=df_subset, x=col, y='sales', ax=axes[1,0])
            axes[1,0].set_title(f'Sales Distribution by {col.replace("_", " ").title()}', fontsize=14, fontweight='bold')
            axes[1,0].set_xlabel(col.replace("_", " ").title())
            axes[1,0].set_ylabel('Sales Amount')
            axes[1,0].tick_params(axis='x', rotation=45)
            axes[1,0].grid(True, alpha=0.3)
            
            # Statistical summary by category
            cat_stats = df.groupby(col)['sales'].agg(['count', 'mean', 'std']).sort_values('mean', ascending=False).head(8)
            axes[1,1].axis('off')
            
            stats_text = f"Top Categories by Average Sales:\n" + "="*40 + "\n"
            for idx, (cat, row) in enumerate(cat_stats.iterrows()):
                stats_text += f"\n{idx+1}. {cat}:\n"
                stats_text += f"   Count: {row['count']:,}\n"
                stats_text += f"   Avg:   ${row['mean']:,.2f}\n"
                stats_text += f"   Std:   ${row['std']:,.2f}\n"
            
            axes[1,1].text(0.1, 0.9, stats_text, transform=axes[1,1].transAxes, fontsize=11, 
                           verticalalignment='top', fontfamily='monospace',
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
            
            plt.tight_layout()
            plt.savefig(f'eda_plots/03_{col}_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()

# 4. CORRELATION ANALYSIS (for numerical columns)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if len(numeric_cols) > 1:
    # Larger figure and DPI so the plot remains readable when scaled down.
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), constrained_layout=False)
    fig.suptitle('Correlation Analysis', fontsize=26, fontweight='bold')

    # Correlation heatmap
    correlation_matrix = df[numeric_cols].corr()
    # Choose a diverging palette with good contrast and increase annotation size
    annot_kws = {"size": 12, "weight": 'bold'}
    sns.heatmap(
        correlation_matrix,
        annot=True,
        annot_kws=annot_kws,
        fmt='.2f',
        cmap='vlag',
        center=0,
        square=True,
        ax=axes[0],
        cbar_kws={'label': 'Correlation Coefficient', 'shrink': 0.8}
    )
    axes[0].set_title('Correlation Heatmap', fontsize=18, fontweight='bold')
    # Increase tick label font size and rotate for clarity
    axes[0].tick_params(axis='x', labelsize=12, rotation=45)
    axes[0].tick_params(axis='y', labelsize=12, rotation=0)

    # Pairplot-style scatter (sales vs other numeric variables) with bigger points and labels
    if len(numeric_cols) <= 8:
        other_numeric = [col for col in numeric_cols if col != 'sales']
        if other_numeric:
            axes[1].set_facecolor('#fafafa')
            colors = sns.color_palette('tab10', n_colors=len(other_numeric))
            for i, col in enumerate(other_numeric[:6]):  # cap to 6 variables for clarity
                axes[1].scatter(df[col], df['sales'], alpha=0.8, color=colors[i], label=col, s=40, edgecolor='k', linewidth=0.3)

            axes[1].set_xlabel('Value of Other Variable', fontsize=14)
            axes[1].set_ylabel('Sales', fontsize=14)
            axes[1].set_title('Sales vs Other Numeric Variables', fontsize=18, fontweight='bold')
            axes[1].legend(title='Variable', fontsize=11, title_fontsize=12, loc='best')
            axes[1].grid(True, alpha=0.25)
        else:
            axes[1].axis('off')
    else:
        axes[1].axis('off')
        axes[1].text(
            0.5,
            0.5,
            'Too many numeric variables\nfor scatter plot visualization',
            transform=axes[1].transAxes,
            ha='center',
            va='center',
            fontsize=14,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='lightgray', alpha=0.9)
        )

    # Improve layout and save with higher DPI; bbox_inches='tight' keeps labels visible when scaled
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('eda_plots/04_correlation_analysis.png', dpi=400, bbox_inches='tight')
    plt.close()

    # --- Single-column optimized version ---
    # Small figure width suitable for single-column paper (~3.5 inches) with larger fonts
    try:
        single_col_width = 3.5  # inches (approx single-column width)
        single_col_height = 4.5
        fig, ax = plt.subplots(figsize=(single_col_width, single_col_height))
        fig.suptitle('Correlation Analysis', fontsize=18, fontweight='bold')

        single_annot_kws = {"size": 10, "weight": 'bold'}
        sns.heatmap(
            correlation_matrix,
            annot=True,
            annot_kws=single_annot_kws,
            fmt='.2f',
            cmap='vlag',
            center=0,
            square=True,
            ax=ax,
            cbar_kws={'label': 'Correlation Coefficient', 'shrink': 0.6}
        )
        ax.set_title('Correlation Heatmap', fontsize=14, fontweight='bold', pad=6)
        ax.tick_params(axis='x', labelsize=10, rotation=45)
        ax.tick_params(axis='y', labelsize=10, rotation=0)

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        # Save at high DPI so text remains crisp when printed small
        plt.savefig('eda_plots/04_correlation_analysis_singlecol.png', dpi=600, bbox_inches='tight')
        plt.close()
    except Exception:
        # If anything fails here, skip creating the single-column image but continue execution
        pass

# 5. OUTLIER ANALYSIS
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Outlier Analysis', fontsize=20, fontweight='bold')

# Z-score method
z_scores = np.abs(stats.zscore(df['sales']))
z_outliers = df[z_scores > 3]

axes[0,0].scatter(range(len(df)), z_scores, alpha=0.6, color='blue', s=20)
axes[0,0].axhline(y=3, color='red', linestyle='--', linewidth=2, label='Z-score = 3')
axes[0,0].set_title(f'Z-Score Outlier Detection\n({len(z_outliers)} outliers found)', fontsize=14, fontweight='bold')
axes[0,0].set_xlabel('Data Point Index')
axes[0,0].set_ylabel('Z-Score')
axes[0,0].legend()
axes[0,0].grid(True, alpha=0.3)

# IQR method
Q1 = df['sales'].quantile(0.25)
Q3 = df['sales'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
iqr_outliers = df[(df['sales'] < lower_bound) | (df['sales'] > upper_bound)]

axes[0,1].hist(df['sales'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
axes[0,1].axvline(lower_bound, color='red', linestyle='--', linewidth=2, label=f'Lower Bound: {lower_bound:.2f}')
axes[0,1].axvline(upper_bound, color='red', linestyle='--', linewidth=2, label=f'Upper Bound: {upper_bound:.2f}')
axes[0,1].set_title(f'IQR Outlier Detection\n({len(iqr_outliers)} outliers found)', fontsize=14, fontweight='bold')
axes[0,1].set_xlabel('Sales Amount')
axes[0,1].set_ylabel('Frequency')
axes[0,1].legend()
axes[0,1].grid(True, alpha=0.3)

# Outlier impact on distribution
axes[1,0].hist(df['sales'], bins=50, alpha=0.5, color='blue', label='With Outliers', edgecolor='black')
df_no_outliers = df[(df['sales'] >= lower_bound) & (df['sales'] <= upper_bound)]
axes[1,0].hist(df_no_outliers['sales'], bins=50, alpha=0.7, color='green', label='Without Outliers', edgecolor='black')
axes[1,0].set_title('Sales Distribution: With vs Without Outliers', fontsize=14, fontweight='bold')
axes[1,0].set_xlabel('Sales Amount')
axes[1,0].set_ylabel('Frequency')
axes[1,0].legend()
axes[1,0].grid(True, alpha=0.3)

# Outlier summary
axes[1,1].axis('off')
outlier_summary = f"""
Outlier Detection Summary:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Z-Score Method (>3):
  Outliers: {len(z_outliers):,}
  Percentage: {len(z_outliers)/len(df)*100:.2f}%

IQR Method (1.5*IQR):
  Lower Bound: ${lower_bound:,.2f}
  Upper Bound: ${upper_bound:,.2f}
  Outliers: {len(iqr_outliers):,}
  Percentage: {len(iqr_outliers)/len(df)*100:.2f}%

Impact of Outlier Removal:
  Original Mean: ${df['sales'].mean():,.2f}
  Without Outliers: ${df_no_outliers['sales'].mean():,.2f}
  Original Std: ${df['sales'].std():,.2f}
  Without Outliers: ${df_no_outliers['sales'].std():,.2f}
"""

axes[1,1].text(0.1, 0.9, outlier_summary, transform=axes[1,1].transAxes, fontsize=12, 
               verticalalignment='top', fontfamily='monospace',
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral", alpha=0.8))

plt.tight_layout()
plt.savefig('eda_plots/05_outlier_analysis.png', dpi=300, bbox_inches='tight')
plt.close()

# 6. TIME SERIES ANALYSIS (if date column exists)
date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
if date_cols:
    date_col = date_cols[0]
    try:
        df[date_col] = pd.to_datetime(df[date_col])
        df['year_month'] = df[date_col].dt.to_period('M')
        
        monthly_sales = df.groupby('year_month')['sales'].agg(['sum', 'mean', 'count']).reset_index()
        monthly_sales['year_month_str'] = monthly_sales['year_month'].astype(str)
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Time Series Analysis', fontsize=20, fontweight='bold')
        
        # Monthly sales trend
        axes[0,0].plot(monthly_sales['year_month_str'], monthly_sales['sum'], 
                      marker='o', linewidth=2, markersize=6, color='blue')
        axes[0,0].set_title('Monthly Sales Trend (Total)', fontsize=14, fontweight='bold')
        axes[0,0].set_xlabel('Month')
        axes[0,0].set_ylabel('Total Sales')
        axes[0,0].tick_params(axis='x', rotation=45)
        axes[0,0].grid(True, alpha=0.3)
        
        # Average sales trend
        axes[0,1].plot(monthly_sales['year_month_str'], monthly_sales['mean'], 
                      marker='s', linewidth=2, markersize=6, color='green')
        axes[0,1].set_title('Monthly Sales Trend (Average)', fontsize=14, fontweight='bold')
        axes[0,1].set_xlabel('Month')
        axes[0,1].set_ylabel('Average Sales')
        axes[0,1].tick_params(axis='x', rotation=45)
        axes[0,1].grid(True, alpha=0.3)
        
        # Transaction count trend
        axes[1,0].bar(monthly_sales['year_month_str'], monthly_sales['count'], 
                     color='orange', alpha=0.7, edgecolor='black')
        axes[1,0].set_title('Monthly Transaction Count', fontsize=14, fontweight='bold')
        axes[1,0].set_xlabel('Month')
        axes[1,0].set_ylabel('Number of Transactions')
        axes[1,0].tick_params(axis='x', rotation=45)
        axes[1,0].grid(True, alpha=0.3)
        
        # Time series summary
        axes[1,1].axis('off')
        time_summary = f"""
Time Series Summary:
━━━━━━━━━━━━━━━━━━━━━━
Date Range: 
  {df[date_col].min().strftime('%Y-%m-%d')} to {df[date_col].max().strftime('%Y-%m-%d')}

Monthly Averages:
  Sales: ${monthly_sales['sum'].mean():,.2f}
  Transactions: {monthly_sales['count'].mean():.0f}
  Avg per Transaction: ${monthly_sales['mean'].mean():,.2f}

Best Month:
  {monthly_sales.loc[monthly_sales['sum'].idxmax(), 'year_month']}
  Total: ${monthly_sales['sum'].max():,.2f}

Worst Month:
  {monthly_sales.loc[monthly_sales['sum'].idxmin(), 'year_month']}
  Total: ${monthly_sales['sum'].min():,.2f}
"""
        
        axes[1,1].text(0.1, 0.9, time_summary, transform=axes[1,1].transAxes, fontsize=12, 
                       verticalalignment='top', fontfamily='monospace',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.8))
        
        plt.tight_layout()
        plt.savefig('eda_plots/06_time_series_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    except:
        print("Could not parse date column for time series analysis")

# Generate Summary Report
print("\n" + "="*80)
print("EDA ANALYSIS COMPLETE!")
print("="*80)
print(f"Generated plots saved in 'eda_plots/' directory:")
print("1. 01_sales_overview.png - Overall sales distribution and statistics")
if 'source' in df.columns:
    print("2. 02_source_comparison.png - Comparison between different sources")
if categorical_cols:
    for i, col in enumerate(categorical_cols[:2]):
        print(f"{3+i}. 03_{col}_analysis.png - Analysis by {col}")
print("4. 04_correlation_analysis.png - Correlation between numeric variables")
print("5. 05_outlier_analysis.png - Outlier detection and analysis")
if date_cols:
    print("6. 06_time_series_analysis.png - Time-based trends and patterns")

print(f"\nDataset Summary:")
print(f"- Total records: {len(df):,}")
print(f"- Total sales: ${df['sales'].sum():,.2f}")
print(f"- Average sale: ${df['sales'].mean():.2f}")
print(f"- Median sale: ${df['sales'].median():.2f}")
print(f"- Sales range: ${df['sales'].min():.2f} - ${df['sales'].max():.2f}")

if 'source' in df.columns:
    print(f"\nSource Breakdown:")
    for source in df['source'].unique():
        source_data = df[df['source'] == source]
        print(f"- {source}: {len(source_data):,} records (${source_data['sales'].sum():,.2f} total)")

print("\n" + "="*80)
