"""
Comprehensive Exploratory Data Analysis for EMI Prediction Project
Generates visualizations and statistical insights for the financial dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

class EMIDataAnalyzer:
    """Comprehensive EDA for EMI prediction dataset"""
    
    def __init__(self, data_path='financial_data_cleaned.csv'):
        self.data_path = data_path
        self.df = None
        self.output_dir = Path('eda_outputs')
        self.output_dir.mkdir(exist_ok=True)
        
    def load_data(self):
        """Load cleaned dataset"""
        print("Loading data...")
        self.df = pd.read_csv(self.data_path, low_memory=False)
        print(f"Loaded {len(self.df):,} records with {len(self.df.columns)} features")
        return self.df
    
    def basic_statistics(self):
        """Generate basic statistical summary"""
        print("\n" + "="*80)
        print("BASIC STATISTICS")
        print("="*80)
        
        print(f"\nDataset Shape: {self.df.shape}")
        print(f"Total Records: {len(self.df):,}")
        print(f"Total Features: {len(self.df.columns)}")
        
        print("\nMissing Values:")
        missing = self.df.isnull().sum()
        if missing.sum() > 0:
            print(missing[missing > 0])
        else:
            print("No missing values!")
        
        print("\nData Types:")
        print(self.df.dtypes.value_counts())
        
        # Memory usage
        print(f"\nMemory Usage: {self.df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
    def target_variable_analysis(self):
        """Analyze target variables"""
        print("\n" + "="*80)
        print("TARGET VARIABLE ANALYSIS")
        print("="*80)
        
        # Classification target
        if 'emi_eligibility' in self.df.columns:
            print("\nEMI Eligibility Distribution:")
            counts = self.df['emi_eligibility'].value_counts()
            print(counts)
            print(f"\nPercentages:")
            print((counts / len(self.df) * 100).round(2))
            
            # Plot
            plt.figure(figsize=(10, 6))
            ax = sns.countplot(data=self.df, x='emi_eligibility', palette='viridis')
            plt.title('EMI Eligibility Distribution', fontsize=16, fontweight='bold')
            plt.xlabel('Eligibility Status', fontsize=12)
            plt.ylabel('Count', fontsize=12)
            for container in ax.containers:
                ax.bar_label(container, fmt='%d')
            plt.tight_layout()
            plt.savefig(self.output_dir / 'emi_eligibility_distribution.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # Regression target
        if 'max_monthly_emi' in self.df.columns:
            print("\nMax Monthly EMI Statistics:")
            print(self.df['max_monthly_emi'].describe())
            
            # Plot distribution
            fig, axes = plt.subplots(1, 2, figsize=(15, 5))
            
            # Histogram
            axes[0].hist(self.df['max_monthly_emi'], bins=50, color='skyblue', edgecolor='black')
            axes[0].set_title('Max Monthly EMI Distribution', fontsize=14, fontweight='bold')
            axes[0].set_xlabel('Max Monthly EMI (₹)', fontsize=12)
            axes[0].set_ylabel('Frequency', fontsize=12)
            axes[0].grid(alpha=0.3)
            
            # Box plot
            axes[1].boxplot(self.df['max_monthly_emi'], vert=True)
            axes[1].set_title('Max Monthly EMI Box Plot', fontsize=14, fontweight='bold')
            axes[1].set_ylabel('Max Monthly EMI (₹)', fontsize=12)
            axes[1].grid(alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(self.output_dir / 'max_monthly_emi_distribution.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    def demographic_analysis(self):
        """Analyze demographic features"""
        print("\n" + "="*80)
        print("DEMOGRAPHIC ANALYSIS")
        print("="*80)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        # Gender distribution
        if 'gender' in self.df.columns:
            self.df['gender'].value_counts().plot(kind='bar', ax=axes[0], color=['#FF6B9D', '#4A90E2'])
            axes[0].set_title('Gender Distribution', fontsize=12, fontweight='bold')
            axes[0].set_xlabel('Gender')
            axes[0].set_ylabel('Count')
            axes[0].tick_params(axis='x', rotation=0)
        
        # Age distribution
        if 'age' in self.df.columns:
            axes[1].hist(self.df['age'], bins=30, color='lightcoral', edgecolor='black')
            axes[1].set_title('Age Distribution', fontsize=12, fontweight='bold')
            axes[1].set_xlabel('Age')
            axes[1].set_ylabel('Frequency')
        
        # Marital status
        if 'marital_status' in self.df.columns:
            self.df['marital_status'].value_counts().plot(kind='bar', ax=axes[2], color=['#50C878', '#FFD700'])
            axes[2].set_title('Marital Status Distribution', fontsize=12, fontweight='bold')
            axes[2].set_xlabel('Marital Status')
            axes[2].set_ylabel('Count')
            axes[2].tick_params(axis='x', rotation=0)
        
        # Education
        if 'education' in self.df.columns:
            self.df['education'].value_counts().plot(kind='barh', ax=axes[3], color='mediumpurple')
            axes[3].set_title('Education Level Distribution', fontsize=12, fontweight='bold')
            axes[3].set_xlabel('Count')
            axes[3].set_ylabel('Education Level')
        
        # Employment type
        if 'employment_type' in self.df.columns:
            self.df['employment_type'].value_counts().plot(kind='pie', ax=axes[4], autopct='%1.1f%%', startangle=90)
            axes[4].set_title('Employment Type Distribution', fontsize=12, fontweight='bold')
            axes[4].set_ylabel('')
        
        # House type
        if 'house_type' in self.df.columns:
            self.df['house_type'].value_counts().plot(kind='bar', ax=axes[5], color='darkorange')
            axes[5].set_title('House Type Distribution', fontsize=12, fontweight='bold')
            axes[5].set_xlabel('House Type')
            axes[5].set_ylabel('Count')
            axes[5].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'demographic_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Demographic visualizations saved!")
    
    def financial_analysis(self):
        """Analyze financial features"""
        print("\n" + "="*80)
        print("FINANCIAL ANALYSIS")
        print("="*80)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        financial_cols = ['monthly_salary', 'credit_score', 'bank_balance',
                         'current_emi_amount', 'requested_amount', 'emergency_fund']
        
        for idx, col in enumerate(financial_cols):
            if col in self.df.columns:
                data = pd.to_numeric(self.df[col], errors='coerce').dropna()
                if len(data) > 0:
                    axes[idx].hist(data, bins=50, color=sns.color_palette('husl')[idx], edgecolor='black', alpha=0.7)
                    axes[idx].set_title(f'{col.replace("_", " ").title()} Distribution', fontsize=11, fontweight='bold')
                    axes[idx].set_xlabel(col.replace("_", " ").title())
                    axes[idx].set_ylabel('Frequency')
                    axes[idx].grid(alpha=0.3)
                    
                    # Add statistics
                    mean_val = data.mean()
                    median_val = data.median()
                    axes[idx].axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: ₹{mean_val:,.0f}')
                    axes[idx].axvline(median_val, color='green', linestyle='--', linewidth=2, label=f'Median: ₹{median_val:,.0f}')
                    axes[idx].legend(fontsize=8)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'financial_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Financial visualizations saved!")
    
    def correlation_analysis(self):
        """Analyze correlations between numeric features"""
        print("\n" + "="*80)
        print("CORRELATION ANALYSIS")
        print("="*80)
        
        # Select numeric columns
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove encoded columns for cleaner visualization
        numeric_cols = [col for col in numeric_cols if not col.endswith('_encoded')]
        
        # Limit to important features
        important_features = ['age', 'monthly_salary', 'years_of_employment', 'credit_score',
                             'bank_balance', 'current_emi_amount', 'requested_amount',
                             'requested_tenure', 'max_monthly_emi', 'total_monthly_expenses',
                             'disposable_income', 'debt_to_income_ratio']
        
        available_features = [col for col in important_features if col in numeric_cols]
        
        if len(available_features) > 1:
            corr_matrix = self.df[available_features].corr()
            
            plt.figure(figsize=(14, 10))
            sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                       square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
            plt.title('Correlation Heatmap - Key Financial Features', fontsize=16, fontweight='bold', pad=20)
            plt.tight_layout()
            plt.savefig(self.output_dir / 'correlation_heatmap.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print("Correlation heatmap saved!")
            
            # Print top correlations with target
            if 'max_monthly_emi' in corr_matrix.columns:
                print("\nTop correlations with Max Monthly EMI:")
                correlations = corr_matrix['max_monthly_emi'].sort_values(ascending=False)
                print(correlations.head(10))
    
    def emi_scenario_analysis(self):
        """Analyze different EMI scenarios"""
        print("\n" + "="*80)
        print("EMI SCENARIO ANALYSIS")
        print("="*80)
        
        if 'emi_scenario' not in self.df.columns:
            print("EMI scenario column not found")
            return
        
        # Scenario distribution
        print("\nEMI Scenario Distribution:")
        print(self.df['emi_scenario'].value_counts())
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Scenario count
        self.df['emi_scenario'].value_counts().plot(kind='barh', ax=axes[0, 0], color='teal')
        axes[0, 0].set_title('EMI Scenario Distribution', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Count')
        axes[0, 0].set_ylabel('EMI Scenario')
        
        # Eligibility by scenario
        if 'emi_eligibility' in self.df.columns:
            pd.crosstab(self.df['emi_scenario'], self.df['emi_eligibility']).plot(kind='bar', ax=axes[0, 1], stacked=True)
            axes[0, 1].set_title('Eligibility by EMI Scenario', fontsize=12, fontweight='bold')
            axes[0, 1].set_xlabel('EMI Scenario')
            axes[0, 1].set_ylabel('Count')
            axes[0, 1].tick_params(axis='x', rotation=45)
            axes[0, 1].legend(title='Eligibility')
        
        # Average requested amount by scenario
        if 'requested_amount' in self.df.columns:
            scenario_avg = self.df.groupby('emi_scenario')['requested_amount'].mean().sort_values()
            scenario_avg.plot(kind='barh', ax=axes[1, 0], color='coral')
            axes[1, 0].set_title('Average Requested Amount by Scenario', fontsize=12, fontweight='bold')
            axes[1, 0].set_xlabel('Average Amount (₹)')
            axes[1, 0].set_ylabel('EMI Scenario')
        
        # Average max EMI by scenario
        if 'max_monthly_emi' in self.df.columns:
            scenario_emi = self.df.groupby('emi_scenario')['max_monthly_emi'].mean().sort_values()
            scenario_emi.plot(kind='barh', ax=axes[1, 1], color='gold')
            axes[1, 1].set_title('Average Max Monthly EMI by Scenario', fontsize=12, fontweight='bold')
            axes[1, 1].set_xlabel('Average EMI (₹)')
            axes[1, 1].set_ylabel('EMI Scenario')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'emi_scenario_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("EMI scenario analysis saved!")
    
    def bivariate_analysis(self):
        """Bivariate analysis between key features and target"""
        print("\n" + "="*80)
        print("BIVARIATE ANALYSIS")
        print("="*80)
        
        if 'emi_eligibility' not in self.df.columns:
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        # Key features to analyze
        features = ['monthly_salary', 'credit_score', 'age', 'years_of_employment',
                   'bank_balance', 'current_emi_amount']
        
        for idx, feature in enumerate(features):
            if feature in self.df.columns:
                data = pd.to_numeric(self.df[feature], errors='coerce')
                sns.boxplot(data=self.df, x='emi_eligibility', y=data, ax=axes[idx], palette='Set2')
                axes[idx].set_title(f'{feature.replace("_", " ").title()} vs EMI Eligibility', 
                                   fontsize=11, fontweight='bold')
                axes[idx].set_xlabel('EMI Eligibility')
                axes[idx].set_ylabel(feature.replace("_", " ").title())
                axes[idx].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'bivariate_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Bivariate analysis saved!")
    
    def generate_report(self):
        """Generate comprehensive EDA report"""
        print("\n" + "="*80)
        print("GENERATING COMPREHENSIVE EDA REPORT")
        print("="*80 + "\n")
        
        self.load_data()
        self.basic_statistics()
        self.target_variable_analysis()
        self.demographic_analysis()
        self.financial_analysis()
        self.correlation_analysis()
        self.emi_scenario_analysis()
        self.bivariate_analysis()
        
        print("\n" + "="*80)
        print("EDA COMPLETE!")
        print(f"All visualizations saved to: {self.output_dir}")
        print("="*80 + "\n")


def main():
    """Run comprehensive EDA"""
    analyzer = EMIDataAnalyzer()
    analyzer.generate_report()


if __name__ == "__main__":
    main()

