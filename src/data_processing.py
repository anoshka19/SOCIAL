# src/data_processing.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder

class DataProcessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = []
        
    def explore_data(self, df):
        """Comprehensive data exploration"""
        print("=== DATASET EXPLORATION ===")
        print(f"Dataset Shape: {df.shape}")
        print("\nFirst 5 rows:")
        print(df.head())
        
        print("\nDataset Info:")
        print(df.info())
        
        print("\nMissing Values:")
        print(df.isnull().sum())
        
        print("\nBasic Statistics:")
        print(df.describe())
        
        print("\nColumn Names:")
        print(df.columns.tolist())
        
        # Check for target variable
        if 'Risk' in df.columns:
            print("\nTarget Variable Distribution (Risk):")
            print(df['Risk'].value_counts())
        elif 'addiction_risk' in df.columns:
            print("\nTarget Variable Distribution (addiction_risk):")
            print(df['addiction_risk'].value_counts())
        
    def visualize_data(self, df):
        """Create comprehensive visualizations"""
        try:
            plt.style.use('default')
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # 1. Target distribution
            if 'Risk' in df.columns:
                df['Risk'].value_counts().plot(kind='bar', ax=axes[0,0], color='skyblue')
                axes[0,0].set_title('Risk Level Distribution')
                axes[0,0].set_xlabel('Risk Level')
                axes[0,0].set_ylabel('Count')
            elif 'addiction_risk' in df.columns:
                df['addiction_risk'].value_counts().plot(kind='bar', ax=axes[0,0], color='skyblue')
                axes[0,0].set_title('Addiction Risk Distribution')
                axes[0,0].set_xlabel('Risk Level')
                axes[0,0].set_ylabel('Count')
            else:
                axes[0,0].text(0.5, 0.5, 'No Risk column found', ha='center', va='center')
                axes[0,0].set_title('Risk Distribution')
            
            # 2. Hours by risk level
            if 'Hours' in df.columns and 'Risk' in df.columns:
                sns.boxplot(data=df, x='Risk', y='Hours', ax=axes[0,1])
                axes[0,1].set_title('Daily Hours by Risk Level')
            elif 'daily_hours' in df.columns and 'addiction_risk' in df.columns:
                sns.boxplot(data=df, x='addiction_risk', y='daily_hours', ax=axes[0,1])
                axes[0,1].set_title('Daily Hours by Risk Level')
            else:
                axes[0,1].text(0.5, 0.5, 'No suitable data for boxplot', ha='center', va='center')
                axes[0,1].set_title('Feature Distribution')
            
            # 3. Age distribution
            if 'Age' in df.columns:
                df['Age'].hist(bins=20, ax=axes[1,0], alpha=0.7, color='lightgreen')
                axes[1,0].set_title('Age Distribution')
                axes[1,0].set_xlabel('Age')
                axes[1,0].set_ylabel('Frequency')
            elif 'age' in df.columns:
                df['age'].hist(bins=20, ax=axes[1,0], alpha=0.7, color='lightgreen')
                axes[1,0].set_title('Age Distribution')
                axes[1,0].set_xlabel('Age')
                axes[1,0].set_ylabel('Frequency')
            else:
                axes[1,0].text(0.5, 0.5, 'No Age data available', ha='center', va='center')
                axes[1,0].set_title('Age Distribution')
            
            # 4. Correlation heatmap
            numeric_df = df.select_dtypes(include=[np.number])
            if not numeric_df.empty and len(numeric_df.columns) > 1:
                correlation_matrix = numeric_df.corr()
                sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                           ax=axes[1,1], fmt='.2f')
                axes[1,1].set_title('Feature Correlation Heatmap')
            else:
                axes[1,1].text(0.5, 0.5, 'Not enough numeric features', ha='center', va='center')
                axes[1,1].set_title('Correlation Heatmap')
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            print(f"❌ Error in visualization: {e}")
    
    def preprocess_data(self, df, target_column='addiction_risk'):
        """Clean and preprocess the data for modeling"""
        df_clean = df.copy()
        
        print(f"Original columns: {df_clean.columns.tolist()}")
        
        # Handle missing values
        for col in df_clean.columns:
            if df_clean[col].isnull().sum() > 0:
                if df_clean[col].dtype in ['float64', 'int64']:
                    df_clean[col].fillna(df_clean[col].median(), inplace=True)
                else:
                    df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
        
        # Rename columns to standard names if they exist
        if 'Risk' in df_clean.columns:
            df_clean['addiction_risk'] = df_clean['Risk']
        if 'Hours' in df_clean.columns:
            df_clean['daily_hours'] = df_clean['Hours']
        if 'Age' in df_clean.columns:
            df_clean['age'] = df_clean['Age']
        
        # If no target variable, create one
        if target_column not in df_clean.columns:
            df_clean = self.create_target_variable(df_clean)
        
        # Encode categorical variables (excluding target)
        categorical_cols = df_clean.select_dtypes(include=['object']).columns
        categorical_cols = [col for col in categorical_cols if col != target_column]
        
        print(f"Categorical columns to encode: {categorical_cols}")
        
        for col in categorical_cols:
            df_clean[col] = self.label_encoder.fit_transform(df_clean[col].astype(str))
        
        # Encode target variable
        if target_column in df_clean.columns:
            df_clean[target_column] = self.label_encoder.fit_transform(df_clean[target_column])
        
        # Select features (all columns except target)
        self.feature_names = [col for col in df_clean.columns if col != target_column]
        
        print(f"Features for modeling: {self.feature_names}")
        print(f"Target variable encoded values: {dict(enumerate(self.label_encoder.classes_))}")
        
        # Scale features
        if len(self.feature_names) > 0:
            features_to_scale = df_clean[self.feature_names]
            df_clean[self.feature_names] = self.scaler.fit_transform(features_to_scale)
        
        return df_clean
    
    def create_target_variable(self, df):
        """Create addiction risk target variable based on available features"""
        df_clean = df.copy()
        
        print("Creating target variable 'addiction_risk'...")
        
        # Use Hours to create risk levels
        if 'Hours' in df_clean.columns:
            hours = df_clean['Hours']
            conditions = [
                hours <= 4,
                (hours > 4) & (hours <= 7),
                hours > 7
            ]
            choices = ['low', 'medium', 'high']
            df_clean['addiction_risk'] = np.select(conditions, choices)
        elif 'daily_hours' in df_clean.columns:
            hours = df_clean['daily_hours']
            conditions = [
                hours <= 4,
                (hours > 4) & (hours <= 7),
                hours > 7
            ]
            choices = ['low', 'medium', 'high']
            df_clean['addiction_risk'] = np.select(conditions, choices)
        else:
            # Fallback: random risk assignment
            df_clean['addiction_risk'] = np.random.choice(['low', 'medium', 'high'], len(df_clean))
        
        print("Target variable 'addiction_risk' created successfully")
        print(f"Risk distribution: {df_clean['addiction_risk'].value_counts().to_dict()}")
        
        return df_clean