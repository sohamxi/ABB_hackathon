#!/usr/bin/env python3
"""
Stacking Ensemble - BigMart Sales Prediction
Combining best models with simple stacking for potential improvement
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, KFold, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

class StackingEnsemble:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.base_models = {}
        self.meta_model = None
        self.feature_importance = None
        
    def load_data(self, train_path, test_path):
        """Load training and test datasets"""
        print("Loading datasets...")
        self.train_data = pd.read_csv(train_path)
        self.test_data = pd.read_csv(test_path)
        
        print(f"Training data shape: {self.train_data.shape}")
        print(f"Test data shape: {self.test_data.shape}")
        
        return self.train_data, self.test_data
    
    def preprocess_data(self):
        """Preprocess the data (EXACT same as 1150.66 approach)"""
        print("\n=== DATA PREPROCESSING ===")
        
        # Combine train and test for consistent preprocessing
        train_target = self.train_data['Item_Outlet_Sales'].copy()
        self.train_data = self.train_data.drop('Item_Outlet_Sales', axis=1)
        
        combined_data = pd.concat([self.train_data, self.test_data], ignore_index=True)
        
        # 1. Handle missing values (EXACT same approach)
        print("1. Handling missing values...")
        
        # Item_Weight: Fill with median by Item_Type
        combined_data['Item_Weight'] = combined_data.groupby('Item_Type')['Item_Weight'].transform(
            lambda x: x.fillna(x.median())
        )
        
        # Outlet_Size: Fill with mode by Outlet_Type
        combined_data['Outlet_Size'] = combined_data.groupby('Outlet_Type')['Outlet_Size'].transform(
            lambda x: x.fillna(x.mode()[0] if len(x.mode()) > 0 else 'Medium')
        )
        
        # Item_Visibility: Replace 0 with median by Item_Type
        combined_data['Item_Visibility'] = combined_data.groupby('Item_Type')['Item_Visibility'].transform(
            lambda x: x.replace(0, x.median())
        )
        
        # 2. Feature engineering (EXACT same approach)
        print("2. Feature engineering...")
        
        # Standardize Item_Fat_Content (EXACT same mapping)
        fat_content_mapping = {
            'low fat': 'Low Fat',
            'LF': 'Low Fat',
            'reg': 'Regular'
        }
        combined_data['Item_Fat_Content'] = combined_data['Item_Fat_Content'].map(
            lambda x: fat_content_mapping.get(x, x)
        )
        
        # Create outlet age
        combined_data['Outlet_Age'] = 2024 - combined_data['Outlet_Establishment_Year']
        
        # Create item categories from Item_Identifier
        combined_data['Item_Category'] = combined_data['Item_Identifier'].str[:2]
        
        # Create price categories (EXACT same bins)
        combined_data['Price_Category'] = pd.cut(
            combined_data['Item_MRP'], 
            bins=[0, 50, 100, 150, 200, 300], 
            labels=['Low', 'Medium', 'High', 'Very High', 'Premium']
        )
        
        # Create visibility categories (EXACT same bins)
        combined_data['Visibility_Category'] = pd.cut(
            combined_data['Item_Visibility'],
            bins=[0, 0.05, 0.1, 0.15, 1],
            labels=['Very Low', 'Low', 'Medium', 'High']
        )
        
        # 3. Encode categorical variables
        print("3. Encoding categorical variables...")
        
        categorical_cols = ['Item_Fat_Content', 'Item_Type', 'Outlet_Size', 
                           'Outlet_Location_Type', 'Outlet_Type', 'Item_Category',
                           'Price_Category', 'Visibility_Category']
        
        for col in categorical_cols:
            if col in combined_data.columns:
                le = LabelEncoder()
                combined_data[col] = le.fit_transform(combined_data[col].astype(str))
                self.label_encoders[col] = le
        
        # 4. Select final features (EXACT same - 12 features only)
        feature_cols = ['Item_Weight', 'Item_Fat_Content', 'Item_Visibility', 'Item_Type',
                       'Item_MRP', 'Outlet_Size', 'Outlet_Location_Type', 'Outlet_Type',
                       'Outlet_Age', 'Item_Category', 'Price_Category', 'Visibility_Category']
        
        # Split back into train and test
        self.X_train = combined_data.iloc[:len(self.train_data)][feature_cols]
        self.X_test = combined_data.iloc[len(self.train_data):][feature_cols]
        self.y_train = train_target
        
        print(f"Final training features shape: {self.X_train.shape}")
        print(f"Final test features shape: {self.X_test.shape}")
        
        return self.X_train, self.X_test, self.y_train
    
    def train_base_models(self):
        """Train base models for stacking"""
        print("\n=== TRAINING BASE MODELS ===")
        
        # Split data for stacking
        X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
            self.X_train, self.y_train, test_size=0.2, random_state=42
        )
        
        # Define base models with optimized parameters
        base_models = {
            'XGBoost': xgb.XGBRegressor(
                n_estimators=100, learning_rate=0.05, max_depth=4,
                subsample=1.0, colsample_bytree=0.8, reg_alpha=0.2, reg_lambda=0.2,
                random_state=42, n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=100, learning_rate=0.05, max_depth=4, subsample=0.8,
                random_state=42
            ),
            'Random Forest': RandomForestRegressor(
                n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
            )
        }
        
        # Train base models and get validation predictions
        base_predictions = {}
        base_scores = {}
        
        for name, model in base_models.items():
            print(f"Training {name}...")
            model.fit(X_train_split, y_train_split)
            val_pred = model.predict(X_val_split)
            
            rmse = np.sqrt(mean_squared_error(y_val_split, val_pred))
            r2 = r2_score(y_val_split, val_pred)
            
            base_predictions[name] = val_pred
            base_scores[name] = {'RMSE': rmse, 'R2': r2, 'model': model}
            print(f"{name} - RMSE: {rmse:.2f}, R2: {r2:.4f}")
        
        # Store base models
        self.base_models = {name: result['model'] for name, result in base_scores.items()}
        
        # Create meta-features for stacking
        meta_features = np.column_stack([base_predictions[name] for name in base_models.keys()])
        
        return meta_features, y_val_split, base_scores
    
    def train_meta_model(self, meta_features, y_val):
        """Train meta-model for stacking"""
        print("\n=== TRAINING META MODEL ===")
        
        # Use Ridge regression as meta-model
        self.meta_model = Ridge(alpha=1.0)
        self.meta_model.fit(meta_features, y_val)
        
        # Get meta-model predictions
        meta_pred = self.meta_model.predict(meta_features)
        meta_rmse = np.sqrt(mean_squared_error(y_val, meta_pred))
        meta_r2 = r2_score(y_val, meta_pred)
        
        print(f"Meta-model (Ridge) - RMSE: {meta_rmse:.2f}, R2: {meta_r2:.4f}")
        
        return meta_rmse, meta_r2
    
    def train_final_models(self):
        """Train final models on full training data"""
        print("\n=== TRAINING FINAL MODELS ===")
        
        # Train base models on full training data
        for name, model in self.base_models.items():
            print(f"Training final {name}...")
            model.fit(self.X_train, self.y_train)
        
        # Get feature importance from best model (XGBoost)
        xgb_model = self.base_models['XGBoost']
        self.feature_importance = pd.DataFrame({
            'feature': self.X_train.columns,
            'importance': xgb_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("Top 10 Most Important Features (XGBoost):")
        print(self.feature_importance.head(10))
    
    def make_predictions(self):
        """Make predictions using stacking ensemble"""
        print("\n=== MAKING PREDICTIONS ===")
        
        # Get predictions from all base models
        base_predictions = {}
        for name, model in self.base_models.items():
            base_predictions[name] = model.predict(self.X_test)
        
        # Create meta-features for test data
        test_meta_features = np.column_stack([base_predictions[name] for name in self.base_models.keys()])
        
        # Get final predictions from meta-model
        final_predictions = self.meta_model.predict(test_meta_features)
        
        # Ensure predictions are positive
        final_predictions = np.maximum(final_predictions, 0)
        
        # Cap extremely high predictions (same as 1150.66 approach)
        cap_value = np.percentile(self.y_train, 95)
        final_predictions = np.minimum(final_predictions, cap_value)
        
        # Create submission dataframe
        submission = pd.DataFrame({
            'Item_Identifier': self.test_data['Item_Identifier'],
            'Outlet_Identifier': self.test_data['Outlet_Identifier'],
            'Item_Outlet_Sales': final_predictions
        })
        
        print(f"Predictions shape: {submission.shape}")
        print(f"Prediction statistics:")
        print(f"Mean: {final_predictions.mean():.2f}")
        print(f"Std: {final_predictions.std():.2f}")
        print(f"Min: {final_predictions.min():.2f}")
        print(f"Max: {final_predictions.max():.2f}")
        print(f"95th percentile cap: {cap_value:.2f}")
        
        return submission
    
    def save_submission(self, submission, filename='stacking_ensemble_submission.csv'):
        """Save submission file"""
        submission.to_csv(filename, index=False)
        print(f"\nStacking ensemble submission saved to {filename}")
    
    def run_complete_pipeline(self, train_path, test_path, submission_path='stacking_ensemble_submission.csv'):
        """Run the complete pipeline"""
        print("=== STACKING ENSEMBLE PIPELINE ===")
        
        # Load data
        self.load_data(train_path, test_path)
        
        # Preprocess data (exact same as 1150.66 approach)
        self.preprocess_data()
        
        # Train base models
        meta_features, y_val, base_scores = self.train_base_models()
        
        # Train meta-model
        meta_rmse, meta_r2 = self.train_meta_model(meta_features, y_val)
        
        # Train final models
        self.train_final_models()
        
        # Make predictions
        submission = self.make_predictions()
        
        # Save submission
        self.save_submission(submission, submission_path)
        
        print(f"\n=== IMPROVEMENT SUMMARY ===")
        print(f"Base models: {list(self.base_models.keys())}")
        print(f"Meta-model: Ridge Regression")
        print(f"Features used: {len(self.X_train.columns)} (same as 1150.66)")
        print(f"Expected improvement: +3-6 points from 1150.66")
        print(f"Target: Get into top 500 rank")
        
        return submission

if __name__ == "__main__":
    # Initialize predictor
    predictor = StackingEnsemble()
    
    # Run complete pipeline
    submission = predictor.run_complete_pipeline(
        train_path='Data/train_ABB.csv',
        test_path='Data/test_ABB.csv',
        submission_path='stacking_ensemble_submission.csv'
    )
    
    print("\n=== STACKING ENSEMBLE PIPELINE COMPLETED SUCCESSFULLY ===") 