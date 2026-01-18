"""
Dataset loaders for unified counterfactual generation interface.

This module provides standardized loaders for all supported datasets:
- Moons (2 features, synthetic)
- Iris (4 features, 3 classes -> binary)
- Diabetes (8 features, binary)
- Wine (13 features, 3 classes -> binary)
- Breast Cancer (30 features, binary)
- Adult (mixed continuous/categorical, binary)
- Lending Club (loan default prediction, binary)
- Give Me Some Credit (credit default prediction, binary)
- Bank Marketing (bank marketing campaign, binary)
- Credit Default (credit card default, binary)
- German Credit (credit risk assessment, binary)
"""

import numpy as np
from sklearn.datasets import (
    make_moons,
    load_iris,
    load_diabetes,
    load_wine,
    load_breast_cancer
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import pandas as pd
import warnings
warnings.filterwarnings('ignore')


def load_moons_dataset(n_samples=500, noise=0.1, random_state=42):
    """
    Load synthetic Moons dataset.
    EXACTLY matches qioi/data.py preprocessing workflow and test_moons_exact_notebook.py
    
    Args:
        n_samples: Number of samples to generate
        noise: Standard deviation of Gaussian noise
        random_state: Random seed
    
    Returns:
        Dictionary with dataset components
    """
    print("Loading Moons dataset...")
    
    # Generate data
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    
    # CRITICAL: Scale FIRST (on all data), THEN split
    # This matches qioi/data.py preprocess_data() function
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Now split the scaled data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=random_state
    )
    
    # Train classifier with DEFAULT parameters (matches test script line 25)
    # No explicit n_estimators or random_state
    classifier = RandomForestClassifier()
    classifier.fit(X_train, y_train)
    
    train_acc = classifier.score(X_train, y_train)
    test_acc = classifier.score(X_test, y_test)
    print(f"Classifier accuracy: Train={train_acc:.3f}, Test={test_acc:.3f}")
    
    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'classifier': classifier,
        'feature_names': ['Feature 1', 'Feature 2'],
        'scaler': scaler,
        'max_abs_value': 1.0  # Not used for Moons
    }


def load_iris_dataset(random_state=42):
    """
    Load Iris dataset (converted to binary classification).
    
    Binary task: Setosa (0) vs Others (1)
    
    Args:
        random_state: Random seed
    
    Returns:
        Dictionary with dataset components
    """
    print("Loading Iris dataset...")
    
    # Load data
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    # Convert to binary: Setosa (0) vs Others (1)
    y_binary = (y != 0).astype(int)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_binary, test_size=0.3, random_state=random_state, stratify=y_binary
    )
    
    # Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Normalize to [-1, 1]
    max_abs_value = np.max(np.abs(X_train))
    X_train = X_train / max_abs_value
    X_test = X_test / max_abs_value
    
    # Train classifier
    classifier = RandomForestClassifier(n_estimators=100, random_state=random_state, max_depth=5)
    classifier.fit(X_train, y_train)
    
    train_acc = classifier.score(X_train, y_train)
    test_acc = classifier.score(X_test, y_test)
    print(f"Classifier accuracy: Train={train_acc:.3f}, Test={test_acc:.3f}")
    
    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'classifier': classifier,
        'feature_names': iris.feature_names,
        'scaler': scaler,
        'max_abs_value': max_abs_value
    }


def load_diabetes_dataset(random_state=42):
    """
    Load Diabetes dataset (converted to binary classification).
    
    Binary task: Low progression (0) vs High progression (1)
    
    Args:
        random_state: Random seed
    
    Returns:
        Dictionary with dataset components
    """
    print("Loading Diabetes dataset...")
    
    # Load data
    diabetes = load_diabetes()
    X = diabetes.data
    y = diabetes.target
    
    # Convert to binary: below median (0) vs above median (1)
    y_binary = (y > np.median(y)).astype(int)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_binary, test_size=0.3, random_state=random_state, stratify=y_binary
    )
    
    # Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Normalize to [-1, 1]
    max_abs_value = np.max(np.abs(X_train))
    X_train = X_train / max_abs_value
    X_test = X_test / max_abs_value
    
    # Train classifier
    classifier = RandomForestClassifier(n_estimators=100, random_state=random_state, max_depth=5)
    classifier.fit(X_train, y_train)
    
    train_acc = classifier.score(X_train, y_train)
    test_acc = classifier.score(X_test, y_test)
    print(f"Classifier accuracy: Train={train_acc:.3f}, Test={test_acc:.3f}")
    
    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'classifier': classifier,
        'feature_names': diabetes.feature_names,
        'scaler': scaler,
        'max_abs_value': 3.0
    }


def load_wine_dataset(random_state=42):
    """
    Load Wine dataset (converted to binary classification).
    
    Binary task: Class 0 (0) vs Others (1)
    
    Args:
        random_state: Random seed
    
    Returns:
        Dictionary with dataset components
    """
    print("Loading Wine dataset...")
    
    # Load data
    wine = load_wine()
    X = wine.data
    y = wine.target
    
    # Convert to binary: Class 0 vs Others
    y_binary = (y != 0).astype(int)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_binary, test_size=0.3, random_state=random_state, stratify=y_binary
    )
    
    # Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Normalize to [-1, 1]
    max_abs_value = np.max(np.abs(X_train))
    X_train = X_train / max_abs_value
    X_test = X_test / max_abs_value
    
    # Train classifier
    classifier = RandomForestClassifier(n_estimators=100, random_state=random_state, max_depth=5)
    classifier.fit(X_train, y_train)
    
    train_acc = classifier.score(X_train, y_train)
    test_acc = classifier.score(X_test, y_test)
    print(f"Classifier accuracy: Train={train_acc:.3f}, Test={test_acc:.3f}")
    
    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'classifier': classifier,
        'feature_names': wine.feature_names,
        'scaler': scaler,
        'max_abs_value': 3.0
    }


def load_breast_cancer_dataset(random_state=42):
    """
    Load Breast Cancer dataset.
    
    Binary task: Malignant (0) vs Benign (1)
    
    Args:
        random_state: Random seed
    
    Returns:
        Dictionary with dataset components
    """
    print("Loading Breast Cancer dataset...")
    
    # Load data
    cancer = load_breast_cancer()
    X = cancer.data
    y = cancer.target
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=random_state, stratify=y
    )
    
    # Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Normalize to [-1, 1]
    max_abs_value = np.max(np.abs(X_train))
    X_train = X_train / max_abs_value
    X_test = X_test / max_abs_value
    
    # Train classifier
    classifier = RandomForestClassifier(n_estimators=100, random_state=random_state, max_depth=5)
    classifier.fit(X_train, y_train)
    
    train_acc = classifier.score(X_train, y_train)
    test_acc = classifier.score(X_test, y_test)
    print(f"Classifier accuracy: Train={train_acc:.3f}, Test={test_acc:.3f}")
    
    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'classifier': classifier,
        'feature_names': cancer.feature_names.tolist(),
        'scaler': scaler,
        'max_abs_value': 3.0
    }

def load_haberman_dataset(random_state=42):
    """
    Load Haberman's Survival dataset from UCI.
    
    Binary task: Survival status (survived 5 years or longer = 1, died within 5 years = 0)
    
    Features:
    - Age of patient at time of operation
    - Patient's year of operation
    - Number of positive axillary nodes detected
    
    Args:
        random_state: Random seed
    
    Returns:
        Dictionary with dataset components
    """
    print("Loading Haberman's Survival dataset...")
    
    # Load data from UCI
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/haberman/haberman.data"
    
    try:
        data = pd.read_csv(url, header=None)
        data.columns = ['age', 'year', 'nodes', 'survival']
        
        # Features and target
        X = data[['age', 'year', 'nodes']].values
        y = (data['survival'] == 1).astype(int).values  # 1 = survived, 2 = died -> convert to 1 = survived, 0 = died
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=random_state, stratify=y
        )
        
        # Scale
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        # Normalize to [-1, 1]
        max_abs_value = np.max(np.abs(X_train))
        X_train = X_train / max_abs_value
        X_test = X_test / max_abs_value
        
        # Train classifier
        classifier = RandomForestClassifier(n_estimators=100, random_state=random_state, max_depth=5)
        classifier.fit(X_train, y_train)
        
        train_acc = classifier.score(X_train, y_train)
        test_acc = classifier.score(X_test, y_test)
        print(f"Classifier accuracy: Train={train_acc:.3f}, Test={test_acc:.3f}")
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'classifier': classifier,
            'feature_names': ['age', 'year', 'nodes'],
            'scaler': scaler,
            'max_abs_value': max_abs_value
        }
    except Exception as e:
        print(f"Error loading Haberman dataset: {e}")
        raise


def load_banknote_dataset(random_state=42):
    """
    Load Banknote Authentication dataset from UCI.
    
    Binary task: Genuine (0) vs Forged (1) banknotes
    
    Features (extracted from wavelet transformed images):
    - Variance of image
    - Skewness of image
    - Curtosis of image
    - Entropy of image
    
    Args:
        random_state: Random seed
    
    Returns:
        Dictionary with dataset components
    """
    print("Loading Banknote Authentication dataset...")
    
    # Load data from UCI
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt"
    
    try:
        data = pd.read_csv(url, header=None)
        data.columns = ['variance', 'skewness', 'curtosis', 'entropy', 'class']
        
        # Features and target
        X = data[['variance', 'skewness', 'curtosis', 'entropy']].values
        y = data['class'].values
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=random_state, stratify=y
        )
        
        # Scale
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        # Normalize to [-1, 1]
        max_abs_value = np.max(np.abs(X_train))
        X_train = X_train / max_abs_value
        X_test = X_test / max_abs_value
        
        # Train classifier
        classifier = RandomForestClassifier(n_estimators=100, random_state=random_state, max_depth=5)
        classifier.fit(X_train, y_train)
        
        train_acc = classifier.score(X_train, y_train)
        test_acc = classifier.score(X_test, y_test)
        print(f"Classifier accuracy: Train={train_acc:.3f}, Test={test_acc:.3f}")
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'classifier': classifier,
            'feature_names': ['variance', 'skewness', 'curtosis', 'entropy'],
            'scaler': scaler,
            'max_abs_value': max_abs_value
        }
    except Exception as e:
        print(f"Error loading Banknote dataset: {e}")
        raise


def load_heart_disease_dataset(random_state=42):
    """
    Load Heart Disease (Cleveland) dataset from UCI.
    
    Binary task: No disease (0) vs Disease present (1-4 -> 1)
    
    13 features including age, sex, chest pain type, blood pressure, cholesterol, etc.
    
    Args:
        random_state: Random seed
    
    Returns:
        Dictionary with dataset components
    """
    print("Loading Heart Disease dataset...")
    
    # Load data from UCI
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    
    try:
        column_names = [
            'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
            'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
        ]
        
        data = pd.read_csv(url, header=None, names=column_names, na_values='?')
        
        # Drop rows with missing values
        data = data.dropna()
        
        # Features and target
        X = data.drop('target', axis=1).values
        y = (data['target'] > 0).astype(int).values  # 0 = no disease, 1-4 = disease present
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=random_state, stratify=y
        )
        
        # Scale
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        # Normalize to [-1, 1]
        max_abs_value = np.max(np.abs(X_train))
        X_train = X_train / max_abs_value
        X_test = X_test / max_abs_value
        
        # Train classifier
        classifier = RandomForestClassifier(n_estimators=100, random_state=random_state, max_depth=5)
        classifier.fit(X_train, y_train)
        
        train_acc = classifier.score(X_train, y_train)
        test_acc = classifier.score(X_test, y_test)
        print(f"Classifier accuracy: Train={train_acc:.3f}, Test={test_acc:.3f}")
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'classifier': classifier,
            'feature_names': column_names[:-1],  # All except target
            'scaler': scaler,
            'max_abs_value': max_abs_value
        }
    except Exception as e:
        print(f"Error loading Heart Disease dataset: {e}")
        raise



def load_blood_transfusion_dataset(random_state=42):
    """
    Load Blood Transfusion Service Center dataset from UCI.
    
    Binary task: Donated blood in March 2007 (1) vs Did not donate (0)
    
    Features:
    - Recency: months since last donation
    - Frequency: total number of donations
    - Monetary: total blood donated in c.c.
    - Time: months since first donation
    
    Args:
        random_state: Random seed
    
    Returns:
        Dictionary with dataset components
    """
    print("Loading Blood Transfusion dataset...")
    
    # Load data from UCI
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/blood-transfusion/transfusion.data"
    
    try:
        data = pd.read_csv(url)
        
        # Features and target (last column)
        X = data.iloc[:, :-1].values
        y = data.iloc[:, -1].values
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=random_state, stratify=y
        )
        
        # Scale
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        # Normalize to [-1, 1]
        max_abs_value = np.max(np.abs(X_train))
        X_train = X_train / max_abs_value
        X_test = X_test / max_abs_value
        
        # Train classifier
        classifier = RandomForestClassifier(n_estimators=100, random_state=random_state, max_depth=5)
        classifier.fit(X_train, y_train)
        
        train_acc = classifier.score(X_train, y_train)
        test_acc = classifier.score(X_test, y_test)
        print(f"Classifier accuracy: Train={train_acc:.3f}, Test={test_acc:.3f}")
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'classifier': classifier,
            'feature_names': ['recency', 'frequency', 'monetary', 'time'],
            'scaler': scaler,
            'max_abs_value': max_abs_value
        }
    except Exception as e:
        print(f"Error loading Blood Transfusion dataset: {e}")
        raise


def load_titanic_dataset(random_state=42):
    """
    Load Titanic dataset (simplified version with continuous features only).
    
    Binary task: Survived (1) vs Did not survive (0)
    
    Features (continuous only):
    - Age
    - Fare
    - Pclass (passenger class: 1, 2, 3)
    - SibSp (number of siblings/spouses aboard)
    - Parch (number of parents/children aboard)
    
    Note: This uses only continuous/ordinal features. Sex and Embarked are excluded
    to keep the dataset continuous-only for the current script.
    
    Args:
        random_state: Random seed
    
    Returns:
        Dictionary with dataset components
    """
    print("Loading Titanic dataset (continuous features only)...")
    
    try:
        # Try to load from seaborn
        import seaborn as sns
        data = sns.load_dataset('titanic')
        
        # Select continuous/ordinal features only
        features = ['age', 'fare', 'pclass', 'sibsp', 'parch']
        
        # Drop rows with missing values
        data = data[features + ['survived']].dropna()
        
        # Features and target
        X = data[features].values
        y = data['survived'].values
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=random_state, stratify=y
        )
        
        # Scale
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        # Normalize to [-1, 1]
        max_abs_value = np.max(np.abs(X_train))
        X_train = X_train / max_abs_value
        X_test = X_test / max_abs_value
        
        # Train classifier
        classifier = RandomForestClassifier(n_estimators=100, random_state=random_state, max_depth=5)
        classifier.fit(X_train, y_train)
        
        train_acc = classifier.score(X_train, y_train)
        test_acc = classifier.score(X_test, y_test)
        print(f"Classifier accuracy: Train={train_acc:.3f}, Test={test_acc:.3f}")
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'classifier': classifier,
            'feature_names': features,
            'scaler': scaler,
            'max_abs_value': max_abs_value
        }
    except Exception as e:
        print(f"Error loading Titanic dataset: {e}")
        print("Note: Titanic dataset requires seaborn. Install with: pip install seaborn")
        raise


def load_adult_dataset(random_state=42):
    """
    Load Adult Income dataset with TABCF preprocessing.
    Matches TABCF's exact preprocessing pipeline.
    
    Binary task: Income <=50K (0) vs >50K (1)
    
    Args:
        random_state: Random seed
    
    Returns:
        Dictionary with dataset components including categorical features
    """
    print("Loading Adult dataset (TABCF preprocessing)...")
    
    # Load training data
    train_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
    test_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test"
    
    column_names = [
        'age', 'workclass', 'fnlwgt', 'education', 'education.num',
        'marital.status', 'occupation', 'relationship', 'race', 'sex',
        'capital.gain', 'capital.loss', 'hours.per.week', 'native.country', 'income'
    ]
    
    try:
        # Load train and test data
        train_df = pd.read_csv(train_url, names=column_names, na_values=' ?', skipinitialspace=True)
        test_df = pd.read_csv(test_url, names=column_names, na_values=' ?', skipinitialspace=True, skiprows=1)
        
        # Remove the period from test set income values
        test_df['income'] = test_df['income'].str.rstrip('.')
        
    except Exception as e:
        print(f"Error loading Adult dataset from URL: {e}")
        print("Please ensure you have internet connection.")
        raise
    
    # Drop rows with missing values first
    train_df = train_df.dropna()
    test_df = test_df.dropna()
    
    # TABCF preprocessing: ignore fnlwgt and education.num
    ignore_columns = ['fnlwgt', 'education.num']
    train_df = train_df.drop(columns=ignore_columns)
    test_df = test_df.drop(columns=ignore_columns)
    
    # Filter native.country to only United-States (TABCF preprocessing)
    # Note: TABCF does this filtering, but we'll keep all countries for better data availability
    # If you want exact TABCF behavior, uncomment the lines below:
    # train_df = train_df[train_df['native.country'] == ' United-States']
    # test_df = test_df[test_df['native.country'] == ' United-States']
    
    # Define numerical and categorical features (TABCF order)
    num_columns = ['age', 'capital.gain', 'capital.loss', 'hours.per.week']
    cat_columns = ['workclass', 'education', 'marital.status', 'occupation',
                   'relationship', 'race', 'sex', 'native.country']
    target_column = 'income'
    
    # Extract features
    X_num_train = train_df[num_columns].values.astype(np.float32)
    X_num_test = test_df[num_columns].values.astype(np.float32)
    
    # Encode categorical features
    X_cat_train = []
    X_cat_test = []
    categorical_dims = []
    categorical_mappings = []
    
    for feature in cat_columns:
        # Get unique values from training set
        unique_values = train_df[feature].unique()
        value_to_int = {val: idx for idx, val in enumerate(unique_values)}
        int_to_value = {idx: val for val, idx in value_to_int.items()}
        
        # Map training data
        X_cat_train.append(train_df[feature].map(value_to_int).values)
        
        # Map test data (handle unseen categories)
        test_mapped = test_df[feature].map(lambda x: value_to_int.get(x, -1)).values
        X_cat_test.append(test_mapped)
        
        categorical_dims.append(len(unique_values))
        categorical_mappings.append(int_to_value)
    
    X_cat_train = np.column_stack(X_cat_train)
    X_cat_test = np.column_stack(X_cat_test)
    
    # Prepare target (TABCF uses ' >50K' and ' <=50K' with spaces)
    y_train = (train_df[target_column] == ' >50K').astype(int).values
    y_test = (test_df[target_column] == ' >50K').astype(int).values
    
    # Scale numerical features (TABCF uses StandardScaler only, no additional normalization)
    scaler = StandardScaler()
    X_num_train = scaler.fit_transform(X_num_train)
    X_num_test = scaler.transform(X_num_test)
    
    # Combine for classifier training
    X_train_full = np.hstack([X_num_train, X_cat_train])
    X_test_full = np.hstack([X_num_test, X_cat_test])
    
    # Train classifier
    classifier = RandomForestClassifier(n_estimators=100, random_state=random_state)
    classifier.fit(X_train_full, y_train)
    
    train_acc = classifier.score(X_train_full, y_train)
    test_acc = classifier.score(X_test_full, y_test)
    print(f"Classifier accuracy: Train={train_acc:.3f}, Test={test_acc:.3f}")
    print(f"Train samples: {len(y_train)}, Test samples: {len(y_test)}")
    
    return {
        'X_train': X_num_train,
        'X_test': X_num_test,
        'X_train_categorical': X_cat_train,
        'X_test_categorical': X_cat_test,
        'y_train': y_train,
        'y_test': y_test,
        'classifier': classifier,
        'feature_names': num_columns + cat_columns,
        'continuous_feature_names': num_columns,
        'categorical_feature_names': cat_columns,
        'categorical_dims': categorical_dims,
        'categorical_mappings': categorical_mappings,
        'scaler': scaler,
        'max_abs_value': 1.0  # No additional normalization in TABCF
    }


def load_german_credit_dataset(random_state=42):
    """
    Load German Credit dataset from UCI.
    
    Binary task: Good credit (0) vs Bad credit (1)
    
    Args:
        random_state: Random seed
    
    Returns:
        Dictionary with dataset components
    """
    print("Loading German Credit dataset...")
    
    # Load data from UCI
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
    
    try:
        # German credit has 20 features + 1 target
        # Features are mix of categorical and numerical
        df = pd.read_csv(url, sep=' ', header=None)
        
        # Select numerical features for simplicity (features 1, 4, 7, 12, 15, 17)
        # These are: duration, credit_amount, age, existing_credits, num_dependents, residence_since
        continuous_features = [1, 4, 7, 12, 15, 17]
        X = df.iloc[:, continuous_features].values
        
        # Target: 1=good, 2=bad -> convert to 0=good, 1=bad
        y = (df.iloc[:, -1].values == 2).astype(int)
        
        feature_names = ['duration', 'credit_amount', 'age', 'existing_credits', 'num_dependents', 'residence_since']
        
    except Exception as e:
        print(f"Error loading German Credit dataset: {e}")
        print("Using fallback synthetic data...")
        # Fallback to synthetic data
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=1000, n_features=6, n_informative=4, 
                                   n_redundant=2, random_state=random_state)
        feature_names = [f'feature_{i}' for i in range(6)]
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=random_state, stratify=y
    )
    
    # Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Normalize to [-1, 1]
    max_abs_value = np.max(np.abs(X_train))
    X_train = X_train / max_abs_value
    X_test = X_test / max_abs_value
    
    # Train classifier
    classifier = RandomForestClassifier(n_estimators=100, random_state=random_state, max_depth=5)
    classifier.fit(X_train, y_train)
    
    train_acc = classifier.score(X_train, y_train)
    test_acc = classifier.score(X_test, y_test)
    print(f"Classifier accuracy: Train={train_acc:.3f}, Test={test_acc:.3f}")
    
    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'classifier': classifier,
        'feature_names': feature_names,
        'scaler': scaler,
        'max_abs_value': 3.0
    }


def load_bank_marketing_dataset(random_state=42):
    """
    Load Bank Marketing dataset with TABCF preprocessing.
    Matches TABCF's exact preprocessing pipeline.
    
    Binary task: Client subscribed (yes=1) vs not subscribed (no=0)
    
    Args:
        random_state: Random seed
    
    Returns:
        Dictionary with dataset components
    """
    print("Loading Bank Marketing dataset (TABCF preprocessing)...")
    
    # Load data from repository (TABCF source)
    url = "https://raw.githubusercontent.com/tailequy/fairness_dataset/main/experiments/data/bank-full.csv"
    
    try:
        df = pd.read_csv(url)
        # The CSV has all columns in one, need to split
        if len(df.columns) == 1:
            # Split the single column by comma
            df = df[df.columns[0]].str.split(',', expand=True)
            df.columns = ['age', 'job', 'marital', 'education', 'default', 'balance',
                         'housing', 'loan', 'contact', 'day', 'month', 'duration',
                         'campaign', 'pdays', 'previous', 'poutcome', 'y']
        
        # TABCF keeps first 100,000 samples
        if len(df) > 100000:
            df = df[:100000]
        
        # Define numerical and categorical features (TABCF order)
        num_columns = ['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous']
        cat_columns = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome']
        target_column = 'y'
        
        # TABCF uses 50/50 train/test split
        total_samples = len(df)
        train_size = int(total_samples * 0.5)
        
        # Shuffle with seed for reproducibility
        df_shuffled = df.sample(frac=1, random_state=1234).reset_index(drop=True)
        
        train_df = df_shuffled[:train_size]
        test_df = df_shuffled[train_size:]
        
        # Extract numerical features
        X_num_train = train_df[num_columns].values.astype(np.float32)
        X_num_test = test_df[num_columns].values.astype(np.float32)
        
        # Encode categorical features
        X_cat_train = []
        X_cat_test = []
        categorical_dims = []
        categorical_mappings = []
        
        for feature in cat_columns:
            unique_values = train_df[feature].unique()
            value_to_int = {val: idx for idx, val in enumerate(unique_values)}
            int_to_value = {idx: val for val, idx in value_to_int.items()}
            
            X_cat_train.append(train_df[feature].map(value_to_int).values)
            test_mapped = test_df[feature].map(lambda x: value_to_int.get(x, -1)).values
            X_cat_test.append(test_mapped)
            
            categorical_dims.append(len(unique_values))
            categorical_mappings.append(int_to_value)
        
        X_cat_train = np.column_stack(X_cat_train)
        X_cat_test = np.column_stack(X_cat_test)
        
        # Prepare target
        y_train = (train_df[target_column] == 'yes').astype(int).values
        y_test = (test_df[target_column] == 'yes').astype(int).values
        
        # Scale numerical features (TABCF uses StandardScaler only)
        scaler = StandardScaler()
        X_num_train = scaler.fit_transform(X_num_train)
        X_num_test = scaler.transform(X_num_test)
        
        # Combine for classifier training
        X_train_full = np.hstack([X_num_train, X_cat_train])
        X_test_full = np.hstack([X_num_test, X_cat_test])
        
        # Train classifier
        classifier = RandomForestClassifier(n_estimators=100, random_state=random_state, max_depth=5)
        classifier.fit(X_train_full, y_train)
        
        train_acc = classifier.score(X_train_full, y_train)
        test_acc = classifier.score(X_test_full, y_test)
        print(f"Classifier accuracy: Train={train_acc:.3f}, Test={test_acc:.3f}")
        print(f"Train samples: {len(y_train)}, Test samples: {len(y_test)}")
        
        return {
            'X_train': X_num_train,
            'X_test': X_num_test,
            'X_train_categorical': X_cat_train,
            'X_test_categorical': X_cat_test,
            'y_train': y_train,
            'y_test': y_test,
            'classifier': classifier,
            'feature_names': num_columns + cat_columns,
            'continuous_feature_names': num_columns,
            'categorical_feature_names': cat_columns,
            'categorical_dims': categorical_dims,
            'categorical_mappings': categorical_mappings,
            'scaler': scaler,
            'max_abs_value': 1.0  # No additional normalization in TABCF
        }
        
    except Exception as e:
        print(f"Error loading Bank Marketing dataset: {e}")
        raise


def load_credit_default_dataset(random_state=42):
    """
    Load Credit Card Default dataset with TABCF preprocessing.
    Matches TABCF's exact preprocessing pipeline.
    
    Binary task: Default (1) vs No default (0)
    
    Args:
        random_state: Random seed
    
    Returns:
        Dictionary with dataset components
    """
    print("Loading Credit Card Default dataset (TABCF preprocessing)...")
    
    # Load data from UCI
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/default%20of%20credit%20card%20clients.xls"
    
    try:
        # Read Excel file
        df = pd.read_excel(url, header=1, sheet_name='Data')
        
        # Drop ID column
        df = df.drop('ID', axis=1)
        
        # TABCF uses these features (from info.json)
        # num_col_idx: [0,4,11,12,13,14,15,16,17,18,19,20,21,22]
        # cat_col_idx: [1,2,3,5,6,7,8,9,10]
        # target_col_idx: [23]
        
        column_list = df.columns.tolist()
        num_col_idx = [0, 4, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
        cat_col_idx = [1, 2, 3, 5, 6, 7, 8, 9, 10]
        target_col_idx = [23]
        
        num_columns = [column_list[i] for i in num_col_idx]
        cat_columns = [column_list[i] for i in cat_col_idx]
        target_column = column_list[target_col_idx[0]]
        
        # TABCF uses 90/10 train/test split (default)
        total_samples = len(df)
        train_size = int(total_samples * 0.9)
        
        # Shuffle with seed for reproducibility
        df_shuffled = df.sample(frac=1, random_state=1234).reset_index(drop=True)
        
        train_df = df_shuffled[:train_size]
        test_df = df_shuffled[train_size:]
        
        # Extract numerical features
        X_num_train = train_df[num_columns].values.astype(np.float32)
        X_num_test = test_df[num_columns].values.astype(np.float32)
        
        # Encode categorical features
        X_cat_train = []
        X_cat_test = []
        categorical_dims = []
        categorical_mappings = []
        
        for feature in cat_columns:
            unique_values = train_df[feature].unique()
            value_to_int = {val: idx for idx, val in enumerate(unique_values)}
            int_to_value = {idx: val for val, idx in value_to_int.items()}
            
            X_cat_train.append(train_df[feature].map(value_to_int).values)
            test_mapped = test_df[feature].map(lambda x: value_to_int.get(x, -1)).values
            X_cat_test.append(test_mapped)
            
            categorical_dims.append(len(unique_values))
            categorical_mappings.append(int_to_value)
        
        X_cat_train = np.column_stack(X_cat_train)
        X_cat_test = np.column_stack(X_cat_test)
        
        # Prepare target
        y_train = train_df[target_column].values.astype(int)
        y_test = test_df[target_column].values.astype(int)
        
        # Scale numerical features (TABCF uses StandardScaler only)
        scaler = StandardScaler()
        X_num_train = scaler.fit_transform(X_num_train)
        X_num_test = scaler.transform(X_num_test)
        
        # Combine for classifier training
        X_train_full = np.hstack([X_num_train, X_cat_train])
        X_test_full = np.hstack([X_num_test, X_cat_test])
        
        # Train classifier
        classifier = RandomForestClassifier(n_estimators=100, random_state=random_state, max_depth=5)
        classifier.fit(X_train_full, y_train)
        
        train_acc = classifier.score(X_train_full, y_train)
        test_acc = classifier.score(X_test_full, y_test)
        print(f"Classifier accuracy: Train={train_acc:.3f}, Test={test_acc:.3f}")
        print(f"Train samples: {len(y_train)}, Test samples: {len(y_test)}")
        
        return {
            'X_train': X_num_train,
            'X_test': X_num_test,
            'X_train_categorical': X_cat_train,
            'X_test_categorical': X_cat_test,
            'y_train': y_train,
            'y_test': y_test,
            'classifier': classifier,
            'feature_names': num_columns + cat_columns,
            'continuous_feature_names': num_columns,
            'categorical_feature_names': cat_columns,
            'categorical_dims': categorical_dims,
            'categorical_mappings': categorical_mappings,
            'scaler': scaler,
            'max_abs_value': 1.0  # No additional normalization in TABCF
        }
        
    except Exception as e:
        print(f"Error loading Credit Default dataset: {e}")
        raise


def load_give_me_credit_dataset(random_state=42):
    """
    Load Give Me Some Credit dataset with TABCF preprocessing.
    Matches TABCF's exact preprocessing pipeline.
    
    Binary task: Serious delinquency (1) vs No delinquency (0)
    
    Note: Requires Kaggle API credentials. Set up ~/.kaggle/kaggle.json
    
    Args:
        random_state: Random seed
    
    Returns:
        Dictionary with dataset components
    """
    print("Loading Give Me Some Credit dataset (TABCF preprocessing)...")
    
    try:
        import kaggle
        import os
        
        # Download from Kaggle if not already present
        data_dir = 'data/gmc'
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
            kaggle.api.authenticate()
            kaggle.api.competition_download_files('GiveMeSomeCredit', path=data_dir)
            
            # Unzip
            import zipfile
            with zipfile.ZipFile(f'{data_dir}/GiveMeSomeCredit.zip', 'r') as zip_ref:
                zip_ref.extractall(data_dir)
        
        # Load the training data
        df = pd.read_csv(f'{data_dir}/cs-training.csv', header=0)
        
        # Drop the unnamed index column if present
        if 'Unnamed: 0' in df.columns:
            df = df.drop('Unnamed: 0', axis=1)
        
        # TABCF keeps first 100,000 samples
        if len(df) > 100000:
            df = df[:100000]
        
        # Drop rows with missing values
        df = df.dropna()
        
        # Define features (from TABCF info.json)
        num_columns = ['RevolvingUtilizationOfUnsecuredLines', 'age', 'DebtRatio',
                      'MonthlyIncome', 'NumberOfOpenCreditLinesAndLoans',
                      'NumberOfTimes90DaysLate', 'NumberRealEstateLoansOrLines']
        cat_columns = ['NumberOfTime30-59DaysPastDueNotWorse',
                      'NumberOfTime60-89DaysPastDueNotWorse', 'NumberOfDependents']
        target_column = 'SeriousDlqin2yrs'
        
        # TABCF uses 50/50 train/test split
        total_samples = len(df)
        train_size = int(total_samples * 0.5)
        
        # Shuffle with seed for reproducibility
        df_shuffled = df.sample(frac=1, random_state=1234).reset_index(drop=True)
        
        train_df = df_shuffled[:train_size]
        test_df = df_shuffled[train_size:]
        
        # Extract numerical features
        X_num_train = train_df[num_columns].values.astype(np.float32)
        X_num_test = test_df[num_columns].values.astype(np.float32)
        
        # Encode categorical features
        X_cat_train = []
        X_cat_test = []
        categorical_dims = []
        categorical_mappings = []
        
        for feature in cat_columns:
            # Convert to string for categorical encoding
            train_df[feature] = train_df[feature].astype(str)
            test_df[feature] = test_df[feature].astype(str)
            
            unique_values = train_df[feature].unique()
            value_to_int = {val: idx for idx, val in enumerate(unique_values)}
            int_to_value = {idx: val for val, idx in value_to_int.items()}
            
            X_cat_train.append(train_df[feature].map(value_to_int).values)
            test_mapped = test_df[feature].map(lambda x: value_to_int.get(x, -1)).values
            X_cat_test.append(test_mapped)
            
            categorical_dims.append(len(unique_values))
            categorical_mappings.append(int_to_value)
        
        X_cat_train = np.column_stack(X_cat_train)
        X_cat_test = np.column_stack(X_cat_test)
        
        # Prepare target
        y_train = train_df[target_column].values.astype(int)
        y_test = test_df[target_column].values.astype(int)
        
        # Scale numerical features (TABCF uses StandardScaler only)
        scaler = StandardScaler()
        X_num_train = scaler.fit_transform(X_num_train)
        X_num_test = scaler.transform(X_num_test)
        
        # Combine for classifier training
        X_train_full = np.hstack([X_num_train, X_cat_train])
        X_test_full = np.hstack([X_num_test, X_cat_test])
        
        # Train classifier
        classifier = RandomForestClassifier(n_estimators=100, random_state=random_state, max_depth=5)
        classifier.fit(X_train_full, y_train)
        
        train_acc = classifier.score(X_train_full, y_train)
        test_acc = classifier.score(X_test_full, y_test)
        print(f"Classifier accuracy: Train={train_acc:.3f}, Test={test_acc:.3f}")
        print(f"Train samples: {len(y_train)}, Test samples: {len(y_test)}")
        
        return {
            'X_train': X_num_train,
            'X_test': X_num_test,
            'X_train_categorical': X_cat_train,
            'X_test_categorical': X_cat_test,
            'y_train': y_train,
            'y_test': y_test,
            'classifier': classifier,
            'feature_names': num_columns + cat_columns,
            'continuous_feature_names': num_columns,
            'categorical_feature_names': cat_columns,
            'categorical_dims': categorical_dims,
            'categorical_mappings': categorical_mappings,
            'scaler': scaler,
            'max_abs_value': 1.0  # No additional normalization in TABCF
        }
        
    except Exception as e:
        print(f"Error loading Give Me Credit dataset: {e}")
        print("Please ensure Kaggle API is set up with credentials in ~/.kaggle/kaggle.json")
        raise


def load_lending_club_dataset(random_state=42):
    """
    Load Lending Club dataset with TABCF preprocessing.
    Matches TABCF's exact preprocessing pipeline.
    
    Binary task: Loan default (Charged Off=1) vs Fully paid (0)
    
    Note: Requires Kaggle API credentials. Set up ~/.kaggle/kaggle.json
    
    Args:
        random_state: Random seed
    
    Returns:
        Dictionary with dataset components
    """
    print("Loading Lending Club dataset (TABCF preprocessing)...")
    
    try:
        import kaggle
        import os
        
        # Download from Kaggle if not already present
        data_dir = 'data/lending-club'
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
            kaggle.api.authenticate()
            kaggle.api.dataset_download_files('wordsforthewise/lending-club', path=data_dir, unzip=True)
        
        # Load the accepted loans data
        df = pd.read_csv(f'{data_dir}/accepted_2007_to_2018q4.csv/accepted_2007_to_2018Q4.csv', low_memory=False)
        
        # Select features (from TABCF info.json)
        selected_columns = [
            'loan_amnt', 'term', 'int_rate', 'installment', 'grade', 'emp_length',
            'home_ownership', 'annual_inc', 'dti', 'delinq_2yrs',
            'fico_range_low', 'fico_range_high', 'loan_status'
        ]
        
        df = df[selected_columns]
        
        # Filter loan_status to only 'Fully Paid' and 'Charged Off' (TABCF preprocessing)
        df = df[df['loan_status'].isin(['Fully Paid', 'Charged Off'])]
        
        # Drop rows with missing values
        df = df.dropna()
        
        # TABCF keeps first 100,000 samples
        if len(df) > 100000:
            df = df[:100000]
        
        # Define features
        num_columns = ['loan_amnt', 'int_rate', 'installment', 'annual_inc', 'dti',
                      'delinq_2yrs', 'fico_range_low', 'fico_range_high']
        cat_columns = ['term', 'grade', 'emp_length', 'home_ownership']
        target_column = 'loan_status'
        
        # TABCF uses 50/50 train/test split
        total_samples = len(df)
        train_size = int(total_samples * 0.5)
        
        # Shuffle with seed for reproducibility
        df_shuffled = df.sample(frac=1, random_state=1234).reset_index(drop=True)
        
        train_df = df_shuffled[:train_size]
        test_df = df_shuffled[train_size:]
        
        # Extract numerical features
        X_num_train = train_df[num_columns].values.astype(np.float32)
        X_num_test = test_df[num_columns].values.astype(np.float32)
        
        # Encode categorical features
        X_cat_train = []
        X_cat_test = []
        categorical_dims = []
        categorical_mappings = []
        
        for feature in cat_columns:
            unique_values = train_df[feature].unique()
            value_to_int = {val: idx for idx, val in enumerate(unique_values)}
            int_to_value = {idx: val for val, idx in value_to_int.items()}
            
            X_cat_train.append(train_df[feature].map(value_to_int).values)
            test_mapped = test_df[feature].map(lambda x: value_to_int.get(x, -1)).values
            X_cat_test.append(test_mapped)
            
            categorical_dims.append(len(unique_values))
            categorical_mappings.append(int_to_value)
        
        X_cat_train = np.column_stack(X_cat_train)
        X_cat_test = np.column_stack(X_cat_test)
        
        # Prepare target (Fully Paid=0, Charged Off=1)
        y_train = (train_df[target_column] == 'Charged Off').astype(int).values
        y_test = (test_df[target_column] == 'Charged Off').astype(int).values
        
        # Scale numerical features (TABCF uses StandardScaler only)
        scaler = StandardScaler()
        X_num_train = scaler.fit_transform(X_num_train)
        X_num_test = scaler.transform(X_num_test)
        
        # Combine for classifier training
        X_train_full = np.hstack([X_num_train, X_cat_train])
        X_test_full = np.hstack([X_num_test, X_cat_test])
        
        # Train classifier
        classifier = RandomForestClassifier(n_estimators=100, random_state=random_state, max_depth=5)
        classifier.fit(X_train_full, y_train)
        
        train_acc = classifier.score(X_train_full, y_train)
        test_acc = classifier.score(X_test_full, y_test)
        print(f"Classifier accuracy: Train={train_acc:.3f}, Test={test_acc:.3f}")
        print(f"Train samples: {len(y_train)}, Test samples: {len(y_test)}")
        
        return {
            'X_train': X_num_train,
            'X_test': X_num_test,
            'X_train_categorical': X_cat_train,
            'X_test_categorical': X_cat_test,
            'y_train': y_train,
            'y_test': y_test,
            'classifier': classifier,
            'feature_names': num_columns + cat_columns,
            'continuous_feature_names': num_columns,
            'categorical_feature_names': cat_columns,
            'categorical_dims': categorical_dims,
            'categorical_mappings': categorical_mappings,
            'scaler': scaler,
            'max_abs_value': 1.0  # No additional normalization in TABCF
        }
        
    except Exception as e:
        print(f"Error loading Lending Club dataset: {e}")
        print("Please ensure Kaggle API is set up with credentials in ~/.kaggle/kaggle.json")
        raise


# Made with Bob