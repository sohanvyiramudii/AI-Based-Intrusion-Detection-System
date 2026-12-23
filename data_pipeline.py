# ============================================================
# data_pipeline.py
# Job: Load raw data, clean it, normalize it,
#      fix class imbalance, save everything for other files
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib
import os

# ── Paths ─────────────────────────────────────────────────────
DATA_PATH = "data/UNSW_NB15_testing-set.csv"
FEATURE_NAMES = [
    'dur', 'proto', 'service', 'state', 'spkts', 'dpkts',
    'sbytes', 'dbytes', 'rate', 'sttl', 'dttl', 'sload',
    'dload', 'sloss', 'dloss', 'sinpkt', 'dinpkt', 'sjit',
    'djit', 'swin', 'stcpb', 'dtcpb', 'dwin', 'tcprtt',
    'synack', 'ackdat', 'smean', 'dmean', 'trans_depth',
    'response_body_len', 'ct_srv_src', 'ct_state_ttl',
    'ct_dst_ltm', 'ct_src_dport_ltm', 'ct_dst_sport_ltm',
    'ct_dst_src_ltm', 'is_ftp_login', 'ct_ftp_cmd',
    'ct_flw_http_mthd', 'ct_src_ltm', 'ct_srv_dst',
    'is_sm_ips_ports'
]
SAVE_DIR  = "models/"
os.makedirs(SAVE_DIR, exist_ok=True)

# ── Step 1: Load Data ─────────────────────────────────────────
def load_data():
    """
    Reads the CSV file into a pandas dataframe.
    Prints shape so we know how many rows and columns loaded.
    """
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Attack types found: {df['attack_cat'].unique()}")
    return df

# ── Step 2: Clean Data ────────────────────────────────────────
def clean_data(df):
    """
    Removes useless columns.
    Fills missing values with column average.
    Converts text columns (proto, service, state) to numbers
    because ML models only understand numbers.
    """
    print("\nCleaning data...")

    # Drop columns that are IDs or not useful for detection
    drop_cols = ['id', 'srcip', 'dstip', 'stime', 'ltime']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Fill missing values with mean of that column
    df = df.fillna(df.mean(numeric_only=True))

    # Convert text columns to numbers using LabelEncoder
    # Example: 'tcp' becomes 0, 'udp' becomes 1, etc.
    text_columns = ['proto', 'service', 'state']
    encoder = LabelEncoder()

    for col in text_columns:
        if col in df.columns:
            df[col] = encoder.fit_transform(df[col].astype(str))
            print(f"  Encoded: {col}")

    print(f"After cleaning: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

# ── Step 3: Prepare Features and Labels ───────────────────────
def prepare_features(df):
    """
    Splits dataframe into:
    X = input features (what the model looks at)
    y = labels (what type of attack it is)

    Also converts attack names like 'DoS' into numbers like 1
    because XGBoost needs number labels not text.
    """
    print("\nPreparing features and labels...")

    # Map attack names to numbers
    # Any unknown attack type becomes -1 (we'll handle that)
    attack_map = {
        'Normal': 0, 'DoS': 1, 'Exploits': 2,
        'Fuzzers': 3, 'Generic': 4, 'Reconnaissance': 5,
        'Shellcode': 6, 'Worms': 7, 'Backdoor': 8, 'Analysis': 9
    }

    # attack_cat is the column with attack names
    df['label'] = df['attack_cat'].str.strip().map(attack_map)

    # Drop rows where attack type is unknown
    df = df.dropna(subset=['label'])
    df['label'] = df['label'].astype(int)

    # X = everything except the label columns
    # y = just the label column
    drop_label_cols = ['label', 'attack_cat', 'label']
    X = df.drop(columns=[c for c in drop_label_cols if c in df.columns])
    y = df['label']

    print(f"Features shape: {X.shape}")
    print(f"Label distribution:\n{y.value_counts()}")
    return X, y

# ── Step 4: Normalize ─────────────────────────────────────────
def normalize(X_train, X_test):
    """
    Fits the scaler on TRAIN data only, then applies it to test.
    This way the test set never influences the scaling.
    """
    print("\nNormalizing features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, os.path.join(SAVE_DIR, 'scaler.pkl'))
    print("Scaler saved to models/scaler.pkl")

    return X_train_scaled, X_test_scaled, scaler

# ── Step 5: Fix Class Imbalance with SMOTE ────────────────────
def apply_smote(X, y):
    """
    The dataset has WAY more normal traffic than attacks.
    This confuses the model — it just predicts everything normal.
    SMOTE fixes this by creating synthetic attack samples
    so each class has similar number of examples.
    """
    print("\nApplying SMOTE to fix class imbalance...")
    print(f"Before SMOTE: {dict(pd.Series(y).value_counts())}")

    smote = SMOTE(random_state=42)
    X_balanced, y_balanced = smote.fit_resample(X, y)

    print(f"After SMOTE: {dict(pd.Series(y_balanced).value_counts())}")
    return X_balanced, y_balanced

# ── Step 6: Split Data ────────────────────────────────────────
def split_data(X, y):
    """
    Splits into training set (80%) and test set (20%).
    Training = model learns from this
    Test = we check accuracy on data model never saw
    random_state=42 means same split every time we run it
    """
    print("\nSplitting into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y   # keeps same ratio of attacks in both sets
    )
    print(f"Train size: {X_train.shape[0]} samples")
    print(f"Test size:  {X_test.shape[0]} samples")
    return X_train, X_test, y_train, y_test

# ── Step 7: Separate Normal Traffic for Autoencoder ───────────
def get_normal_traffic(X_train, y_train):
    """
    Autoencoder trains ONLY on normal traffic.
    It learns what normal looks like.
    Later, anything it can't reconstruct properly = attack.
    This function pulls out just the normal samples.
    """
    print("\nExtracting normal traffic for Autoencoder...")

    # y_train == 0 means Normal (from our attack_map above)
    normal_mask = (y_train == 0)
    X_normal = X_train[normal_mask]

    print(f"Normal traffic samples: {X_normal.shape[0]}")
    return X_normal

# ── Step 8: Save Everything ───────────────────────────────────
def save_data(X_train, X_test, y_train, y_test, X_normal):
    """
    Saves all processed data as .pkl files.
    Other files (autoencoder.py, xgboost.py) load from here.
    Think of this as passing data between team members.
    """
    print("\nSaving processed data...")

    data = {
        'X_train':  X_train,   # training features
        'X_test':   X_test,    # test features
        'y_train':  y_train,   # training labels
        'y_test':   y_test,    # test labels
        'X_normal': X_normal, 
        'feature_names': FEATURE_NAMES, # normal only — for autoencoder
    }

    save_path = os.path.join(SAVE_DIR, 'processed_data.pkl')
    joblib.dump(data, save_path)
    print(f"All data saved to {save_path}")

# ── MAIN: Run everything in order ────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("DATA PIPELINE STARTING")
    print("=" * 50)

    df = load_data()

    # Remove exact duplicate records BEFORE splitting
    n0 = len(df)
    df = df.drop_duplicates(
        subset=[c for c in df.columns if c != 'id']
    ).reset_index(drop=True)
    print(f"Removed {n0 - len(df)} duplicate rows. Remaining: {len(df)}")

    df = clean_data(df)
    X, y = prepare_features(df)

    # 1) Split FIRST, on real data only
    X_train, X_test, y_train, y_test = split_data(X, y)

    # 2) Fit scaler on train only
    X_train, X_test, scaler = normalize(X_train, X_test)

    # 3) SMOTE on train only (test stays real)
    X_train, y_train = apply_smote(X_train, y_train)

    X_normal = get_normal_traffic(X_train, y_train)
    save_data(X_train, X_test, y_train, y_test, X_normal)

    print("\n" + "=" * 50)
    print("DATA PIPELINE COMPLETE!")
    print("models/processed_data.pkl is ready")
    print("models/scaler.pkl is ready")
    print("=" * 50)