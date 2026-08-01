import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# 10 features selected based on the paper
FEATURES = [
    'GPS Latitude', 'GPS Longitude', 'Velocity (m/s)', 'Relative Altitude (m)', 
    'Yaw (deg)', 'GPS HDOP', 'GPS VDOP', 'Satellite Count', 'Satellite Locks', 
    'Delta Distance'
]
TARGET = 'Data Type'

def haversine_np(lon1, lat1, lon2, lat2):
    """
    Calculate the great circle distance between two points 
    on the Earth (specified in decimal degrees) using NumPy.
    Returns distance in meters.
    """
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    r = 6371000  # Radius of Earth in meters
    return c * r

def load_and_preprocess_data(csv_path):
    """
    Loads raw GPS dataset, cleans missing values, performs feature engineering,
    and returns features, labels, and the fitted scaler.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}")
        
    df = pd.read_csv(csv_path)
    
    # Feature Engineering: Delta Distance
    # Create shifted columns to compute consecutive differences
    df['GPS Latitude_prev'] = df['GPS Latitude'].shift(1)
    df['GPS Longitude_prev'] = df['GPS Longitude'].shift(1)
    
    # Fill first row's previous coordinates with its own to yield 0 distance
    df['GPS Latitude_prev'] = df['GPS Latitude_prev'].fillna(df['GPS Latitude'])
    df['GPS Longitude_prev'] = df['GPS Longitude_prev'].fillna(df['GPS Longitude'])
    
    # Compute Haversine distance
    df['Delta Distance'] = haversine_np(
        df['GPS Longitude_prev'], df['GPS Latitude_prev'], 
        df['GPS Longitude'], df['GPS Latitude']
    )
    
    # Drop temporary shift columns
    df = df.drop(columns=['GPS Latitude_prev', 'GPS Longitude_prev'])
    
    # Missing values: clean columns selected for training
    # For simplicity and data quality, we drop rows with NaNs in our target or features
    df_clean = df.dropna(subset=FEATURES + [TARGET]).copy()
    
    # Separate features and labels
    X = df_clean[FEATURES].values
    y = df_clean[TARGET].values
    
    # Fit MinMaxScaler globally as described in Step 0 of Algorithm 1
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y, scaler

def partition_data(X, y, num_clients=10, mode='iid', random_seed=42):
    """
    Partitions the preprocessed dataset across K CAVs (clients).
    
    Parameters:
    - X: Scaled features (numpy array)
    - y: Labels (numpy array)
    - num_clients: Number of clients (K)
    - mode: 'iid' or 'non_iid'
    - random_seed: Seed for reproducibility
    
    Returns:
    - client_data: List of dicts, each with 'X' and 'y' for a client.
    """
    np.random.seed(random_seed)
    num_samples = len(X)
    client_data = []
    
    if mode == 'iid':
        # Randomly shuffle indices and divide evenly
        indices = np.arange(num_samples)
        np.random.shuffle(indices)
        chunks = np.array_split(indices, num_clients)
        
        for k in range(num_clients):
            client_indices = chunks[k]
            client_data.append({
                'X': X[client_indices],
                'y': y[client_indices]
            })
            
    elif mode == 'non_iid':
        # Non-IID Partition: distribute normal and attack data unevenly.
        # This simulates different clients experiencing different frequencies of attacks.
        normal_idx = np.where(y == 0)[0]
        attack_idx = np.where(y == 1)[0]
        
        # Shuffle both arrays
        np.random.shuffle(normal_idx)
        np.random.shuffle(attack_idx)
        
        # Generate random distribution proportions for each client using Dirichlet
        # Alpha of 0.5 creates a high but realistic skew in client dataset sizes and label ratios
        normal_proportions = np.random.dirichlet([0.5] * num_clients)
        attack_proportions = np.random.dirichlet([0.5] * num_clients)
        
        # Calculate split index boundaries
        normal_splits = (normal_proportions * len(normal_idx)).astype(int)
        attack_splits = (attack_proportions * len(attack_idx)).astype(int)
        
        # Ensure all samples are allocated (adjust for rounding errors)
        normal_splits[-1] = len(normal_idx) - sum(normal_splits[:-1])
        attack_splits[-1] = len(attack_idx) - sum(attack_splits[:-1])
        
        n_start, a_start = 0, 0
        for k in range(num_clients):
            n_end = n_start + normal_splits[k]
            a_end = a_start + attack_splits[k]
            
            client_idx = np.concatenate([
                normal_idx[n_start:n_end],
                attack_idx[a_start:a_end]
            ])
            
            # Shuffle indices so train-test split later will be balanced
            np.random.shuffle(client_idx)
            
            client_data.append({
                'X': X[client_idx],
                'y': y[client_idx]
            })
            
            n_start, a_start = n_end, a_end
            
    return client_data

if __name__ == '__main__':
    # Test preprocessor execution
    csv_path = r"c:\Users\hp\Downloads\FL_AV_Dataset\data\AV-GPS-Dataset-1.csv"
    print("Testing data preprocessor...")
    X, y, scaler = load_and_preprocess_data(csv_path)
    print(f"Loaded {len(X)} samples. Normal = {sum(y==0)}, Spoofed = {sum(y==1)}")
    
    print("\nPartitioning data (IID)...")
    iid_parts = partition_data(X, y, num_clients=10, mode='iid')
    for i, p in enumerate(iid_parts):
        pct_attack = (sum(p['y'] == 1) / len(p['y'])) * 100
        print(f"  Client {i+1}: size={len(p['y'])}, attack={pct_attack:.2f}%")
        
    print("\nPartitioning data (Non-IID)...")
    non_iid_parts = partition_data(X, y, num_clients=10, mode='non_iid')
    for i, p in enumerate(non_iid_parts):
        pct_attack = (sum(p['y'] == 1) / len(p['y'])) * 100
        print(f"  Client {i+1}: size={len(p['y'])}, attack={pct_attack:.2f}%")
