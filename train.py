import os
print("Setting environment variables...")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

print("Importing core libraries...")
import pandas as pd
import numpy as np
import wfdb
import ast
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.utils import class_weight
from sklearn.metrics import classification_report, confusion_matrix

print("Importing TensorFlow (this may take a minute on Intel Mac)...")
import tensorflow as tf
print(f"TensorFlow imported. Version: {tf.__version__}")

tf.config.set_visible_devices([], 'GPU')
print("GPU disabled. Running on CPU.")

from tensorflow.keras import layers, regularizers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tqdm import tqdm
import seaborn as sns
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
DATA_PATH = "data/"
CSV_FILE = os.path.join(DATA_PATH, "ptbxl_database.csv")
MODEL_SAVE_PATH = "models/ecg_model.h5"
os.makedirs("models", exist_ok=True)

LABEL_MAPPING = {
    'NORM': 0,
    'IMI': 1,
    'NDT': 2,
    'ASMI': 3,
    'LVH': 4
}
REVERSE_LABEL_MAPPING = {v: k for k, v in LABEL_MAPPING.items()}

SIGNAL_LENGTH = 1000
SEGMENT_LENGTH = 200
N_SEGMENTS = 5
N_LEADS = 12

# --- 1. LOAD & CLEAN DATA ---
def load_and_preprocess_data():
    print("Loading database...")
    data = pd.read_csv(CSV_FILE, index_col='ecg_id')
    
    # Preprocess labels
    print("Preprocessing labels...")
    data['scp_codes'] = data['scp_codes'].apply(ast.literal_eval)
    
    # Determine main label (highest probability)
    def get_main_label(scp_dict):
        if not scp_dict: return None
        return max(scp_dict, key=scp_dict.get)
        
    data['main_label'] = data['scp_codes'].apply(get_main_label)
    
    # Filter for our 5 target classes
    data = data[data['main_label'].isin(LABEL_MAPPING.keys())]
    
    # Balance data (max 1000 per class for training speed)
    df_balanced = pd.DataFrame()
    for label in LABEL_MAPPING.keys():
        df_label = data[data['main_label'] == label]
        num_samples = min(1000, len(df_label))
        df_sample = df_label.sample(num_samples, random_state=42)
        df_balanced = pd.concat([df_balanced, df_sample])
        
    print("Balanced distribution:")
    print(df_balanced['main_label'].value_counts())
    
    return df_balanced

# --- 2. SPLIT DATA ---
def split_data(df):
    print("Splitting data (group by patient_id)...")
    X = df.drop('main_label', axis=1)
    y = df['main_label']
    groups = df['patient_id']
    
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))
    
    df_train = df.iloc[train_idx]
    df_test = df.iloc[test_idx]
    
    print(f"Train records: {len(df_train)}, Test records: {len(df_test)}")
    return df_train, df_test

# --- 3. PROCESS SIGNALS ---
def process_signals(df, description=""):
    X_list = []
    y_list = []
    
    print(f"\nProcessing signals for {description}...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        # Use low-res filename as in notebook, or try high-res
        filename = row.get('filename_lr', row.get('filename_hr'))
        label_num = LABEL_MAPPING[row.main_label]
        
        full_path = os.path.join(DATA_PATH, filename)
        
        try:
            # wfdb.rdsamp automatically handles .dat/.hea
            signals, meta = wfdb.rdsamp(full_path)
            
            # Normalize
            scaler = StandardScaler()
            signal_scaled = scaler.fit_transform(signals)
            
            # Segment (1000, 12) -> (5, 200, 12)
            segments = signal_scaled.reshape(N_SEGMENTS, SEGMENT_LENGTH, N_LEADS)
            
            for segment in segments:
                X_list.append(segment)
                y_list.append(label_num)
                
        except Exception as e:
            # Silently skip errors for smoother training
            continue
            
    X = np.array(X_list)
    y = np.array(y_list)
    print(f"Final shape for {description}: X={X.shape}, y={y.shape}")
    return X, y

# --- 4. MODEL ARCHITECTURE ---
def create_model():
    model = tf.keras.models.Sequential([
        # Block 1
        layers.Conv1D(filters=64, kernel_size=9, activation='relu',
                      kernel_regularizer=regularizers.l2(0.001),
                      input_shape=(SEGMENT_LENGTH, N_LEADS)),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.3),

        # Block 2
        layers.Conv1D(filters=128, kernel_size=9, activation='relu',
                      kernel_regularizer=regularizers.l2(0.001)),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.4),

        # Block 3
        layers.Conv1D(filters=256, kernel_size=5, activation='relu',
                      kernel_regularizer=regularizers.l2(0.001)),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.5),

        # Output
        layers.Flatten(),
        layers.Dense(100, activation='relu', kernel_regularizer=regularizers.l2(0.001)),
        layers.Dropout(0.5),
        layers.Dense(len(LABEL_MAPPING), activation='softmax')
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # Check for Apple Silicon GPU (MPS)
    if tf.config.list_physical_devices('GPU'):
        print("GPU detected!")
    
    df_balanced = load_and_preprocess_data()
    df_train, df_test = split_data(df_balanced)
    
    X_train, y_train = process_signals(df_train, "Training Set")
    X_test, y_test = process_signals(df_test, "Testing Set")
    
    # Calculate class weights
    weights = class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weights_dict = dict(enumerate(weights))
    
    # Create model
    print("\nCreating model...")
    model = create_model()
    model.summary()
    
    # Force print to log
    print("Training started on CPU. Please wait...", flush=True)
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6)
    ]
    
    print("\nStarting training loop...", flush=True)
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=50,
        batch_size=32,
        callbacks=callbacks,
        class_weight=class_weights_dict,
        verbose=1 # This will show progress bars in the log
    )
    
    # Save the model
    print(f"Saving model to {MODEL_SAVE_PATH}")
    model.save(MODEL_SAVE_PATH)
    
    # Final evaluation
    print("\nFinal Evaluation:")
    y_pred = np.argmax(model.predict(X_test), axis=1)
    print(classification_report(y_test, y_pred, target_names=LABEL_MAPPING.keys()))
    
    print("\nTraining complete! You can now use this model in the ECG Viewer App.")
