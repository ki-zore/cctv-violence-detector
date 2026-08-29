import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from model import create_model

def train(data_dir='../data/processed', model_save_path='../violence_model.h5'):
    features_path = os.path.join(data_dir, 'features.npy')
    labels_path = os.path.join(data_dir, 'labels.npy')
    
    if not os.path.exists(features_path) or not os.path.exists(labels_path):
        print("Data not found. Please run feature extraction first.")
        return
        
    X = np.load(features_path)
    y = np.load(labels_path)
    
    if len(X) == 0:
        print("Empty dataset.")
        return
        
    y_cat = to_categorical(y, num_classes=2)
    
    if len(X) == 1:
        # Prevent train test split error with only 1 sample
        X_train, X_test, y_train, y_test = X, X, y_cat, y_cat
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y_cat, test_size=0.2, random_state=42)
    
    feature_size = X.shape[2]
    sequence_length = X.shape[1]
    
    print(f"Training shapes: X={X_train.shape}, y={y_train.shape}")
    
    model = create_model(sequence_length=sequence_length, feature_size=feature_size)
    
    model.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test), batch_size=4)
    
    model.save(model_save_path)
    print(f"Model saved to {model_save_path}")

if __name__ == '__main__':
    train()
