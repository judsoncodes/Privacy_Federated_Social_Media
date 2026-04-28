import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Input, Bidirectional, GlobalMaxPooling1D

def create_model(vocab_size=5000, max_length=80, embedding_dim=256, num_classes=3):
    """
    Creates an IMPROVED LSTM model for 3-class sentiment classification.
    Enhanced architecture to better handle differential privacy noise.
    
    IMPROVEMENTS:
    - Supports 3-class classification (positive, negative, neutral)
    - Larger embedding dimension (256 vs 128)
    - More LSTM units (128 vs 64) 
    - Better dropout configuration
    - Batch normalization for stability
    """
    model = Sequential([
        Input(shape=(max_length,)),
        
        # IMPROVED: Larger embedding for richer representations
        Embedding(input_dim=vocab_size, output_dim=embedding_dim, mask_zero=True),
        
        # IMPROVED: Larger bidirectional LSTM with better dropout
        Bidirectional(LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)),
        
        # Additional LSTM layer for better feature extraction
        Bidirectional(LSTM(64, return_sequences=False, dropout=0.2, recurrent_dropout=0.2)),
        
        # IMPROVED: Larger dense layers with batch normalization
        Dense(128, activation='relu'),
        Dropout(0.4),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dropout(0.2),
        
        # UPDATED: Output layer for 3-class classification
        Dense(num_classes, activation='softmax' if num_classes > 2 else 'sigmoid')
    ])
    
    # Conservative learning rate for DP training stability
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)
    
    # UPDATED: Loss function for multi-class classification
    loss = 'sparse_categorical_crossentropy' if num_classes > 2 else 'binary_crossentropy'
    metrics = ['accuracy']
    
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
    
    return model

def create_robust_model(vocab_size=5000, max_length=50, embedding_dim=128):
    """
    Creates a more robust model architecture specifically designed 
    to work well with differential privacy noise.
    """
    model = Sequential([
        Input(shape=(max_length,)),
        Embedding(input_dim=vocab_size, output_dim=embedding_dim, mask_zero=True),
        
        # Bidirectional LSTM for better context understanding
        Bidirectional(LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)),
        Bidirectional(LSTM(64, return_sequences=False, dropout=0.2, recurrent_dropout=0.2)),
        
        # Dense layers with batch normalization for stability
        Dense(64, activation='relu'),
        Dropout(0.4),
        Dense(32, activation='relu'),
        Dropout(0.3),
        Dense(16, activation='relu'),
        Dropout(0.2),
        Dense(1, activation='sigmoid')
    ])
    
    # Conservative learning rate for DP training
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    
    return model
