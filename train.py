"""
Training script for FP32 DS-CNN model
"""
import tensorflow as tf
from tensorflow import keras
import json
import time
import numpy as np
from datetime import datetime
import config
from model import build_ds_cnn_model, compile_model, get_model_summary, estimate_ram_usage
from features import prepare_features_dataset


def create_callbacks():
    """Create training callbacks"""
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=config.FP32_MODEL_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    return callbacks


def train_model(train_dataset, val_dataset, epochs=config.EPOCHS):
    """
    Train the FP32 DS-CNN model
    
    Args:
        train_dataset: Training dataset (audio, label pairs)
        val_dataset: Validation dataset
        epochs: Number of epochs
        
    Returns:
        Tuple of (model, history)
    """
    print("\n" + "="*80)
    print("TRAINING FP32 DS-CNN MODEL")
    print("="*80)
    
    # Convert datasets to features
    print("\nConverting audio to features...")
    train_features = prepare_features_dataset(train_dataset, batch_size=config.BATCH_SIZE)
    val_features = prepare_features_dataset(val_dataset, batch_size=config.BATCH_SIZE)
    
    # Build model
    print("\nBuilding model...")
    model = build_ds_cnn_model()
    model = compile_model(model)
    
    # Print model summary
    print("\n" + "-"*80)
    model.summary()
    print("-"*80)
    
    # Print model statistics
    summary = get_model_summary(model)
    print("\nModel Statistics (FP32):")
    print(f"  Total parameters: {summary['total_params']:,}")
    print(f"  Trainable parameters: {summary['trainable_params']:,}")
    print(f"  Model size: {summary['model_size_kb']:.2f} KB ({summary['model_size_mb']:.2f} MB)")
    
    # Print RAM estimates
    ram_usage = estimate_ram_usage(model)
    print(f"\nEstimated RAM Usage (FP32, batch_size=1):")
    print(f"  Total activation memory: {ram_usage['total_activation_kb']:.2f} KB")
    print(f"  Max layer activation: {ram_usage['max_layer_activation_kb']:.2f} KB")
    
    # Check against MCU constraints
    print(f"\nMCU Target: {config.MCU_NAME}")
    print(f"  Flash constraint: < {config.MCU_TARGET_FLASH_KB} KB")
    print(f"  RAM constraint: < {config.MCU_TARGET_RAM_KB} KB")
    print(f"\n  FP32 Model size: {summary['model_size_kb']:.2f} KB "
          f"({'EXCEEDS' if summary['model_size_kb'] > config.MCU_TARGET_FLASH_KB else 'OK'})")
    print(f"  FP32 RAM usage: {ram_usage['total_activation_kb']:.2f} KB "
          f"({'EXCEEDS' if ram_usage['total_activation_kb'] > config.MCU_TARGET_RAM_KB else 'OK'})")
    
    # Create callbacks
    callbacks = create_callbacks()
    
    # Train model
    print("\n" + "-"*80)
    print("Starting training...")
    print("-"*80)
    
    start_time = time.time()
    
    history = model.fit(
        train_features,
        validation_data=val_features,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    
    training_time = time.time() - start_time
    
    print("\n" + "-"*80)
    print(f"Training completed in {training_time:.2f} seconds ({training_time/60:.2f} minutes)")
    print("-"*80)
    
    # Load best model
    model = keras.models.load_model(config.FP32_MODEL_PATH)
    
    # Save training history
    history_dict = {
        'loss': [float(x) for x in history.history['loss']],
        'accuracy': [float(x) for x in history.history['accuracy']],
        'val_loss': [float(x) for x in history.history['val_loss']],
        'val_accuracy': [float(x) for x in history.history['val_accuracy']],
        'epochs_trained': len(history.history['loss']),
        'training_time_seconds': training_time
    }
    
    with open(config.TRAINING_HISTORY_PATH, 'w') as f:
        json.dump(history_dict, f, indent=2)
    
    print(f"\nTraining history saved to: {config.TRAINING_HISTORY_PATH}")
    
    return model, history


def evaluate_model(model, test_dataset):
    """
    Evaluate model on test dataset
    
    Args:
        model: Trained model
        test_dataset: Test dataset
        
    Returns:
        Dictionary with evaluation metrics
    """
    print("\n" + "="*80)
    print("EVALUATING FP32 MODEL ON TEST SET")
    print("="*80)
    
    # Convert to features
    test_features = prepare_features_dataset(test_dataset, batch_size=config.BATCH_SIZE)
    
    # Evaluate
    start_time = time.time()
    test_loss, test_accuracy = model.evaluate(test_features, verbose=1)
    eval_time = time.time() - start_time
    
    # Count test samples
    num_samples = sum([1 for _ in test_dataset])
    avg_inference_time_ms = (eval_time / num_samples) * 1000
    
    print("\n" + "-"*80)
    print("Test Results:")
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test Accuracy: {test_accuracy*100:.2f}%")
    print(f"  Total samples: {num_samples}")
    print(f"  Average inference time: {avg_inference_time_ms:.2f} ms/sample")
    print("-"*80)
    
    results = {
        'test_loss': float(test_loss),
        'test_accuracy': float(test_accuracy),
        'num_samples': num_samples,
        'total_time_seconds': eval_time,
        'avg_inference_time_ms': avg_inference_time_ms
    }
    
    return results


def plot_training_history(history_path=config.TRAINING_HISTORY_PATH, 
                          save_path=None):
    """
    Plot training history
    
    Args:
        history_path: Path to training history JSON
        save_path: Path to save plot
    """
    import matplotlib.pyplot as plt
    
    # Load history
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot accuracy
    axes[0].plot(history['accuracy'], label='Training', linewidth=2)
    axes[0].plot(history['val_accuracy'], label='Validation', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Plot loss
    axes[1].plot(history['loss'], label='Training', linewidth=2)
    axes[1].plot(history['val_loss'], label='Validation', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path is None:
        save_path = f"{config.PLOTS_DIR}/training_history.png"
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Training history plot saved to: {save_path}")
    
    plt.close()
