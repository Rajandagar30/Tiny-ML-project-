"""
DS-CNN Model Architecture for Keyword Spotting
Based on: "Hello Edge: Keyword Spotting on Microcontrollers" (Zhang et al., 2018)
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import config


def depthwise_separable_conv_block(x, filters, kernel_size, strides=(1, 1), name_prefix=''):
    """
    Depthwise Separable Convolution block
    
    Args:
        x: Input tensor
        filters: Number of output filters
        kernel_size: Kernel size
        strides: Strides
        name_prefix: Prefix for layer names
        
    Returns:
        Output tensor
    """
    # Depthwise convolution
    x = layers.DepthwiseConv2D(
        kernel_size=kernel_size,
        strides=strides,
        padding='same',
        name=f'{name_prefix}_depthwise'
    )(x)
    x = layers.BatchNormalization(name=f'{name_prefix}_bn1')(x)
    x = layers.Activation('relu', name=f'{name_prefix}_relu1')(x)
    
    # Pointwise convolution (1x1 conv)
    x = layers.Conv2D(
        filters=filters,
        kernel_size=(1, 1),
        strides=(1, 1),
        padding='same',
        name=f'{name_prefix}_pointwise'
    )(x)
    x = layers.BatchNormalization(name=f'{name_prefix}_bn2')(x)
    x = layers.Activation('relu', name=f'{name_prefix}_relu2')(x)
    
    return x


def build_ds_cnn_model(input_shape=config.FEATURE_SHAPE, num_classes=config.NUM_CLASSES):
    """
    Build DS-CNN model for keyword spotting
    
    Architecture:
    - Standard Conv2D layer
    - Multiple Depthwise Separable Conv blocks
    - Global Average Pooling
    - Fully Connected layer with softmax
    
    Args:
        input_shape: Input shape (time_steps, n_mels, channels)
        num_classes: Number of output classes
        
    Returns:
        Keras model
    """
    inputs = keras.Input(shape=input_shape, name='input')
    
    # First standard convolution layer
    x = layers.Conv2D(
        filters=config.FILTERS,
        kernel_size=config.KERNEL_SIZE,
        strides=config.STRIDES,
        padding='same',
        name='conv1'
    )(inputs)
    x = layers.BatchNormalization(name='bn1')(x)
    x = layers.Activation('relu', name='relu1')(x)
    
    # Depthwise Separable Conv blocks
    x = depthwise_separable_conv_block(x, config.FILTERS, (3, 3), name_prefix='ds_conv1')
    x = layers.Dropout(config.DROPOUT_RATE, name='dropout1')(x)
    
    x = depthwise_separable_conv_block(x, config.FILTERS, (3, 3), name_prefix='ds_conv2')
    x = layers.Dropout(config.DROPOUT_RATE, name='dropout2')(x)
    
    x = depthwise_separable_conv_block(x, config.FILTERS, (3, 3), name_prefix='ds_conv3')
    x = layers.Dropout(config.DROPOUT_RATE, name='dropout3')(x)
    
    x = depthwise_separable_conv_block(x, config.FILTERS, (3, 3), name_prefix='ds_conv4')
    x = layers.Dropout(config.DROPOUT_RATE, name='dropout4')(x)
    
    # Global Average Pooling
    x = layers.GlobalAveragePooling2D(name='gap')(x)
    
    # Fully connected layer
    x = layers.Dense(num_classes, name='fc')(x)
    outputs = layers.Activation('softmax', name='softmax')(x)
    
    # Create model
    model = keras.Model(inputs=inputs, outputs=outputs, name='DS_CNN')
    
    return model


def get_model_summary(model):
    """
    Get detailed model summary including parameter counts
    
    Args:
        model: Keras model
        
    Returns:
        Dictionary with model statistics
    """
    # Count parameters
    total_params = model.count_params()
    trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable_params = total_params - trainable_params
    
    # Estimate model size (FP32: 4 bytes per parameter)
    model_size_bytes = total_params * 4
    model_size_kb = model_size_bytes / 1024
    model_size_mb = model_size_kb / 1024
    
    summary = {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'non_trainable_params': non_trainable_params,
        'model_size_bytes': model_size_bytes,
        'model_size_kb': model_size_kb,
        'model_size_mb': model_size_mb
    }
    
    return summary


def estimate_ram_usage(model, input_shape=config.FEATURE_SHAPE, batch_size=1):
    """
    Estimate RAM usage for activations during inference
    
    Args:
        model: Keras model
        input_shape: Input shape
        batch_size: Batch size for inference
        
    Returns:
        Dictionary with RAM usage estimates
    """
    # Calculate activation sizes for each layer
    total_activation_size = 0
    max_layer_activation = 0
    
    # Input
    input_size = batch_size * np.prod(input_shape) * 4  # FP32
    total_activation_size += input_size
    
    # Iterate through layers
    for layer in model.layers:
        # Skip InputLayer as it doesn't have output_shape in newer TF versions
        if hasattr(layer, 'output_shape') and layer.output_shape is not None:
            output_shape = layer.output_shape
            if isinstance(output_shape, list):
                output_shape = output_shape[0]
            
            if output_shape and len(output_shape) > 1:
                # Calculate size (excluding batch dimension)
                layer_size = np.prod(output_shape[1:]) * 4 * batch_size  # FP32
                total_activation_size += layer_size
                max_layer_activation = max(max_layer_activation, layer_size)
    
    ram_usage = {
        'total_activation_bytes': total_activation_size,
        'total_activation_kb': total_activation_size / 1024,
        'max_layer_activation_kb': max_layer_activation / 1024,
        'batch_size': batch_size
    }
    
    return ram_usage


def compile_model(model, learning_rate=config.LEARNING_RATE):
    """
    Compile the model with optimizer, loss, and metrics
    
    Args:
        model: Keras model
        learning_rate: Learning rate
        
    Returns:
        Compiled model
    """
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


# For RAM estimation
import numpy as np


if __name__ == '__main__':
    # Test model creation
    print("Building DS-CNN model...")
    model = build_ds_cnn_model()
    model.summary()
    
    print("\n" + "="*80)
    print("Model Statistics:")
    summary = get_model_summary(model)
    for key, value in summary.items():
        print(f"{key}: {value}")
    
    print("\n" + "="*80)
    print("RAM Usage Estimates (FP32):")
    ram_usage = estimate_ram_usage(model)
    for key, value in ram_usage.items():
        print(f"{key}: {value}")
