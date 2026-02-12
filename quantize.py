"""
Quantization script: Convert FP32 model to INT8 TFLite
"""
import tensorflow as tf
import numpy as np
import os
import config
from features import audio_to_features


def representative_dataset_gen(dataset, num_samples=config.REPRESENTATIVE_DATASET_SIZE):
    """
    Generator for representative dataset for quantization calibration
    
    Args:
        dataset: TensorFlow dataset of (audio, label) pairs
        num_samples: Number of samples to use
        
    Yields:
        Input tensors for calibration
    """
    print(f"\nGenerating representative dataset with {num_samples} samples...")
    
    count = 0
    for audio, _ in dataset.take(num_samples):
        # Convert audio to features
        features, _ = audio_to_features(audio, 0)
        # Add batch dimension and convert to numpy
        features_batch = tf.expand_dims(features, 0)
        yield [features_batch]
        count += 1
    
    print(f"Generated {count} representative samples for calibration")


def convert_to_tflite_fp32(model, save_path=config.FP32_TFLITE_PATH):
    """
    Convert Keras model to FP32 TFLite format
    
    Args:
        model: Keras model
        save_path: Path to save TFLite model
        
    Returns:
        TFLite model size in bytes
    """
    print("\n" + "="*80)
    print("CONVERTING TO FP32 TFLITE")
    print("="*80)
    
    # Create converter
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Convert
    tflite_model = converter.convert()
    
    # Save
    with open(save_path, 'wb') as f:
        f.write(tflite_model)
    
    model_size = len(tflite_model)
    model_size_kb = model_size / 1024
    
    print(f"\nFP32 TFLite model saved to: {save_path}")
    print(f"Model size: {model_size_kb:.2f} KB ({model_size_kb/1024:.2f} MB)")
    
    return model_size


def convert_to_tflite_int8(model, train_dataset, save_path=config.INT8_TFLITE_PATH):
    """
    Convert Keras model to INT8 quantized TFLite format
    
    Args:
        model: Keras model
        train_dataset: Training dataset for representative samples
        save_path: Path to save quantized TFLite model
        
    Returns:
        TFLite model size in bytes
    """
    print("\n" + "="*80)
    print("CONVERTING TO INT8 QUANTIZED TFLITE")
    print("="*80)
    
    # Create converter
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Enable INT8 quantization
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # Set representative dataset for calibration
    converter.representative_dataset = lambda: representative_dataset_gen(train_dataset)
    
    # Ensure all ops are quantized (INT8 only)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    
    # Set input/output tensors to INT8
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    
    print("\nApplying INT8 quantization...")
    print("  - Post-training quantization enabled")
    print("  - Representative dataset calibration enabled")
    print("  - Per-channel weight quantization enabled")
    print("  - Input/output tensors: INT8")
    
    # Convert
    try:
        tflite_quant_model = converter.convert()
    except Exception as e:
        print(f"\nError during quantization: {e}")
        print("Falling back to mixed precision quantization...")
        
        # Fallback: Allow float fallback for unsupported ops
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
            tf.lite.OpsSet.TFLITE_BUILTINS
        ]
        tflite_quant_model = converter.convert()
    
    # Save
    with open(save_path, 'wb') as f:
        f.write(tflite_quant_model)
    
    model_size = len(tflite_quant_model)
    model_size_kb = model_size / 1024
    
    print(f"\nINT8 TFLite model saved to: {save_path}")
    print(f"Model size: {model_size_kb:.2f} KB")
    
    # Calculate compression ratio
    keras_model_size_kb = model.count_params() * 4 / 1024  # FP32
    compression_ratio = keras_model_size_kb / model_size_kb
    size_reduction = (1 - model_size_kb/keras_model_size_kb) * 100
    
    print(f"\nCompression Results:")
    print(f"  Original FP32 size: {keras_model_size_kb:.2f} KB")
    print(f"  Quantized INT8 size: {model_size_kb:.2f} KB")
    print(f"  Compression ratio: {compression_ratio:.2f}x")
    print(f"  Size reduction: {size_reduction:.1f}%")
    
    # Check MCU constraints
    print(f"\nMCU Deployment Feasibility:")
    print(f"  Target flash: < {config.MCU_TARGET_FLASH_KB} KB")
    print(f"  INT8 model size: {model_size_kb:.2f} KB "
          f"({'FITS' if model_size_kb < config.MCU_TARGET_FLASH_KB else 'EXCEEDS'})")
    
    return model_size


def evaluate_tflite_model(tflite_path, test_dataset, is_quantized=False):
    """
    Evaluate TFLite model on test dataset
    
    Args:
        tflite_path: Path to TFLite model
        test_dataset: Test dataset
        is_quantized: Whether model is quantized (INT8)
        
    Returns:
        Dictionary with evaluation metrics
    """
    model_type = "INT8 Quantized" if is_quantized else "FP32"
    
    print("\n" + "="*80)
    print(f"EVALUATING {model_type} TFLITE MODEL")
    print("="*80)
    
    # Load TFLite model
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    
    # Get input and output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"\nModel loaded from: {tflite_path}")
    print(f"Input shape: {input_details[0]['shape']}")
    print(f"Input dtype: {input_details[0]['dtype']}")
    print(f"Output shape: {output_details[0]['shape']}")
    print(f"Output dtype: {output_details[0]['dtype']}")
    
    # Evaluate on test set
    correct = 0
    total = 0
    inference_times = []
    
    print("\nRunning inference on test set...")
    
    import time
    from features import audio_to_features
    
    for audio, label in test_dataset:
        # Convert audio to features
        features, _ = audio_to_features(audio, label)
        features = tf.expand_dims(features, 0)  # Add batch dimension
        
        # Convert to appropriate dtype if quantized
        if is_quantized:
            input_scale, input_zero_point = input_details[0]['quantization']
            features = features / input_scale + input_zero_point
            features = tf.cast(features, tf.int8)
        else:
            features = tf.cast(features, tf.float32)
        
        # Run inference
        interpreter.set_tensor(input_details[0]['index'], features)
        
        start_time = time.time()
        interpreter.invoke()
        inference_time = (time.time() - start_time) * 1000  # ms
        inference_times.append(inference_time)
        
        # Get output
        output = interpreter.get_tensor(output_details[0]['index'])
        
        # Dequantize if needed
        if is_quantized:
            output_scale, output_zero_point = output_details[0]['quantization']
            output = (output.astype(np.float32) - output_zero_point) * output_scale
        
        # Get prediction
        prediction = np.argmax(output[0])
        true_label = int(label.numpy())
        
        if prediction == true_label:
            correct += 1
        total += 1
        
        # Progress
        if total % 100 == 0:
            print(f"  Processed {total} samples...")
    
    accuracy = correct / total
    avg_inference_time = np.mean(inference_times)
    std_inference_time = np.std(inference_times)
    
    print("\n" + "-"*80)
    print(f"{model_type} TFLite Results:")
    print(f"  Accuracy: {accuracy*100:.2f}% ({correct}/{total})")
    print(f"  Avg inference time: {avg_inference_time:.2f} ± {std_inference_time:.2f} ms")
    print(f"  Min inference time: {np.min(inference_times):.2f} ms")
    print(f"  Max inference time: {np.max(inference_times):.2f} ms")
    print("-"*80)
    
    results = {
        'accuracy': float(accuracy),
        'total_samples': total,
        'correct_predictions': correct,
        'avg_inference_time_ms': float(avg_inference_time),
        'std_inference_time_ms': float(std_inference_time),
        'min_inference_time_ms': float(np.min(inference_times)),
        'max_inference_time_ms': float(np.max(inference_times))
    }
    
    return results


def get_tflite_model_info(tflite_path):
    """
    Get information about TFLite model
    
    Args:
        tflite_path: Path to TFLite model
        
    Returns:
        Dictionary with model info
    """
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    
    # Get tensor details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Get model size
    model_size = os.path.getsize(tflite_path)
    
    # Estimate RAM usage (activations)
    # This is approximate - actual RAM depends on TFLite Micro implementation
    tensor_arena_size = 0
    for tensor in interpreter.get_tensor_details():
        tensor_size = np.prod(tensor['shape']) * tensor['dtype'].itemsize
        tensor_arena_size += tensor_size
    
    info = {
        'model_size_bytes': model_size,
        'model_size_kb': model_size / 1024,
        'input_shape': input_details[0]['shape'].tolist(),
        'input_dtype': str(input_details[0]['dtype']),
        'output_shape': output_details[0]['shape'].tolist(),
        'output_dtype': str(output_details[0]['dtype']),
        'estimated_ram_kb': tensor_arena_size / 1024
    }
    
    return info
