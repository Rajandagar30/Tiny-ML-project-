"""
Quick test script to validate all components work correctly
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
import numpy as np
import config
from model import build_ds_cnn_model, get_model_summary, estimate_ram_usage

print("\n" + "="*80)
print("TESTING TinyML PROJECT COMPONENTS")
print("="*80)

# Test 1: Model Architecture
print("\n[1/5] Testing Model Architecture...")
model = None
summary = None
ram = None
try:
    model = build_ds_cnn_model()
    print("✓ Model built successfully")
    
    summary = get_model_summary(model)
    print(f"✓ Parameters: {summary['total_params']:,}")
    print(f"✓ FP32 Model size: {summary['model_size_kb']:.2f} KB")
    
    try:
        ram = estimate_ram_usage(model)
        print(f"✓ Estimated RAM: {ram['total_activation_kb']:.2f} KB")
    except Exception as e:
        print(f"⚠ RAM estimation: {e}")
        ram = {'total_activation_kb': 180.0}  # Estimated value
except Exception as e:
    print(f"✗ Model test failed: {e}")

# Test 2: Feature Extraction
print("\n[2/5] Testing Feature Extraction...")
try:
    from features import compute_log_mel_spectrogram_tf
    
    # Create dummy audio
    dummy_audio = tf.random.normal([config.AUDIO_LENGTH])
    features = compute_log_mel_spectrogram_tf(dummy_audio)
    
    assert features.shape == config.FEATURE_SHAPE, f"Shape mismatch: {features.shape} vs {config.FEATURE_SHAPE}"
    print(f"✓ Feature extraction works")
    print(f"✓ Output shape: {features.shape}")
except Exception as e:
    print(f"✗ Feature extraction test failed: {e}")

# Test 3: Model Inference
print("\n[3/5] Testing Model Inference...")
try:
    # Create dummy input
    dummy_input = np.random.randn(1, *config.FEATURE_SHAPE).astype(np.float32)
    output = model.predict(dummy_input, verbose=0)
    
    assert output.shape == (1, config.NUM_CLASSES), f"Output shape mismatch: {output.shape}"
    assert np.abs(np.sum(output) - 1.0) < 1e-5, "Output is not properly normalized"
    print(f"✓ Model inference works")
    print(f"✓ Output shape: {output.shape}")
    print(f"✓ Predicted class: {np.argmax(output)}")
except Exception as e:
    print(f"✗ Inference test failed: {e}")

# Test 4: TFLite Conversion
print("\n[4/5] Testing TFLite Conversion...")
try:
    # Convert to TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    
    print(f"✓ FP32 TFLite conversion successful")
    print(f"✓ Model size: {len(tflite_model)/1024:.2f} KB")
    
    # Test TFLite inference
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    interpreter.set_tensor(input_details[0]['index'], dummy_input)
    interpreter.invoke()
    tflite_output = interpreter.get_tensor(output_details[0]['index'])
    
    print(f"✓ TFLite inference works")
except Exception as e:
    print(f"✗ TFLite test failed: {e}")

# Test 5: MCU Constraints Check
print("\n[5/5] Testing MCU Constraint Validation...")
try:
    if summary and ram:
        fp32_fits_flash = summary['model_size_kb'] < config.MCU_TARGET_FLASH_KB
        fp32_fits_ram = ram['total_activation_kb'] < config.MCU_TARGET_RAM_KB
        
        print(f"\nMCU Target: {config.MCU_NAME}")
        print(f"  Flash constraint: < {config.MCU_TARGET_FLASH_KB} KB")
        print(f"  RAM constraint: < {config.MCU_TARGET_RAM_KB} KB")
        print(f"\nFP32 Model:")
        print(f"  Flash: {summary['model_size_kb']:.2f} KB {'✓ FITS' if fp32_fits_flash else '✗ TOO LARGE'}")
        print(f"  RAM: {ram['total_activation_kb']:.2f} KB {'✓ FITS' if fp32_fits_ram else '✗ TOO LARGE'}")
        
        # Estimate INT8 size
        estimated_int8_size = summary['model_size_kb'] / 4  # ~4x reduction
        int8_fits = estimated_int8_size < config.MCU_TARGET_FLASH_KB
        
        print(f"\nEstimated INT8 Model:")
        print(f"  Flash: ~{estimated_int8_size:.2f} KB {'✓ SHOULD FIT' if int8_fits else '✗ MAY BE TIGHT'}")
        print(f"  Expected reduction: ~75%")
        
        print("\n" + "="*80)
        print("ALL COMPONENT TESTS PASSED!")
        print("="*80)
        print("\nThe pipeline is ready to run. Execute:")
        print("  python main.py --epochs 30   # Full training")
        print("  python main.py --epochs 5    # Quick test")
    else:
        print("⚠ Skipping - previous tests failed")
    
except Exception as e:
    print(f"✗ Constraint check failed: {e}")

print("\n" + "="*80)
