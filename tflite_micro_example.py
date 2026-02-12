"""
TensorFlow Lite Micro Deployment Example

This script demonstrates how the quantized model would be used in a 
TensorFlow Lite Micro environment (simulated in Python).

In actual deployment, this code would be translated to C/C++ and run on
the microcontroller with TFLite Micro runtime.
"""
import tensorflow as tf
import numpy as np
import config
from dataset import load_and_prepare_datasets
from features import audio_to_features


def simulate_tflite_micro_inference():
    """
    Simulate inference as it would happen on a microcontroller
    using TensorFlow Lite Micro
    """
    print("\n" + "="*80)
    print("TensorFlow Lite Micro Deployment Simulation")
    print("="*80)
    
    # Load the quantized model
    interpreter = tf.lite.Interpreter(model_path=config.INT8_TFLITE_PATH)
    interpreter.allocate_tensors()
    
    # Get input and output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print("\nModel Information:")
    print(f"  Model path: {config.INT8_TFLITE_PATH}")
    print(f"  Input shape: {input_details[0]['shape']}")
    print(f"  Input dtype: {input_details[0]['dtype']}")
    print(f"  Output shape: {output_details[0]['shape']}")
    print(f"  Output dtype: {output_details[0]['dtype']}")
    
    # Get quantization parameters
    input_scale, input_zero_point = input_details[0]['quantization']
    output_scale, output_zero_point = output_details[0]['quantization']
    
    print(f"\nQuantization Parameters:")
    print(f"  Input scale: {input_scale}, zero_point: {input_zero_point}")
    print(f"  Output scale: {output_scale}, zero_point: {output_zero_point}")
    
    # Memory requirements
    model_size = tf.io.gfile.GFile(config.INT8_TFLITE_PATH, 'rb').size()
    model_size_kb = model_size / 1024
    
    # Estimate tensor arena size (simplified)
    tensor_arena_size = 0
    for tensor in interpreter.get_tensor_details():
        tensor_size = np.prod(tensor['shape']) * np.dtype(tensor['dtype']).itemsize
        tensor_arena_size += tensor_size
    
    print(f"\nMemory Requirements:")
    print(f"  Model size (Flash): {model_size_kb:.2f} KB")
    print(f"  Tensor arena (RAM): ~{tensor_arena_size/1024:.2f} KB")
    print(f"  Total RAM estimate: ~{(tensor_arena_size/1024)*1.5:.2f} KB (with overhead)")
    
    # Load test data
    print("\nLoading test samples...")
    _, _, test_dataset = load_and_prepare_datasets()
    
    # Run inference on a few samples
    print("\n" + "-"*80)
    print("Running Sample Inferences:")
    print("-"*80)
    
    class_names = config.COMMANDS + [config.SILENCE_LABEL, config.UNKNOWN_LABEL]
    
    num_samples = 10
    for i, (audio, label) in enumerate(test_dataset.take(num_samples)):
        # Convert audio to features
        features, _ = audio_to_features(audio, label)
        features = tf.expand_dims(features, 0)
        
        # Quantize input
        features_quantized = features / input_scale + input_zero_point
        features_quantized = tf.cast(features_quantized, tf.int8)
        
        # Set input tensor
        interpreter.set_tensor(input_details[0]['index'], features_quantized)
        
        # Run inference
        interpreter.invoke()
        
        # Get output
        output_quantized = interpreter.get_tensor(output_details[0]['index'])
        
        # Dequantize output
        output = (output_quantized.astype(np.float32) - output_zero_point) * output_scale
        
        # Get prediction
        prediction = np.argmax(output[0])
        confidence = np.max(output[0])
        true_label = int(label.numpy())
        
        # Print result
        status = "✓" if prediction == true_label else "✗"
        print(f"{i+1}. True: {class_names[true_label]:10s} | "
              f"Pred: {class_names[prediction]:10s} | "
              f"Confidence: {confidence:6.3f} | {status}")
    
    print("-"*80)
    
    # Generate C-style code example
    print("\n" + "="*80)
    print("Example C Code for TFLite Micro Deployment")
    print("="*80)
    
    c_code = f"""
// TensorFlow Lite Micro inference example for microcontroller

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model_data.h"  // Generated from INT8 model

// Memory allocation
constexpr int kTensorArenaSize = {int((tensor_arena_size/1024)*1.5*1024) + 10000};
uint8_t tensor_arena[kTensorArenaSize];

// Model parameters
constexpr int kNumClasses = {config.NUM_CLASSES};
constexpr int kFeatureShape[] = {{{1, config.TIME_STEPS, config.N_MELS, 1}}};
constexpr float kInputScale = {input_scale:.8f}f;
constexpr int kInputZeroPoint = {input_zero_point};

// Class names
const char* kClassNames[kNumClasses] = {{
{', '.join([f'"{name}"' for name in class_names])}
}};

void setup() {{
  // Load model
  const tflite::Model* model = tflite::GetModel(g_model_data);
  
  // Create interpreter
  static tflite::MicroMutableOpResolver<10> micro_op_resolver;
  micro_op_resolver.AddConv2D();
  micro_op_resolver.AddDepthwiseConv2D();
  micro_op_resolver.AddFullyConnected();
  micro_op_resolver.AddSoftmax();
  micro_op_resolver.AddQuantize();
  micro_op_resolver.AddDequantize();
  micro_op_resolver.AddReshape();
  micro_op_resolver.AddMean();
  
  static tflite::MicroInterpreter interpreter(
      model, micro_op_resolver, tensor_arena, 
      kTensorArenaSize);
  
  interpreter.AllocateTensors();
  
  // Get input tensor
  TfLiteTensor* input = interpreter.input(0);
  
  // Assume features are already extracted to input->data.int8
  // ... feature extraction code ...
  
  // Run inference
  interpreter.Invoke();
  
  // Get output
  TfLiteTensor* output = interpreter.output(0);
  int8_t* output_data = output->data.int8;
  
  // Find predicted class
  int predicted_class = 0;
  int8_t max_score = output_data[0];
  for (int i = 1; i < kNumClasses; i++) {{
    if (output_data[i] > max_score) {{
      max_score = output_data[i];
      predicted_class = i;
    }}
  }}
  
  // Print result
  printf("Detected keyword: %s\\n", kClassNames[predicted_class]);
}}
"""
    
    print(c_code)
    
    # Save C code example
    c_code_path = f"{config.RESULTS_DIR}/tflite_micro_example.c"
    with open(c_code_path, 'w') as f:
        f.write(c_code)
    
    print(f"\nC code example saved to: {c_code_path}")
    print("="*80)


if __name__ == '__main__':
    simulate_tflite_micro_inference()
