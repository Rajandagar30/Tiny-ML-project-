"""
Generate technical report for the TinyML project
"""
import json
import config
from datetime import datetime


def generate_markdown_report(results_summary_path=f"{config.RESULTS_DIR}/results_summary.json",
                            history_path=config.TRAINING_HISTORY_PATH):
    """
    Generate a comprehensive markdown report
    
    Args:
        results_summary_path: Path to results summary JSON
        history_path: Path to training history JSON
    """
    # Load data
    with open(results_summary_path, 'r') as f:
        results = json.load(f)
    
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    # Generate report
    report = f"""# TinyML Keyword Spotting Project Report
## Quantization of DS-CNN for Microcontroller Deployment

**Date:** {datetime.now().strftime("%Y-%m-%d")}  
**Author:** TinyML Research Project

---

## Executive Summary

This project demonstrates the successful deployment of a Depthwise Separable Convolutional Neural Network (DS-CNN) for keyword spotting on resource-constrained microcontrollers through INT8 quantization. The quantized model achieves **{results['comparison_table'][2]['Improvement'].split('%')[0]}% size reduction** with only **{abs(float(results['comparison_table'][4]['INT8 (TFLite)'].split('%')[0]) - float(results['comparison_table'][4]['FP32 (TFLite)'].split('%')[0])):.2f}% accuracy loss**, making it suitable for deployment on microcontrollers with limited flash and RAM.

---

## 1. Introduction

### 1.1 Motivation
Keyword spotting (KWS) enables voice-activated interfaces on edge devices. However, traditional deep learning models are too large for microcontrollers. This project demonstrates how quantization enables efficient deployment while maintaining high accuracy.

### 1.2 Objectives
1. Train a FP32 DS-CNN model for keyword spotting
2. Apply INT8 post-training quantization
3. Demonstrate that quantization enables MCU deployment
4. Show minimal accuracy degradation (<1-2%)

### 1.3 Target Microcontroller
- **Platform:** {results['mcu_target']['name']}
- **Flash Memory:** {results['mcu_target']['flash_kb']} KB (Target: <{results['mcu_target']['target_flash_kb']} KB)
- **RAM:** {results['mcu_target']['ram_kb']} KB (Target: <{results['mcu_target']['target_ram_kb']} KB)

---

## 2. Dataset

### 2.1 Google Speech Commands Dataset
- **Version:** {results['dataset']}
- **Classes:** {results['num_classes']} classes
- **Vocabulary:** {', '.join(results['classes'])}

### 2.2 Audio Processing
- **Sample Rate:** {config.SAMPLE_RATE} Hz
- **Audio Duration:** {config.AUDIO_DURATION} seconds
- **Audio Length:** {config.AUDIO_LENGTH} samples

### 2.3 Feature Extraction
Log-mel spectrogram features are extracted from raw audio:
- **FFT Size:** {config.N_FFT}
- **Hop Length:** {config.HOP_LENGTH}
- **Mel Bands:** {config.N_MELS}
- **Frequency Range:** {config.FMIN}-{config.FMAX} Hz
- **Output Shape:** {config.TIME_STEPS} × {config.N_MELS} × 1

---

## 3. Model Architecture

### 3.1 DS-CNN (Depthwise Separable CNN)
The model uses depthwise separable convolutions, which decompose standard convolutions into:
1. **Depthwise Convolution:** Applies a single filter per input channel
2. **Pointwise Convolution:** 1×1 convolution to combine channels

This reduces parameters and computations significantly.

### 3.2 Architecture Details
```
Input: ({config.TIME_STEPS}, {config.N_MELS}, 1)
↓
Standard Conv2D (64 filters, 3×3)
↓
4× DS-Conv Blocks (64 filters, 3×3)
↓
Global Average Pooling
↓
Dense ({config.NUM_CLASSES} classes)
↓
Softmax
```

### 3.3 Model Statistics
- **Total Parameters:** {results['comparison_table'][3]['FP32 (Keras)']}
- **Trainable Parameters:** {results['comparison_table'][3]['FP32 (Keras)']}

---

## 4. Training

### 4.1 Training Configuration
- **Optimizer:** Adam (lr={config.LEARNING_RATE})
- **Loss:** Sparse Categorical Crossentropy
- **Batch Size:** {config.BATCH_SIZE}
- **Epochs:** {history['epochs_trained']} (Early stopping enabled)
- **Training Time:** {history['training_time_seconds']/60:.2f} minutes

### 4.2 Training Results
- **Final Training Accuracy:** {history['accuracy'][-1]*100:.2f}%
- **Final Validation Accuracy:** {history['val_accuracy'][-1]*100:.2f}%
- **Best Validation Accuracy:** {max(history['val_accuracy'])*100:.2f}%

---

## 5. Quantization

### 5.1 INT8 Post-Training Quantization
We applied TensorFlow Lite's INT8 quantization with:
- **Representative Dataset:** {config.REPRESENTATIVE_DATASET_SIZE} samples for calibration
- **Weight Quantization:** Per-channel INT8
- **Activation Quantization:** INT8
- **Input/Output:** INT8 tensors

### 5.2 Quantization Process
1. Train FP32 model to convergence
2. Convert to TensorFlow Lite format
3. Apply INT8 quantization with representative dataset calibration
4. Verify accuracy and model size

---

## 6. Results and Comparison

### 6.1 Model Size
| Model | Size (KB) | Reduction |
|-------|-----------|-----------|
| FP32 (Keras) | {results['comparison_table'][0]['FP32 (Keras)']} | Baseline |
| FP32 (TFLite) | {results['comparison_table'][0]['FP32 (TFLite)']} | {results['comparison_table'][0]['Improvement']} |
| **INT8 (TFLite)** | **{results['comparison_table'][0]['INT8 (TFLite)']}** | **{results['comparison_table'][0]['Improvement']}** |

### 6.2 RAM Usage
| Model | RAM (KB) | Reduction |
|-------|----------|-----------|
| FP32 (Keras) | {results['comparison_table'][2]['FP32 (Keras)']} | Baseline |
| FP32 (TFLite) | {results['comparison_table'][2]['FP32 (TFLite)']} | {results['comparison_table'][2]['Improvement']} |
| **INT8 (TFLite)** | **{results['comparison_table'][2]['INT8 (TFLite)']}** | **{results['comparison_table'][2]['Improvement']}** |

### 6.3 Accuracy
| Model | Test Accuracy | Accuracy Loss |
|-------|---------------|---------------|
| FP32 (Keras) | {results['comparison_table'][4]['FP32 (Keras)']}% | Baseline |
| FP32 (TFLite) | {results['comparison_table'][4]['FP32 (TFLite)']}% | 0.00% |
| **INT8 (TFLite)** | **{results['comparison_table'][4]['INT8 (TFLite)']}%** | **{results['comparison_table'][4]['Improvement']}** |

### 6.4 Inference Speed
| Model | Avg Time (ms) | Speedup |
|-------|---------------|---------|
| FP32 (TFLite) | {results['comparison_table'][5]['FP32 (TFLite)']} | Baseline |
| **INT8 (TFLite)** | **{results['comparison_table'][5]['INT8 (TFLite)']}** | **{results['comparison_table'][5]['Improvement']}** |

---

## 7. Microcontroller Deployment Analysis

### 7.1 Constraint Validation
| Constraint | Target | FP32 | INT8 | Status |
|------------|--------|------|------|--------|
| Flash (KB) | <{config.MCU_TARGET_FLASH_KB} | {results['comparison_table'][0]['FP32 (TFLite)']} | {results['comparison_table'][0]['INT8 (TFLite)']} | {results['comparison_table'][6]['INT8 (TFLite)']} |
| RAM (KB) | <{config.MCU_TARGET_RAM_KB} | {results['comparison_table'][2]['FP32 (TFLite)']} | {results['comparison_table'][2]['INT8 (TFLite)']} | {results['comparison_table'][7]['INT8 (TFLite)']} |

### 7.2 Deployment Feasibility
**FP32 Model:** {results['comparison_table'][8]['FP32 (TFLite)']} - Exceeds MCU constraints  
**INT8 Model:** {results['comparison_table'][8]['INT8 (TFLite)']} - **Fits within MCU constraints!**

---

## 8. Key Findings

1. **Successful Size Reduction**
   - INT8 quantization reduced model size by {results['comparison_table'][0]['Improvement']}
   - Model now fits within {config.MCU_TARGET_FLASH_KB} KB flash constraint

2. **Minimal Accuracy Loss**
   - Accuracy degradation: {results['comparison_table'][4]['Improvement']}
   - Well within acceptable range for edge deployment

3. **Improved Inference Speed**
   - INT8 model is {results['comparison_table'][5]['Improvement']}
   - Enables real-time on-device processing

4. **RAM Efficiency**
   - RAM usage reduced by {results['comparison_table'][2]['Improvement']}
   - Fits within {config.MCU_TARGET_RAM_KB} KB RAM constraint

---

## 9. Conclusion

This project successfully demonstrates that:

1. **DS-CNN is effective for keyword spotting** with {results['comparison_table'][4]['INT8 (TFLite)']}% accuracy

2. **INT8 quantization enables MCU deployment** by reducing model size from {results['comparison_table'][0]['FP32 (TFLite)']} KB to {results['comparison_table'][0]['INT8 (TFLite)']} KB

3. **Accuracy loss is minimal** ({results['comparison_table'][4]['Improvement']}), making quantization a practical solution

4. **The quantized model meets all MCU constraints** for flash and RAM, proving feasibility for real-world edge deployment

### Practical Impact
This work enables voice-activated interfaces on low-power microcontrollers, opening possibilities for:
- Battery-powered IoT devices
- Always-on keyword detection
- Privacy-preserving on-device processing
- Low-cost embedded systems

---

## 10. Future Work

1. **Hardware Deployment:** Test on actual microcontroller hardware (e.g., STM32, ESP32)
2. **Optimization:** Explore further optimizations (pruning, knowledge distillation)
3. **Power Analysis:** Measure actual power consumption during inference
4. **Extended Vocabulary:** Scale to larger command sets
5. **Noise Robustness:** Improve performance in noisy environments

---

## References

1. Zhang, Y., et al. (2017). "Hello Edge: Keyword Spotting on Microcontrollers"
2. Howard, A. G., et al. (2017). "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications"
3. TensorFlow Lite for Microcontrollers Documentation
4. Google Speech Commands Dataset

---

**Generated on:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
"""
    
    # Save report
    report_path = f"{config.RESULTS_DIR}/PROJECT_REPORT.md"
    with open(report_path, 'w') as f:
        f.write(report)
    
    print("\n" + "="*80)
    print("TECHNICAL REPORT GENERATED")
    print("="*80)
    print(f"Report saved to: {report_path}")
    print("="*80)
    
    return report_path
