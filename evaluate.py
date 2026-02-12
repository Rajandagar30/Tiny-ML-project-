"""
Evaluation and comparison script for FP32 vs INT8 models
"""
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import config
from model import get_model_summary, estimate_ram_usage
from quantize import get_tflite_model_info
import tensorflow as tf


def create_comparison_table(fp32_results, int8_results, fp32_model, 
                           fp32_tflite_path, int8_tflite_path):
    """
    Create comprehensive comparison table for FP32 vs INT8 models
    
    Args:
        fp32_results: FP32 evaluation results
        int8_results: INT8 evaluation results
        fp32_model: Keras FP32 model
        fp32_tflite_path: Path to FP32 TFLite model
        int8_tflite_path: Path to INT8 TFLite model
        
    Returns:
        DataFrame with comparison
    """
    print("\n" + "="*80)
    print("CREATING COMPARISON TABLE")
    print("="*80)
    
    # Get model info
    fp32_summary = get_model_summary(fp32_model)
    fp32_ram = estimate_ram_usage(fp32_model)
    fp32_tflite_info = get_tflite_model_info(fp32_tflite_path)
    int8_tflite_info = get_tflite_model_info(int8_tflite_path)
    
    # Create comparison data
    comparison = {
        'Metric': [
            'Model Size (KB)',
            'Model Size (MB)',
            'RAM Usage (KB)',
            'Parameters',
            'Test Accuracy (%)',
            'Avg Inference Time (ms)',
            'MCU Flash Constraint Met',
            'MCU RAM Constraint Met',
            'Suitable for MCU Deployment'
        ],
        'FP32 (Keras)': [
            f"{fp32_summary['model_size_kb']:.2f}",
            f"{fp32_summary['model_size_mb']:.2f}",
            f"{fp32_ram['total_activation_kb']:.2f}",
            f"{fp32_summary['total_params']:,}",
            f"{fp32_results['test_accuracy']*100:.2f}",
            f"{fp32_results['avg_inference_time_ms']:.2f}",
            "❌" if fp32_summary['model_size_kb'] > config.MCU_TARGET_FLASH_KB else "✓",
            "❌" if fp32_ram['total_activation_kb'] > config.MCU_TARGET_RAM_KB else "✓",
            "❌"
        ],
        'FP32 (TFLite)': [
            f"{fp32_tflite_info['model_size_kb']:.2f}",
            f"{fp32_tflite_info['model_size_kb']/1024:.2f}",
            f"{fp32_tflite_info['estimated_ram_kb']:.2f}",
            f"{fp32_summary['total_params']:,}",
            f"{fp32_results['test_accuracy']*100:.2f}",
            f"{fp32_results['avg_inference_time_ms']:.2f}",
            "❌" if fp32_tflite_info['model_size_kb'] > config.MCU_TARGET_FLASH_KB else "✓",
            "❌" if fp32_tflite_info['estimated_ram_kb'] > config.MCU_TARGET_RAM_KB else "✓",
            "❌" if (fp32_tflite_info['model_size_kb'] > config.MCU_TARGET_FLASH_KB or 
                     fp32_tflite_info['estimated_ram_kb'] > config.MCU_TARGET_RAM_KB) else "✓"
        ],
        'INT8 (TFLite)': [
            f"{int8_tflite_info['model_size_kb']:.2f}",
            f"{int8_tflite_info['model_size_kb']/1024:.2f}",
            f"{int8_tflite_info['estimated_ram_kb']:.2f}",
            f"{fp32_summary['total_params']:,}",
            f"{int8_results['accuracy']*100:.2f}",
            f"{int8_results['avg_inference_time_ms']:.2f}",
            "✓" if int8_tflite_info['model_size_kb'] < config.MCU_TARGET_FLASH_KB else "❌",
            "✓" if int8_tflite_info['estimated_ram_kb'] < config.MCU_TARGET_RAM_KB else "❌",
            "✓" if (int8_tflite_info['model_size_kb'] < config.MCU_TARGET_FLASH_KB and 
                     int8_tflite_info['estimated_ram_kb'] < config.MCU_TARGET_RAM_KB) else "❌"
        ]
    }
    
    # Calculate improvements
    size_reduction = (1 - int8_tflite_info['model_size_kb'] / fp32_tflite_info['model_size_kb']) * 100
    ram_reduction = (1 - int8_tflite_info['estimated_ram_kb'] / fp32_tflite_info['estimated_ram_kb']) * 100
    accuracy_loss = (fp32_results['test_accuracy'] - int8_results['accuracy']) * 100
    speedup = fp32_results['avg_inference_time_ms'] / int8_results['avg_inference_time_ms']
    
    comparison['Improvement'] = [
        f"{size_reduction:.1f}% reduction",
        f"{size_reduction:.1f}% reduction",
        f"{ram_reduction:.1f}% reduction",
        "Same",
        f"{accuracy_loss:.2f}% loss" if accuracy_loss > 0 else f"{-accuracy_loss:.2f}% gain",
        f"{speedup:.2f}x faster" if speedup > 1 else f"{1/speedup:.2f}x slower",
        "-",
        "-",
        "-"
    ]
    
    df = pd.DataFrame(comparison)
    
    # Save to CSV
    df.to_csv(config.RESULTS_TABLE_PATH, index=False)
    print(f"\nComparison table saved to: {config.RESULTS_TABLE_PATH}")
    
    # Print table
    print("\n" + "-"*80)
    print("COMPARISON TABLE:")
    print("-"*80)
    print(df.to_string(index=False))
    print("-"*80)
    
    # Print key findings
    print("\n" + "="*80)
    print("KEY FINDINGS:")
    print("="*80)
    print(f"✓ Model size reduction: {size_reduction:.1f}%")
    print(f"✓ RAM usage reduction: {ram_reduction:.1f}%")
    print(f"✓ Accuracy loss: {accuracy_loss:.2f}%")
    print(f"✓ Inference speedup: {speedup:.2f}x")
    print(f"✓ INT8 model fits MCU constraints: "
          f"{'YES ✓' if int8_tflite_info['model_size_kb'] < config.MCU_TARGET_FLASH_KB and int8_tflite_info['estimated_ram_kb'] < config.MCU_TARGET_RAM_KB else 'NO ❌'}")
    print(f"✓ FP32 model fits MCU constraints: "
          f"{'YES ✓' if fp32_tflite_info['model_size_kb'] < config.MCU_TARGET_FLASH_KB and fp32_tflite_info['estimated_ram_kb'] < config.MCU_TARGET_RAM_KB else 'NO ❌'}")
    print("="*80)
    
    return df


def plot_comparison_charts(fp32_results, int8_results, fp32_tflite_info, int8_tflite_info):
    """
    Create visualization comparing FP32 and INT8 models
    
    Args:
        fp32_results: FP32 evaluation results
        int8_results: INT8 evaluation results
        fp32_tflite_info: FP32 TFLite model info
        int8_tflite_info: INT8 TFLite model info
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Model Size Comparison
    models = ['FP32', 'INT8']
    sizes = [fp32_tflite_info['model_size_kb'], int8_tflite_info['model_size_kb']]
    colors = ['#ff6b6b', '#51cf66']
    
    axes[0, 0].bar(models, sizes, color=colors, alpha=0.7, edgecolor='black')
    axes[0, 0].axhline(y=config.MCU_TARGET_FLASH_KB, color='red', linestyle='--', 
                       linewidth=2, label=f'MCU Constraint ({config.MCU_TARGET_FLASH_KB} KB)')
    axes[0, 0].set_ylabel('Size (KB)', fontsize=12)
    axes[0, 0].set_title('Model Size Comparison', fontsize=14, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for i, v in enumerate(sizes):
        axes[0, 0].text(i, v + 10, f'{v:.1f} KB', ha='center', va='bottom', fontweight='bold')
    
    # 2. RAM Usage Comparison
    ram_usage = [fp32_tflite_info['estimated_ram_kb'], int8_tflite_info['estimated_ram_kb']]
    
    axes[0, 1].bar(models, ram_usage, color=colors, alpha=0.7, edgecolor='black')
    axes[0, 1].axhline(y=config.MCU_TARGET_RAM_KB, color='red', linestyle='--', 
                       linewidth=2, label=f'MCU Constraint ({config.MCU_TARGET_RAM_KB} KB)')
    axes[0, 1].set_ylabel('RAM (KB)', fontsize=12)
    axes[0, 1].set_title('RAM Usage Comparison', fontsize=14, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for i, v in enumerate(ram_usage):
        axes[0, 1].text(i, v + 2, f'{v:.1f} KB', ha='center', va='bottom', fontweight='bold')
    
    # 3. Accuracy Comparison
    accuracies = [fp32_results['test_accuracy']*100, int8_results['accuracy']*100]
    
    axes[1, 0].bar(models, accuracies, color=colors, alpha=0.7, edgecolor='black')
    axes[1, 0].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1, 0].set_title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
    axes[1, 0].set_ylim([min(accuracies)-5, 100])
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for i, v in enumerate(accuracies):
        axes[1, 0].text(i, v + 0.5, f'{v:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    # 4. Inference Time Comparison
    inference_times = [fp32_results['avg_inference_time_ms'], int8_results['avg_inference_time_ms']]
    
    axes[1, 1].bar(models, inference_times, color=colors, alpha=0.7, edgecolor='black')
    axes[1, 1].set_ylabel('Time (ms)', fontsize=12)
    axes[1, 1].set_title('Average Inference Time', fontsize=14, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for i, v in enumerate(inference_times):
        axes[1, 1].text(i, v + 0.5, f'{v:.2f} ms', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    save_path = f"{config.PLOTS_DIR}/model_comparison.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nComparison plots saved to: {save_path}")
    
    plt.close()


def generate_confusion_matrix(model, test_dataset, model_name='Model'):
    """
    Generate confusion matrix for model predictions
    
    Args:
        model: Keras model or TFLite interpreter
        test_dataset: Test dataset
        model_name: Name for plot title
    """
    from sklearn.metrics import confusion_matrix, classification_report
    import seaborn as sns
    from features import prepare_features_dataset
    
    print(f"\nGenerating confusion matrix for {model_name}...")
    
    # Get predictions
    test_features = prepare_features_dataset(test_dataset, batch_size=32)
    
    y_true = []
    y_pred = []
    
    for features, labels in test_features:
        predictions = model.predict(features, verbose=0)
        y_pred.extend(np.argmax(predictions, axis=1))
        y_true.extend(labels.numpy())
    
    # Create confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Class names
    class_names = config.COMMANDS + [config.SILENCE_LABEL, config.UNKNOWN_LABEL]
    
    # Plot
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    save_path = f"{config.PLOTS_DIR}/confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Confusion matrix saved to: {save_path}")
    
    plt.close()
    
    # Print classification report
    print("\n" + "-"*80)
    print(f"Classification Report - {model_name}")
    print("-"*80)
    print(classification_report(y_true, y_pred, target_names=class_names))
    print("-"*80)


def save_results_summary(fp32_results, int8_results, comparison_df):
    """
    Save comprehensive results summary to JSON
    
    Args:
        fp32_results: FP32 evaluation results
        int8_results: INT8 evaluation results
        comparison_df: Comparison DataFrame
    """
    summary = {
        'project': 'TinyML Keyword Spotting with DS-CNN',
        'dataset': config.DATASET_NAME,
        'num_classes': config.NUM_CLASSES,
        'classes': config.COMMANDS + [config.SILENCE_LABEL, config.UNKNOWN_LABEL],
        'mcu_target': {
            'name': config.MCU_NAME,
            'flash_kb': config.MCU_FLASH_KB,
            'ram_kb': config.MCU_RAM_KB,
            'target_flash_kb': config.MCU_TARGET_FLASH_KB,
            'target_ram_kb': config.MCU_TARGET_RAM_KB
        },
        'fp32_results': fp32_results,
        'int8_results': int8_results,
        'comparison_table': comparison_df.to_dict('records')
    }
    
    save_path = f"{config.RESULTS_DIR}/results_summary.json"
    with open(save_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nResults summary saved to: {save_path}")
