"""
Main script to run the complete TinyML Keyword Spotting pipeline
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reduce TF logging

import tensorflow as tf
import argparse
import config
from dataset import load_and_prepare_datasets
from train import train_model, evaluate_model, plot_training_history
from quantize import convert_to_tflite_fp32, convert_to_tflite_int8, evaluate_tflite_model, get_tflite_model_info
from evaluate import create_comparison_table, plot_comparison_charts, generate_confusion_matrix, save_results_summary
from report import generate_markdown_report
from features import visualize_features


def run_full_pipeline(skip_training=False, visualize=True):
    """
    Run the complete TinyML pipeline
    
    Args:
        skip_training: If True and model exists, skip training
        visualize: If True, generate visualizations
    """
    print("\n" + "="*80)
    print("TinyML KEYWORD SPOTTING PROJECT")
    print("DS-CNN with INT8 Quantization for Microcontroller Deployment")
    print("="*80)
    
    # -------------------------------------------------------------------------
    # STEP 1: Load and Prepare Dataset
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 1: LOADING AND PREPARING DATASET")
    print("="*80)
    
    train_dataset, val_dataset, test_dataset = load_and_prepare_datasets()
    
    # Visualize sample features if requested
    if visualize:
        print("\nGenerating sample feature visualizations...")
        sample_count = 0
        for audio, label in train_dataset.take(3):
            label_idx = int(label.numpy())
            label_name = (config.COMMANDS + [config.SILENCE_LABEL, config.UNKNOWN_LABEL])[label_idx]
            save_path = f"{config.PLOTS_DIR}/sample_audio_{label_name}_{sample_count}.png"
            visualize_features(audio.numpy(), label=label_name, save_path=save_path)
            sample_count += 1
    
    # -------------------------------------------------------------------------
    # STEP 2: Train FP32 Model
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 2: TRAINING FP32 DS-CNN MODEL")
    print("="*80)
    
    if skip_training and os.path.exists(config.FP32_MODEL_PATH):
        print(f"\nLoading existing model from {config.FP32_MODEL_PATH}")
        model = tf.keras.models.load_model(config.FP32_MODEL_PATH)
    else:
        print("\nTraining new model...")
        model, history = train_model(train_dataset, val_dataset, epochs=config.EPOCHS)
        
        # Plot training history
        if visualize:
            plot_training_history()
    
    # -------------------------------------------------------------------------
    # STEP 3: Evaluate FP32 Model
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 3: EVALUATING FP32 MODEL")
    print("="*80)
    
    fp32_results = evaluate_model(model, test_dataset)
    
    # Generate confusion matrix
    if visualize:
        generate_confusion_matrix(model, test_dataset, model_name='FP32 Model')
    
    # -------------------------------------------------------------------------
    # STEP 4: Convert to TFLite (FP32)
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 4: CONVERTING TO FP32 TFLITE")
    print("="*80)
    
    fp32_tflite_size = convert_to_tflite_fp32(model)
    
    # -------------------------------------------------------------------------
    # STEP 5: Apply INT8 Quantization
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 5: APPLYING INT8 QUANTIZATION")
    print("="*80)
    
    int8_tflite_size = convert_to_tflite_int8(model, train_dataset)
    
    # -------------------------------------------------------------------------
    # STEP 6: Evaluate Quantized Model
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 6: EVALUATING QUANTIZED MODEL")
    print("="*80)
    
    int8_results = evaluate_tflite_model(
        config.INT8_TFLITE_PATH, 
        test_dataset, 
        is_quantized=True
    )
    
    # -------------------------------------------------------------------------
    # STEP 7: Compare and Analyze Results
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 7: COMPARING FP32 vs INT8 MODELS")
    print("="*80)
    
    fp32_tflite_info = get_tflite_model_info(config.FP32_TFLITE_PATH)
    int8_tflite_info = get_tflite_model_info(config.INT8_TFLITE_PATH)
    
    comparison_df = create_comparison_table(
        fp32_results,
        int8_results,
        model,
        config.FP32_TFLITE_PATH,
        config.INT8_TFLITE_PATH
    )
    
    # Plot comparisons
    if visualize:
        plot_comparison_charts(
            fp32_results,
            int8_results,
            fp32_tflite_info,
            int8_tflite_info
        )
    
    # Save results summary
    save_results_summary(fp32_results, int8_results, comparison_df)
    
    # -------------------------------------------------------------------------
    # STEP 8: Generate Technical Report
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("STEP 8: GENERATING TECHNICAL REPORT")
    print("="*80)
    
    report_path = generate_markdown_report()
    
    # -------------------------------------------------------------------------
    # FINAL SUMMARY
    # -------------------------------------------------------------------------
    print("\n" + "="*80)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("="*80)
    
    print("\nGenerated Files:")
    print(f"  1. FP32 Model: {config.FP32_MODEL_PATH}")
    print(f"  2. FP32 TFLite: {config.FP32_TFLITE_PATH}")
    print(f"  3. INT8 TFLite: {config.INT8_TFLITE_PATH}")
    print(f"  4. Comparison Table: {config.RESULTS_TABLE_PATH}")
    print(f"  5. Technical Report: {report_path}")
    print(f"  6. Plots: {config.PLOTS_DIR}/")
    
    print("\n" + "="*80)
    print("SUMMARY OF KEY FINDINGS:")
    print("="*80)
    
    size_reduction = (1 - int8_tflite_info['model_size_kb'] / fp32_tflite_info['model_size_kb']) * 100
    accuracy_loss = (fp32_results['test_accuracy'] - int8_results['accuracy']) * 100
    
    print(f"✓ Model Size: {fp32_tflite_info['model_size_kb']:.2f} KB → {int8_tflite_info['model_size_kb']:.2f} KB ({size_reduction:.1f}% reduction)")
    print(f"✓ Test Accuracy: {fp32_results['test_accuracy']*100:.2f}% → {int8_results['accuracy']*100:.2f}% ({accuracy_loss:.2f}% loss)")
    print(f"✓ MCU Flash Target: <{config.MCU_TARGET_FLASH_KB} KB - {'✓ PASSED' if int8_tflite_info['model_size_kb'] < config.MCU_TARGET_FLASH_KB else '✗ FAILED'}")
    print(f"✓ MCU RAM Target: <{config.MCU_TARGET_RAM_KB} KB - {'✓ PASSED' if int8_tflite_info['estimated_ram_kb'] < config.MCU_TARGET_RAM_KB else '✗ FAILED'}")
    print(f"✓ Deployment Ready: {'YES ✓' if int8_tflite_info['model_size_kb'] < config.MCU_TARGET_FLASH_KB and int8_tflite_info['estimated_ram_kb'] < config.MCU_TARGET_RAM_KB else 'NO ✗'}")
    
    print("\n" + "="*80)
    print("Read the full report in: results/PROJECT_REPORT.md")
    print("="*80)


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='TinyML Keyword Spotting with DS-CNN and INT8 Quantization'
    )
    parser.add_argument(
        '--skip-training',
        action='store_true',
        help='Skip training if model exists'
    )
    parser.add_argument(
        '--no-visualize',
        action='store_true',
        help='Skip generating visualizations'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=config.EPOCHS,
        help=f'Number of training epochs (default: {config.EPOCHS})'
    )
    
    args = parser.parse_args()
    
    # Update config if epochs specified
    if args.epochs != config.EPOCHS:
        config.EPOCHS = args.epochs
    
    # Run pipeline
    run_full_pipeline(
        skip_training=args.skip_training,
        visualize=not args.no_visualize
    )


if __name__ == "__main__":
    main()
