"""
Configuration file for TinyML Keyword Spotting project
"""
import os

# Dataset Configuration
DATASET_NAME = 'speech_commands'
DATASET_VERSION = 'v0.02'  # Using v2 (12 command words)
COMMANDS = ['yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go']
NUM_CLASSES = len(COMMANDS) + 2  # +2 for 'silence' and 'unknown'
SILENCE_LABEL = 'silence'
UNKNOWN_LABEL = 'unknown'

# Audio Processing Configuration
SAMPLE_RATE = 16000  # Hz
AUDIO_DURATION = 1.0  # seconds
AUDIO_LENGTH = int(SAMPLE_RATE * AUDIO_DURATION)  # 16000 samples

# Feature Extraction Configuration (Log-Mel Spectrogram)
N_FFT = 512  # FFT window size
HOP_LENGTH = 256  # Hop length for STFT
N_MELS = 40  # Number of mel bands
FMIN = 20  # Minimum frequency
FMAX = 4000  # Maximum frequency
TIME_STEPS = 62  # Number of time steps after feature extraction (~1s audio)
FEATURE_SHAPE = (TIME_STEPS, N_MELS, 1)  # (time, frequency, channels)

# Model Configuration (DS-CNN)
MODEL_NAME = 'ds_cnn'
FILTERS = 64  # Number of filters in first layer
KERNEL_SIZE = (3, 3)
STRIDES = (1, 1)
DROPOUT_RATE = 0.2

# Training Configuration
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.1
TEST_SPLIT = 0.1

# Quantization Configuration
QUANTIZATION_DTYPE = 'int8'
REPRESENTATIVE_DATASET_SIZE = 100  # Number of samples for calibration

# Microcontroller Target Constraints
MCU_NAME = "ARM Cortex-M4/M7 (e.g., STM32F7)"
MCU_FLASH_KB = 1024  # 1 MB flash
MCU_RAM_KB = 256  # 256 KB RAM
MCU_TARGET_FLASH_KB = 512  # Target model size < 512 KB
MCU_TARGET_RAM_KB = 100  # Target RAM usage < 100 KB

# Paths
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
MODEL_DIR = os.path.join(PROJECT_DIR, 'models')
RESULTS_DIR = os.path.join(PROJECT_DIR, 'results')
PLOTS_DIR = os.path.join(RESULTS_DIR, 'plots')

# Create directories if they don't exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# Model paths
FP32_MODEL_PATH = os.path.join(MODEL_DIR, 'kws_dscnn_fp32.h5')
FP32_TFLITE_PATH = os.path.join(MODEL_DIR, 'kws_dscnn_fp32.tflite')
INT8_TFLITE_PATH = os.path.join(MODEL_DIR, 'kws_dscnn_int8.tflite')
TRAINING_HISTORY_PATH = os.path.join(RESULTS_DIR, 'training_history.json')
RESULTS_TABLE_PATH = os.path.join(RESULTS_DIR, 'comparison_results.csv')
