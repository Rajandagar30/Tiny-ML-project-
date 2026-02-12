"""
Dataset loading and preprocessing for Google Speech Commands
"""
import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import librosa
from typing import Tuple, Dict
import config


def load_speech_commands_dataset():
    """
    Load the Google Speech Commands dataset using TensorFlow Datasets
    
    Returns:
        Tuple of (train_ds, val_ds, test_ds)
    """
    print(f"Loading Speech Commands dataset ({config.DATASET_VERSION})...")
    
    # Load the dataset
    ds, info = tfds.load(
        config.DATASET_NAME,
        split=['train', 'validation', 'test'],
        with_info=True,
        shuffle_files=True
    )
    
    train_ds, val_ds, test_ds = ds
    
    print(f"Dataset loaded successfully!")
    print(f"Total training samples: {info.splits['train'].num_examples}")
    print(f"Total validation samples: {info.splits['validation'].num_examples}")
    print(f"Total test samples: {info.splits['test'].num_examples}")
    
    return train_ds, val_ds, test_ds, info


def get_label_from_audio(audio_dict):
    """Extract label from the dataset dictionary"""
    return audio_dict['label']


def filter_by_commands(dataset, info):
    """
    Filter dataset to only include target commands, silence, and unknown
    
    Args:
        dataset: TensorFlow dataset
        info: Dataset info from tfds
        
    Returns:
        Filtered dataset with remapped labels
    """
    # Get all label names
    all_labels = info.features['label'].names
    
    # Create label mapping
    # Target commands get their own labels (0 to len(COMMANDS)-1)
    # Silence gets label len(COMMANDS)
    # All other commands become 'unknown' with label len(COMMANDS)+1
    
    target_command_indices = tf.constant([all_labels.index(cmd) for cmd in config.COMMANDS], dtype=tf.int64)
    
    def remap_labels(example):
        audio = example['audio']
        label = example['label']
        
        # Check if label is one of our target commands using TensorFlow operations
        # Find where label matches target_command_indices
        matches = tf.equal(target_command_indices, label)
        
        # If any match is found, use that index; otherwise use 'unknown' label
        is_target = tf.reduce_any(matches)
        target_idx = tf.cast(tf.argmax(tf.cast(matches, tf.int32)), tf.int64)
        
        # Default to 'unknown' label (last class)
        unknown_label = tf.constant(config.NUM_CLASSES - 1, dtype=tf.int64)
        
        new_label = tf.cond(is_target, lambda: target_idx, lambda: unknown_label)
        
        return {'audio': audio, 'label': new_label}
    
    dataset = dataset.map(remap_labels, num_parallel_calls=tf.data.AUTOTUNE)
    
    return dataset


def add_silence_samples(dataset, num_silence=1000):
    """
    Add artificial silence samples to the dataset
    
    Args:
        dataset: TensorFlow dataset
        num_silence: Number of silence samples to add
        
    Returns:
        Dataset with added silence samples
    """
    silence_label = config.NUM_CLASSES - 2  # Second to last label is silence
    
    def create_silence_sample(_):
        # Create silent audio (small random noise) matching original dataset format
        # Use int16 to match the original audio format from tfds
        audio = tf.cast(tf.random.normal([config.AUDIO_LENGTH], mean=0.0, stddev=10.0), tf.int16)
        return {'audio': audio, 'label': tf.constant(silence_label, dtype=tf.int64)}
    
    silence_ds = tf.data.Dataset.range(num_silence).map(
        create_silence_sample, 
        num_parallel_calls=tf.data.AUTOTUNE
    )
    
    # Concatenate with original dataset
    dataset = dataset.concatenate(silence_ds)
    
    return dataset


def preprocess_audio(audio, label):
    """
    Preprocess raw audio to fixed length
    
    Args:
        audio: Raw audio waveform
        label: Label
        
    Returns:
        Tuple of (processed_audio, label)
    """
    # Ensure audio is float32
    audio = tf.cast(audio, tf.float32)
    
    # Pad or truncate to fixed length
    audio_length = tf.shape(audio)[0]
    
    if audio_length < config.AUDIO_LENGTH:
        # Pad with zeros
        padding = config.AUDIO_LENGTH - audio_length
        audio = tf.pad(audio, [[0, padding]])
    else:
        # Truncate
        audio = audio[:config.AUDIO_LENGTH]
    
    # Normalize to [-1, 1]
    audio = audio / tf.reduce_max(tf.abs(audio) + 1e-6)
    
    return audio, label


def prepare_dataset(dataset, batch_size=None, shuffle=True, augment=False):
    """
    Prepare dataset for training/evaluation
    
    Args:
        dataset: TensorFlow dataset
        batch_size: Batch size (None for no batching)
        shuffle: Whether to shuffle
        augment: Whether to apply data augmentation
        
    Returns:
        Prepared dataset
    """
    # Extract audio and label
    dataset = dataset.map(
        lambda x: (x['audio'], x['label']),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    
    # Preprocess audio
    dataset = dataset.map(
        preprocess_audio,
        num_parallel_calls=tf.data.AUTOTUNE
    )
    
    # Shuffle if needed
    if shuffle:
        dataset = dataset.shuffle(buffer_size=1000)
    
    # Batch if batch_size is provided
    if batch_size:
        dataset = dataset.batch(batch_size)
    
    # Prefetch for performance
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset


def get_dataset_info(dataset):
    """Get information about the dataset"""
    total_count = 0
    label_counts = {}
    
    for _, label in dataset:
        total_count += 1
        label_int = int(label.numpy())
        label_counts[label_int] = label_counts.get(label_int, 0) + 1
    
    return total_count, label_counts


def load_and_prepare_datasets() -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """
    Main function to load and prepare all datasets
    
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    # Load raw datasets
    train_ds, val_ds, test_ds, info = load_speech_commands_dataset()
    
    # Filter to target commands and remap labels
    print("\nFiltering and remapping labels...")
    train_ds = filter_by_commands(train_ds, info)
    val_ds = filter_by_commands(val_ds, info)
    test_ds = filter_by_commands(test_ds, info)
    
    # Add silence samples to training set
    print(f"Adding silence samples to training set...")
    train_ds = add_silence_samples(train_ds, num_silence=2000)
    val_ds = add_silence_samples(val_ds, num_silence=500)
    test_ds = add_silence_samples(test_ds, num_silence=500)
    
    # Prepare datasets
    print("\nPreparing datasets...")
    train_dataset = prepare_dataset(train_ds, batch_size=None, shuffle=True)
    val_dataset = prepare_dataset(val_ds, batch_size=None, shuffle=False)
    test_dataset = prepare_dataset(test_ds, batch_size=None, shuffle=False)
    
    print(f"\nDataset preparation complete!")
    print(f"Number of classes: {config.NUM_CLASSES}")
    print(f"Classes: {config.COMMANDS + [config.SILENCE_LABEL, config.UNKNOWN_LABEL]}")
    
    return train_dataset, val_dataset, test_dataset
