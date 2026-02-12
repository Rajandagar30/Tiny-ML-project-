"""
Feature extraction: Convert audio to log-mel spectrograms
"""
import tensorflow as tf
import numpy as np
import librosa
import config


def compute_log_mel_spectrogram_tf(audio):
    """
    Compute log-mel spectrogram using TensorFlow operations
    Suitable for use in tf.data pipelines
    
    Args:
        audio: Audio waveform tensor of shape (audio_length,)
        
    Returns:
        Log-mel spectrogram of shape (time_steps, n_mels, 1)
    """
    # Compute STFT
    stft = tf.signal.stft(
        audio,
        frame_length=config.N_FFT,
        frame_step=config.HOP_LENGTH,
        fft_length=config.N_FFT
    )
    
    # Compute magnitude spectrogram
    magnitude = tf.abs(stft)
    
    # Create mel filterbank
    num_spectrogram_bins = magnitude.shape[-1]
    linear_to_mel_matrix = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=config.N_MELS,
        num_spectrogram_bins=num_spectrogram_bins,
        sample_rate=config.SAMPLE_RATE,
        lower_edge_hertz=config.FMIN,
        upper_edge_hertz=config.FMAX
    )
    
    # Apply mel filterbank
    mel_spectrogram = tf.matmul(magnitude, linear_to_mel_matrix)
    
    # Convert to log scale (with small epsilon to avoid log(0))
    log_mel_spectrogram = tf.math.log(mel_spectrogram + 1e-6)
    
    # Normalize
    mean = tf.math.reduce_mean(log_mel_spectrogram)
    std = tf.math.reduce_std(log_mel_spectrogram)
    log_mel_spectrogram = (log_mel_spectrogram - mean) / (std + 1e-6)
    
    # Pad or truncate to fixed time steps
    current_time_steps = tf.shape(log_mel_spectrogram)[0]
    
    if current_time_steps < config.TIME_STEPS:
        # Pad with zeros
        padding = config.TIME_STEPS - current_time_steps
        log_mel_spectrogram = tf.pad(
            log_mel_spectrogram,
            [[0, padding], [0, 0]]
        )
    else:
        # Truncate
        log_mel_spectrogram = log_mel_spectrogram[:config.TIME_STEPS, :]
    
    # Add channel dimension
    log_mel_spectrogram = tf.expand_dims(log_mel_spectrogram, -1)
    
    return log_mel_spectrogram


def audio_to_features(audio, label):
    """
    Convert audio waveform to log-mel spectrogram features
    
    Args:
        audio: Audio waveform
        label: Label
        
    Returns:
        Tuple of (features, label)
    """
    features = compute_log_mel_spectrogram_tf(audio)
    return features, label


def prepare_features_dataset(dataset, batch_size=32):
    """
    Convert dataset of audio to dataset of features
    
    Args:
        dataset: Dataset of (audio, label) pairs
        batch_size: Batch size for output
        
    Returns:
        Dataset of (features, label) pairs
    """
    # Convert audio to features
    dataset = dataset.map(
        audio_to_features,
        num_parallel_calls=tf.data.AUTOTUNE
    )
    
    # Batch
    dataset = dataset.batch(batch_size)
    
    # Prefetch
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset


def compute_log_mel_spectrogram_librosa(audio, sample_rate=config.SAMPLE_RATE):
    """
    Compute log-mel spectrogram using librosa (for visualization)
    
    Args:
        audio: Audio waveform (numpy array)
        sample_rate: Sample rate
        
    Returns:
        Log-mel spectrogram
    """
    # Compute mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH,
        n_mels=config.N_MELS,
        fmin=config.FMIN,
        fmax=config.FMAX
    )
    
    # Convert to log scale
    log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    
    return log_mel_spec


def visualize_features(audio, label=None, save_path=None):
    """
    Visualize audio waveform and its log-mel spectrogram
    
    Args:
        audio: Audio waveform (numpy array)
        label: Optional label for title
        save_path: Optional path to save figure
    """
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Plot waveform
    time = np.arange(len(audio)) / config.SAMPLE_RATE
    axes[0].plot(time, audio)
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('Amplitude')
    axes[0].set_title(f'Audio Waveform{" - " + str(label) if label else ""}')
    axes[0].grid(True)
    
    # Compute and plot log-mel spectrogram
    log_mel_spec = compute_log_mel_spectrogram_librosa(audio)
    
    img = librosa.display.specshow(
        log_mel_spec,
        sr=config.SAMPLE_RATE,
        hop_length=config.HOP_LENGTH,
        x_axis='time',
        y_axis='mel',
        ax=axes[1],
        cmap='viridis'
    )
    axes[1].set_xlabel('Time (s)')
    axes[1].set_ylabel('Mel Frequency')
    axes[1].set_title('Log-Mel Spectrogram')
    fig.colorbar(img, ax=axes[1], format='%+2.0f dB')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    
    plt.close()
    
    return fig
