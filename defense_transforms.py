# defense_transforms.py
import numpy as np
import tensorflow as tf


def down_up_sampling(audio, down_factor=2):
    """
    Simple resampling defense: downsample then upsample using nearest neighbor.

    audio: [batch, T]
    returns: [batch, T]
    """
    audio = tf.cast(audio, tf.float32)
    orig_len = tf.shape(audio)[1]
    new_len = orig_len // down_factor

    # reshape to 4D: [batch, 1, time, 1]
    audio_4d = tf.expand_dims(tf.expand_dims(audio, 1), -1)

    # downsample along "width" dimension
    audio_ds = tf.image.resize_nearest_neighbor(
        audio_4d,
        size=[1, new_len],
        align_corners=False
    )

    # upsample back to original length
    audio_us = tf.image.resize_nearest_neighbor(
        audio_ds,
        size=[1, orig_len],
        align_corners=False
    )

    audio_out = tf.squeeze(audio_us, [1, 3])  # [batch, T]
    return audio_out


def lowpass_filter(audio, cutoff=4000, sr=16000):
    """
    FIR low-pass filter using Hann windowed sinc.

    audio: [batch, T]
    returns: [batch, T]
    """
    audio = tf.cast(audio, tf.float32)
    filter_size = 101

    # t indices
    t = tf.linspace(-float(filter_size // 2), float(filter_size // 2), filter_size)

    # sinc function: sin(2*pi*f_c*t/sr)/(pi*t)
    # handle t=0 separately
    eps = 1e-8
    x = 2.0 * np.pi * float(cutoff) * t / float(sr)
    sinc = tf.where(
        tf.abs(t) < eps,
        tf.ones_like(t),
        tf.sin(x) / (np.pi * t)
    )

    window = tf.signal.hann_window(filter_size, dtype=tf.float32)
    kernel = sinc * window
    kernel = kernel / tf.reduce_sum(kernel)

    # [filter_width, in_channels, out_channels]
    kernel = tf.reshape(kernel, [filter_size, 1, 1])

    audio_exp = tf.expand_dims(audio, -1)  # [batch, T, 1]

    filtered = tf.nn.conv1d(audio_exp, kernel, stride=1, padding="SAME")
    filtered = tf.squeeze(filtered, axis=-1)  # [batch, T]
    return filtered


def get_transform_list():
    """
    List of differentiable-ish defenses used inside the attack
    for the BPDA-style consistency loss.
    """
    return [
        lambda x: down_up_sampling(x, down_factor=2),
        lambda x: down_up_sampling(x, down_factor=4),
        lambda x: lowpass_filter(x, cutoff=4000, sr=16000),
    ]
