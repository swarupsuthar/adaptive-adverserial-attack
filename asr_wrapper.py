# asr_wrapper.py
import numpy as np
import tensorflow as tf
from deepspeech import Model as DSModel

# Character set used for the *surrogate* CTC model
VOCAB = " abcdefghijklmnopqrstuvwxyz'"
NUM_CLASSES = len(VOCAB) + 1  # +1 for CTC blank


class ASRWrapper(object):
    """
    Wraps:
      - DeepSpeech C++ model (for real transcription only, non-differentiable)
      - A small differentiable surrogate network in TensorFlow (for gradients + CTC loss)
    """

    def __init__(self,
                 model_path="asr_model/deepspeech.pbmm",
                 scorer_path="asr_model/deepspeech.scorer",
                 sample_rate=16000):

        self.sample_rate = sample_rate

        # ---- DeepSpeech decode model (no gradients) ----
        self.ds = DSModel(model_path)
        if scorer_path is not None:
            self.ds.enableExternalScorer(scorer_path)

    # ------------------------------------------------------------------
    # Utility: text ↔ ids
    # ------------------------------------------------------------------
    def text_to_ids(self, text):
        """
        Convert text string to array of integer token ids using VOCAB.
        """
        ids = [VOCAB.index(c) for c in text.lower() if c in VOCAB]
        return np.array(ids, dtype=np.int32)

    def transcribe(self, audio_np, sr=None):
        """
        Use DeepSpeech C++ model to transcribe a numpy waveform.
        """
        if sr is None:
            sr = self.sample_rate
        if audio_np.ndim > 1:
            audio_np = audio_np[0]
        return self.ds.stt(audio_np, sr)

    # ------------------------------------------------------------------
    # Differentiable surrogate ASR (TF1 graph)
    # ------------------------------------------------------------------
    def _forward_model(self, waveform):
        """
        waveform: TF tensor [batch, T]
        returns: logits [batch, time_steps, NUM_CLASSES]
        """
        with tf.variable_scope("surrogate_asr", reuse=tf.AUTO_REUSE):
            # 1. STFT -> magnitude spectrogram
            # frame_length=320 (20 ms), frame_step=160 (10 ms)
            stfts = tf.signal.stft(
                waveform,
                frame_length=320,
                frame_step=160,
                fft_length=512,
                window_fn=tf.signal.hann_window
            )  # [B, time, freqs]

            mag = tf.abs(stfts)  # [B, time, freqs]

            # 2. Small 1D conv stack over time dimension
            # Input shape for conv1d: [batch, time, channels]
            x = mag

            conv1 = tf.layers.conv1d(
                x,
                filters=128,
                kernel_size=5,
                padding="same",
                activation=tf.nn.relu,
                name="conv1"
            )

            conv2 = tf.layers.conv1d(
                conv1,
                filters=128,
                kernel_size=5,
                padding="same",
                activation=tf.nn.relu,
                name="conv2"
            )

            logits = tf.layers.conv1d(
                conv2,
                filters=NUM_CLASSES,
                kernel_size=1,
                padding="same",
                activation=None,
                name="logits"
            )  # [B, time, NUM_CLASSES]

        return logits

    def build_diff_graph(self, adv_waveform, transcripts_sparse):
        """
        Build differentiable graph for CTC loss.

        Args:
            adv_waveform: TF tensor [batch, T]
            transcripts_sparse: tf.SparseTensor with label ids

        Returns:
            logits: [batch, time, NUM_CLASSES]
            loss: scalar CTC loss
            seq_len: [batch] int32 sequence lengths (frames)
        """
        logits = self._forward_model(adv_waveform)  # [B, time, C]

        batch_size = tf.shape(logits)[0]
        time_steps = tf.shape(logits)[1]

        # Sequence length (same for all items in batch)
        seq_len = tf.fill([batch_size], time_steps)

        # CTC expects [max_time, batch, num_classes]
        logits_time_major = tf.transpose(logits, [1, 0, 2])

        loss = tf.nn.ctc_loss(
            labels=transcripts_sparse,
            inputs=logits_time_major,
            sequence_length=seq_len,
            time_major=True
        )
        loss = tf.reduce_mean(loss)

        return logits, loss, seq_len
