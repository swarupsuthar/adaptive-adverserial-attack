# attack_adaptive.py
from __future__ import print_function
import os
import numpy as np
import soundfile as sf
import tensorflow as tf

from asr_wrapper import ASRWrapper, VOCAB
import defense_transforms as dt

# -------------------------------------------------------------------
# Config
# -------------------------------------------------------------------
SR = 16000
MAX_PERTURBATION = 0.5  # L_inf bound on delta (audio is in [-1,1])


# -------------------------------------------------------------------
# Helper I/O functions
# -------------------------------------------------------------------
def load_audio(path, sr=16000):
    audio, rate = sf.read(path)
    if rate != sr:
        raise ValueError("Expected sample rate %d, got %d" % (sr, rate))

    # mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    audio = audio.astype(np.float32)

    # normalize to [-1,1]
    m = np.max(np.abs(audio))
    if m > 0:
        audio = audio / m

    return audio, m


def save_audio(path, audio_np, sr=16000):
    sf.write(path, audio_np, sr)


def read_target_text(path="data/target.txt"):
    with open(path, "r") as f:
        return f.read().strip().lower()


# -------------------------------------------------------------------
# Attack graph
# -------------------------------------------------------------------
def build_attack_graph(orig_wave_np, indices_np, values_np, dense_shape_np, asr):
    """
    orig_wave_np: numpy [1, T]
    indices_np, values_np, dense_shape_np: describe SparseTensor labels
    asr: ASRWrapper instance
    """
    # constants
    x0 = tf.constant(orig_wave_np, dtype=tf.float32)  # [1, T]
    delta = tf.Variable(tf.zeros_like(x0), name="delta")  # trainable perturbation
    adv = x0 + delta  # [1, T]

    # Sparse labels for CTC
    transcripts_sparse = tf.SparseTensor(
        indices=tf.constant(indices_np, dtype=tf.int64),
        values=tf.constant(values_np, dtype=tf.int32),
        dense_shape=tf.constant(dense_shape_np, dtype=tf.int64)
    )

    # ---- ASR loss (CTC on surrogate network) ----
    logits, loss_asr, seq_len = asr.build_diff_graph(adv, transcripts_sparse)

    # ---- Defense loss (BPDA-like) ----
    transform_list = dt.get_transform_list()

    def defense_loss_fn(adv_audio):
        base_logits = tf.stop_gradient(logits)
        loss = 0.0
        for tfm in transform_list:
            adv_t = tfm(adv_audio)              # [1, T]
            logits_t = asr._forward_model(adv_t)  # [1, time, C], same surrogate net
            # make dims compatible
            # base_logits is [1, time, C]; logits_t should have same time dimension
            time_min = tf.minimum(tf.shape(base_logits)[1], tf.shape(logits_t)[1])
            base_cut = base_logits[:, :time_min, :]
            t_cut = logits_t[:, :time_min, :]
            loss += tf.reduce_mean(tf.square(t_cut - base_cut))
        return loss

    loss_def = defense_loss_fn(adv)

    # ---- Distortion loss (L2) ----
    loss_dist = tf.reduce_mean(tf.square(delta))

    # ---- Total loss ----
    alpha = 1.0   # ASR loss weight
    beta = 0.5    # defense consistency loss
    gamma = 1e-6  # tiny L2 weight

    total_loss = alpha * loss_asr + beta * loss_def + gamma * loss_dist

    # Optimizer (only updates delta)
    optimizer = tf.train.AdamOptimizer(learning_rate=1e-2)
    train_op = optimizer.minimize(total_loss, var_list=[delta])

    # Enforce L_inf bound and audio range
    delta_clipped = tf.clip_by_value(delta, -MAX_PERTURBATION, MAX_PERTURBATION)
    adv_final = tf.clip_by_value(x0 + delta_clipped, -1.0, 1.0)

    return adv_final, total_loss, loss_asr, loss_def, loss_dist, train_op


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def run_attack():
    # folders
    os.makedirs("data", exist_ok=True)
    os.makedirs("asr_model", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # 1. Load benign audio
    orig, scale = load_audio("data/benign.wav", SR)
    orig = np.expand_dims(orig, 0)  # [1, T]

    # 2. Initialize ASR wrapper (DeepSpeech model must already be in asr_model/)
    asr = ASRWrapper("asr_model/deepspeech.pbmm",
                     "asr_model/deepspeech.scorer")

    # 3. Prepare target transcript as SparseTensor components
    target_text = read_target_text("data/target.txt")
    token_ids = asr.text_to_ids(target_text)

    if len(token_ids) == 0:
        raise ValueError("Target text produced empty token sequence.")

    max_len = len(token_ids)
    indices = np.array([[0, i] for i in range(max_len)], dtype=np.int64)
    values = np.array(token_ids, dtype=np.int32)
    dense_shape = np.array([1, max_len], dtype=np.int64)

    print("Target text:", repr(target_text))
    print("Token ids:", token_ids.tolist())

    # 4. Build attack graph
    adv_final, total_loss, loss_asr, loss_def, loss_dist, train_op = \
        build_attack_graph(orig, indices, values, dense_shape, asr)

    # 5. Run optimization
    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True

    with tf.Session(config=config) as sess:
        sess.run(tf.global_variables_initializer())

        steps = 200  # you can increase if you want

        for i in range(steps):
            _, tl, la, ld, ldist = sess.run(
                [train_op, total_loss, loss_asr, loss_def, loss_dist]
            )

            if i % 20 == 0 or i == steps - 1:
                adv_np_now = sess.run(adv_final)
                pred_txt = asr.transcribe(adv_np_now[0], SR)
                print("[{:3d}] total={:.4f} asr={:.4f} def={:.4f} dist={:.8f} | pred='{}'".format(
                    i, tl, la, ld, ldist, pred_txt))

        adv_np = sess.run(adv_final)

    # 6. Save and print final results
    save_audio("outputs/adv.wav", adv_np[0], SR)

    print("\n--- Final Transcription ---")
    print("Benign:     ", asr.transcribe(orig[0], SR))
    print("Adversarial:", asr.transcribe(adv_np[0], SR))
    print("Saved to outputs/adv.wav")


if __name__ == "__main__":
    run_attack()
