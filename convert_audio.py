# convert_audio.py
import os
import librosa
import soundfile as sf

INPUT_FILE = "data/benign.flac"
OUTPUT_FILE = "data/benign.wav"
TARGET_SR = 16000   # DeepSpeech required sample rate


def convert_flac_to_wav(input_path, output_path, sr=16000):
    print("Loading {} ...".format(input_path))
    audio_np, orig_sr = librosa.load(input_path, sr=sr, mono=True)

    if orig_sr != sr:
        print("Resampled from {} Hz to {} Hz".format(orig_sr, sr))

    sf.write(output_path, audio_np, sr)
    print("Saved WAV to {} at {} Hz".format(output_path, sr))


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    if not os.path.exists(INPUT_FILE):
        print("ERROR: {} not found. Put your benign FLAC there.".format(INPUT_FILE))
    else:
        convert_flac_to_wav(INPUT_FILE, OUTPUT_FILE, TARGET_SR)
