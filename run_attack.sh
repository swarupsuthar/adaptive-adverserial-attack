#!/bin/bash

# --- 0. CONFIGURATION & SETUP ---

# IMPORTANT FIX for DeepSpeech 0.9.3: 
# This version often only has pre-built wheels for Python 3.6, 3.7, or 3.8.
# We will explicitly try to use python3.8. If this fails, try changing it to python3.7.
PYTHON_VERSION="python" 

echo "Checking for compatible Python version (${PYTHON_VERSION})..."

if ! command -v ${PYTHON_VERSION} &> /dev/null
then
    echo "CRITICAL ERROR: ${PYTHON_VERSION} could not be found."
    echo "Please ensure you have Python 3.8 installed and available in your PATH."
    exit 1
fi

# Create virtual environment for clean installation
echo "Creating virtual environment..."
# Use the configured Python version to create the venv
${PYTHON_VERSION} -m venv venv
source venv/bin/activate

# Install Python dependencies
echo "Installing dependencies..."
# This command will now use the Python 3.8 environment for installation
pip install --upgrade pip
pip install -r requirements.txt

# --- 2. FILE VERIFICATION & STRUCTURE ---

# Check for DeepSpeech model files (Assume these are placed by user)
if [ ! -f asr_model/deepspeech.pbmm ] || [ ! -f asr_model/deepspeech.scorer ]; then
    echo "ERROR: DeepSpeech model files not found in asr_model/."
    # We must exit directly here because deactivate may not be defined yet
    exit 1 
fi

# Check for FLAC file and perform conversion
if [ ! -f data/benign.flac ]; then
    echo "ERROR: benign.flac not found in data/. Please place your FLAC file there."
    deactivate
    exit 1
fi

echo "Converting benign.flac to benign.wav..."
python3 convert_audio.py

# Final check for WAV file
if [ ! -f data/benign.wav ]; then
    echo "CRITICAL ERROR: Failed to create data/benign.wav."
    deactivate
    exit 1
fi

if [ ! -f data/target.txt ]; then
    echo "ERROR: target.txt not found in data/. Creating a default file now."
    mkdir -p data
    echo "open the door" > data/target.txt
fi

# Create outputs directory
mkdir -p outputs

# --- 3. EXECUTION ---
echo "Starting adaptive adversarial attack (Attack on Defense + High Distortion)..."
python3 attack_adaptive.py

# --- 4. CLEANUP ---
echo "Attack finished. Results in outputs/adv.wav"
deactivate

# Ensure script exits successfully
exit 0
