#!/bin/bash
# Build script for Render - downloads model and installs dependencies

set -e

# Disable Hugging Face Hub completely
export HF_HUB_OFFLINE=1
export HF_TOKEN=""

echo "Installing Python dependencies..."
pip install -r requirements.txt

echo "Downloading Mirage model from Google Drive..."
MODEL_DIR="Model"
mkdir -p "$MODEL_DIR"

# Get file ID from environment variable
FILE_ID="${GOOGLE_DRIVE_FILE_ID}"
if [ -z "$FILE_ID" ]; then
    echo "ERROR: GOOGLE_DRIVE_FILE_ID environment variable not set"
    exit 1
fi

MODEL_URL="https://drive.google.com/uc?export=download&id=$FILE_ID"
MODEL_PATH="$MODEL_DIR/mirage.cact"

# Download with gdown (handles Google Drive redirects automatically)
echo "Downloading model with gdown..."
gdown "$FILE_ID" -O "$MODEL_PATH"

# Verify model downloaded
if [ -f "$MODEL_PATH" ] && [ $(stat -c%s "$MODEL_PATH") -gt 1000000 ]; then
    echo "Model downloaded successfully: $(ls -lh "$MODEL_PATH" | awk '{print $5}')"
else
    echo "ERROR: Model download failed or file too small"
    exit 1
fi

echo "Build complete!"