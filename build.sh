#!/bin/bash
# Build script for Render - downloads model and cactus runtime, installs dependencies

set -e

# Set HF cache to project directory so it persists between build and deploy
export HF_HOME="/opt/render/project/src/.hf_cache"
export HF_HUB_OFFLINE=0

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

# Download with gdown (handles Google Drive redirects automatically)
echo "Downloading model with gdown..."
gdown "$FILE_ID" -O "$MODEL_DIR/mirage.cact"

# Verify model downloaded
if [ -f "$MODEL_DIR/mirage.cact" ] && [ $(stat -c%s "$MODEL_DIR/mirage.cact") -gt 1000000 ]; then
    echo "Model downloaded successfully: $(ls -lh "$MODEL_DIR/mirage.cact" | awk '{print $5}')"
else
    echo "ERROR: Model download failed or file too small"
    exit 1
fi

echo "Pre-fetching cactus runtime library..."
# Pre-download cactus runtime so it's cached and doesn't need HF at runtime
python -c "
import os
os.environ['HF_HUB_OFFLINE'] = '0'
os.environ['HF_HOME'] = '/opt/render/project/src/.hf_cache'
from cactus.agent.fetch import fetch_library
path = fetch_library()
print(f'Cactus runtime cached at: {path}')
"

# Verify the cached library exists
CACHED_LIB="/opt/render/project/src/.hf_cache/hub/models--Cactus-Compute--cactus/snapshots/*/libcactus.so"
if ls $CACHED_LIB 1> /dev/null 2>&1; then
    echo "Cactus runtime verified in persistent cache"
else
    echo "WARNING: Could not verify cached library"
fi

# Now disable HF for runtime
export HF_HUB_OFFLINE=1
export HF_TOKEN=""

echo "Build complete!"