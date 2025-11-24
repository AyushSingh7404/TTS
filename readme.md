# TTS System Setup Guide

## Requirements File (requirements.txt)

```bash
torch>=2.0.0
transformers>=4.35.0
parler-tts>=0.1.0
datasets>=2.14.0
accelerate>=0.24.0
soundfile>=0.12.1
librosa>=0.10.0
python-dotenv>=1.0.0
numpy>=1.24.0
scipy>=1.10.0
```

## Installation Steps

### 1. Create and activate virtual environment
```bash
# Create virtual environment
python -m venv tts_env

# Activate it
source tts_env/bin/activate  # On Linux/Mac
# OR
tts_env\Scripts\activate  # On Windows
```

### 2. Install PyTorch with CUDA support for T4 GPUs
```bash
# For CUDA 11.8 (check your CUDA version with nvidia-smi)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. Install other requirements
```bash
pip install transformers datasets accelerate soundfile librosa python-dotenv numpy scipy
pip install parler-tts
```

### 4. Create .env file
Create a `.env` file in your project directory:
```bash
HF_TOKEN=your_huggingface_token_here
```

## Usage Instructions

### Step 1: Training/Fine-tuning (Optional)
```bash
python train_tts.py
```
- This will fine-tune the model on your data
- The model will be saved to `./fine_tuned_tts/`
- Training uses both GPUs if available, otherwise single GPU

### Step 2: Inference
```bash
python inference_tts.py
```
- This loads the fine-tuned model (or base model as fallback)
- Provides interactive mode and batch processing
- Automatically uses GPU if available, with CPU fallback

## Directory Structure
```
project/
├── .env                    # Environment variables (HF_TOKEN)
├── train_tts.py           # Training script
├── inference_tts.py       # Inference script
├── requirements.txt       # Python dependencies
├── fine_tuned_tts/        # Saved model directory (created after training)
│   ├── pytorch_model.bin
│   ├── config.json
│   └── tokenizer files
├── output/                # Generated audio files
└── batch_output/          # Batch processing output
```

## Quick Test Commands

### Test GPU availability
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Number of GPUs: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")
```

### Test basic inference (without training)
```python
from inference_tts import TTSInference

# This will use the base Parler-TTS model if no fine-tuned model exists
tts = TTSInference(use_gpu=True)
tts.generate_speech(
    text="Hello world, this is a test.",
    output_file="test.wav"
)
```

## Performance Tips

1. **GPU Memory Management**
   - The model uses ~3-4 GB of GPU memory
   - Batch size is set to 2 for training (adjust based on your GPU memory)
   - Uses mixed precision (fp16) for faster inference

2. **Speed Optimization**
   - PyTorch compilation is enabled for faster inference (if PyTorch 2.0+)
   - Model is loaded with `low_cpu_mem_usage=True`
   - Uses CUDA streams for parallel processing

3. **Quality Settings**
   - Sampling rate: 24000 Hz (standard for speech)
   - Temperature: 1.0 (adjust for more/less variation)
   - Max length: 256 tokens (adjust based on text length)

## Troubleshooting

### Issue: CUDA out of memory
**Solution:** Reduce batch size in training script or use single GPU:
```python
training_args = TrainingArguments(
    per_device_train_batch_size=1,  # Reduce from 2 to 1
    gradient_accumulation_steps=8,  # Increase to maintain effective batch size
)
```

### Issue: Model not found
**Solution:** The inference script will automatically fall back to the base Parler-TTS model if your fine-tuned model doesn't exist.

### Issue: Slow inference on CPU
**Solution:** CPU inference is slower but functional. For better performance:
- Ensure PyTorch is properly installed
- Consider using smaller text chunks
- Use batch processing for multiple texts

## Additional Notes

- The system supports English text only (as requested)
- Voice characteristics can be controlled via descriptions
- Audio files are saved as 16-bit PCM WAV files
- The model is based on Parler-TTS Mini (880M parameters)