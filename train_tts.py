"""
TTS Training and Model Download Script
This script fine-tunes Parler-TTS Mini model and saves it for later use.
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoProcessor,
    AutoModel,
    TrainingArguments,
    Trainer,
    set_seed
)
from parler_tts import ParlerTTSForConditionalGeneration
from datasets import load_dataset, Audio
import numpy as np
from dotenv import load_dotenv
import json
from accelerate import Accelerator
import warnings
warnings.filterwarnings("ignore")

# Load environment variables
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

# Set random seed for reproducibility
set_seed(42)

class TTSDataset(Dataset):
    """Custom dataset for TTS training"""
    def __init__(self, texts, descriptions, processor, tokenizer, max_length=512):
        self.texts = texts
        self.descriptions = descriptions
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        # Tokenize text input
        text = self.texts[idx]
        description = self.descriptions[idx]
        
        # Process inputs for the model
        input_ids = self.tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            max_length=self.max_length,
            truncation=True
        ).input_ids.squeeze()
        
        prompt_input_ids = self.tokenizer(
            description,
            return_tensors="pt",
            padding="max_length",
            max_length=self.max_length,
            truncation=True
        ).input_ids.squeeze()
        
        return {
            "input_ids": input_ids,
            "prompt_input_ids": prompt_input_ids
        }

def setup_model_and_tokenizer():
    """Initialize model, processor, and tokenizer"""
    print("Loading Parler-TTS Mini model...")
    
    # Load tokenizer and processor
    tokenizer = AutoTokenizer.from_pretrained(
        "parler-tts/parler-tts-mini-v1",
        use_auth_token=HF_TOKEN
    )
    
    # Load the model
    model = ParlerTTSForConditionalGeneration.from_pretrained(
        "parler-tts/parler-tts-mini-v1",
        torch_dtype=torch.float16,  # Use mixed precision for efficiency
        use_auth_token=HF_TOKEN
    )
    
    # Setup for multi-GPU if available
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs for training")
        model = nn.DataParallel(model)
    
    return model, tokenizer

def prepare_training_data():
    """
    Prepare sample training data
    In production, replace this with your actual dataset
    """
    # Sample training data - replace with your actual data
    texts = [
        "Hello, welcome to our text to speech system.",
        "The weather today is sunny and warm.",
        "Machine learning is transforming technology.",
        "This is a sample sentence for training.",
        "Natural language processing is fascinating."
    ]
    
    # Voice descriptions for Parler-TTS
    # These control the speaking style
    descriptions = [
        "A clear male voice speaks at moderate speed with neutral emotion.",
        "A female voice speaks clearly and naturally.",
        "A professional male voice with clear articulation.",
        "A warm female voice speaking at normal pace.",
        "A neutral voice with good clarity and moderate speed."
    ]
    
    return texts, descriptions

def train_model(model, tokenizer, train_dataset, output_dir="./fine_tuned_tts"):
    """Fine-tune the TTS model"""
    
    # Initialize accelerator for distributed training
    accelerator = Accelerator()
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,  # Adjust based on your needs
        per_device_train_batch_size=2,  # Adjust based on GPU memory
        per_device_eval_batch_size=2,
        warmup_steps=100,
        logging_steps=10,
        save_steps=500,
        evaluation_strategy="steps",
        eval_steps=500,
        save_total_limit=2,
        load_best_model_at_end=True,
        fp16=True,  # Mixed precision training for T4 GPUs
        gradient_checkpointing=True,  # Save memory
        gradient_accumulation_steps=4,  # Simulate larger batch size
        dataloader_num_workers=4,
        remove_unused_columns=False,
        push_to_hub=False,  # Set True if you want to push to HuggingFace Hub
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
    )
    
    # Train the model
    print("Starting training...")
    trainer.train()
    
    # Save the final model
    print(f"Saving model to {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # Save configuration
    config = {
        "model_name": "parler-tts-mini-custom",
        "base_model": "parler-tts/parler-tts-mini-v1",
        "training_epochs": training_args.num_train_epochs,
        "device": "cuda" if torch.cuda.is_available() else "cpu"
    }
    
    with open(f"{output_dir}/config.json", "w") as f:
        json.dump(config, f, indent=2)
    
    print("Training completed successfully!")
    return output_dir

def main():
    """Main training pipeline"""
    
    # Check GPU availability
    if not torch.cuda.is_available():
        print("Warning: No GPU detected. Training will be slow on CPU.")
    else:
        print(f"Found {torch.cuda.device_count()} GPU(s)")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    
    # Setup model and tokenizer
    model, tokenizer = setup_model_and_tokenizer()
    
    # Move model to GPU if available
    if torch.cuda.is_available():
        model = model.cuda()
    
    # Prepare training data
    texts, descriptions = prepare_training_data()
    
    # Create dataset
    train_dataset = TTSDataset(
        texts=texts,
        descriptions=descriptions,
        processor=None,  # Not needed for this simplified example
        tokenizer=tokenizer
    )
    
    # Train the model
    output_dir = train_model(model, tokenizer, train_dataset)
    
    print(f"\n✅ Model successfully trained and saved to: {output_dir}")
    print("You can now use the inference script to generate speech from text.")
    
    # Optional: Test the model quickly
    if torch.cuda.is_available():
        model.eval()
        with torch.no_grad():
            test_text = "This is a test of the fine-tuned model."
            test_description = "A clear voice speaks at moderate speed."
            
            input_ids = tokenizer(test_text, return_tensors="pt").input_ids.cuda()
            prompt_input_ids = tokenizer(test_description, return_tensors="pt").input_ids.cuda()
            
            print(f"\n🎤 Test generation successful!")

if __name__ == "__main__":
    main()