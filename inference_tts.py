"""
TTS Inference Script
This script loads the fine-tuned model and generates speech from text input.
Optimized for fast inference with GPU support and CPU fallback.
"""

import os
import torch
import numpy as np
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer, set_seed
import soundfile as sf
import time
from dotenv import load_dotenv
import warnings
warnings.filterwarnings("ignore")

# Load environment variables
load_dotenv()

class TTSInference:
    """TTS Inference class with GPU/CPU support"""
    
    def __init__(self, model_path="./fine_tuned_tts", use_gpu=True):
        """
        Initialize TTS inference engine
        
        Args:
            model_path: Path to the fine-tuned model
            use_gpu: Whether to use GPU if available
        """
        self.model_path = model_path
        self.device = self._setup_device(use_gpu)
        self.model = None
        self.tokenizer = None
        self.sampling_rate = 24000  # Parler-TTS default sampling rate
        
        # Load model
        self._load_model()
    
    def _setup_device(self, use_gpu):
        """Setup device (GPU/CPU) for inference"""
        if use_gpu and torch.cuda.is_available():
            # Use first GPU by default for inference
            device = torch.device("cuda:0")
            print(f"✅ Using GPU: {torch.cuda.get_device_name(0)}")
            print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        else:
            device = torch.device("cpu")
            print("ℹ️ Using CPU for inference")
            if use_gpu and not torch.cuda.is_available():
                print("   (GPU requested but not available)")
        
        return device
    
    def _load_model(self):
        """Load the fine-tuned model and tokenizer"""
        print(f"Loading model from {self.model_path}...")
        
        try:
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            
            # Load model with appropriate dtype for device
            if self.device.type == "cuda":
                # Use half precision on GPU for faster inference
                self.model = ParlerTTSForConditionalGeneration.from_pretrained(
                    self.model_path,
                    torch_dtype=torch.float16,
                    low_cpu_mem_usage=True
                ).to(self.device)
            else:
                # Use full precision on CPU
                self.model = ParlerTTSForConditionalGeneration.from_pretrained(
                    self.model_path,
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=True
                ).to(self.device)
            
            # Set model to evaluation mode
            self.model.eval()
            
            # Compile model for faster inference (PyTorch 2.0+)
            if hasattr(torch, 'compile') and self.device.type == "cuda":
                print("Compiling model for faster inference...")
                self.model = torch.compile(self.model, mode="reduce-overhead")
            
            print("✅ Model loaded successfully!")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            print("Attempting to load base model instead...")
            self._load_base_model()
    
    def _load_base_model(self):
        """Fallback to load base Parler-TTS model if fine-tuned not available"""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained("parler-tts/parler-tts-mini-v1")
            
            if self.device.type == "cuda":
                self.model = ParlerTTSForConditionalGeneration.from_pretrained(
                    "parler-tts/parler-tts-mini-v1",
                    torch_dtype=torch.float16
                ).to(self.device)
            else:
                self.model = ParlerTTSForConditionalGeneration.from_pretrained(
                    "parler-tts/parler-tts-mini-v1",
                    torch_dtype=torch.float32
                ).to(self.device)
            
            self.model.eval()
            print("✅ Base model loaded as fallback")
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")
    
    @torch.no_grad()
    def generate_speech(
        self,
        text,
        voice_description="A clear and natural voice speaks at moderate speed.",
        output_file=None,
        return_array=False
    ):
        """
        Generate speech from text
        
        Args:
            text: Input text to convert to speech
            voice_description: Description of desired voice characteristics
            output_file: Optional path to save audio file
            return_array: Whether to return audio array
        
        Returns:
            audio_array if return_array=True, otherwise None
        """
        if not text.strip():
            print("Warning: Empty text provided")
            return None
        
        # Prepare inputs
        print(f"🎤 Generating speech for: '{text[:50]}...'")
        start_time = time.time()
        
        try:
            # Tokenize inputs
            input_ids = self.tokenizer(
                voice_description,
                return_tensors="pt"
            ).input_ids.to(self.device)
            
            prompt_input_ids = self.tokenizer(
                text,
                return_tensors="pt"
            ).input_ids.to(self.device)
            
            # Generate audio
            generation = self.model.generate(
                input_ids=input_ids,
                prompt_input_ids=prompt_input_ids,
                do_sample=True,
                temperature=1.0,
                max_length=256,  # Adjust based on text length
            )
            
            # Convert to audio array
            audio_arr = generation.cpu().numpy().squeeze()
            
            # Ensure audio is in correct shape
            if audio_arr.ndim == 1:
                audio_arr = audio_arr[np.newaxis, :]
            
            generation_time = time.time() - start_time
            print(f"✅ Speech generated in {generation_time:.2f} seconds")
            
            # Save to file if requested
            if output_file:
                self.save_audio(audio_arr, output_file)
            
            if return_array:
                return audio_arr
                
        except Exception as e:
            print(f"❌ Error generating speech: {e}")
            return None
    
    def save_audio(self, audio_array, output_file):
        """Save audio array to file"""
        try:
            # Ensure audio is in correct format
            if audio_array.ndim == 2:
                audio_array = audio_array.squeeze()
            
            # Normalize audio
            audio_array = np.clip(audio_array, -1.0, 1.0)
            
            # Save as WAV file
            sf.write(
                output_file,
                audio_array,
                self.sampling_rate,
                subtype='PCM_16'
            )
            print(f"💾 Audio saved to: {output_file}")
            
        except Exception as e:
            print(f"❌ Error saving audio: {e}")
    
    def batch_generate(self, texts, voice_description=None, output_dir="./output"):
        """
        Generate speech for multiple texts efficiently
        
        Args:
            texts: List of texts to convert
            voice_description: Voice description (uses default if None)
            output_dir: Directory to save audio files
        """
        os.makedirs(output_dir, exist_ok=True)
        
        if voice_description is None:
            voice_description = "A clear and natural voice speaks at moderate speed."
        
        print(f"Processing {len(texts)} texts...")
        
        for i, text in enumerate(texts):
            output_file = os.path.join(output_dir, f"speech_{i+1}.wav")
            self.generate_speech(text, voice_description, output_file)
        
        print(f"✅ Batch processing complete! Files saved in {output_dir}")

def main():
    """Main inference function with examples"""
    
    # Initialize TTS engine
    print("=" * 50)
    print("TTS Inference System")
    print("=" * 50)
    
    # Create inference engine (automatically uses GPU if available)
    tts = TTSInference(
        model_path="./fine_tuned_tts",  # Path to your fine-tuned model
        use_gpu=True  # Set to False to force CPU usage
    )
    
    # Example 1: Single text generation
    print("\n📝 Example 1: Single text generation")
    text = "Hello! This is a demonstration of our text to speech system. It can convert any English text into natural sounding speech."
    
    tts.generate_speech(
        text=text,
        voice_description="A friendly and clear voice speaks naturally.",
        output_file="demo_speech.wav"
    )
    
    # Example 2: Different voice styles
    print("\n📝 Example 2: Different voice styles")
    voice_styles = [
        ("Professional narration style.", "professional.wav"),
        ("Energetic and enthusiastic voice.", "energetic.wav"),
        ("Calm and soothing voice.", "calm.wav")
    ]
    
    demo_text = "Artificial intelligence is transforming how we interact with technology."
    
    for description, filename in voice_styles:
        tts.generate_speech(
            text=demo_text,
            voice_description=description,
            output_file=filename
        )
    
    # Example 3: Batch processing
    print("\n📝 Example 3: Batch processing")
    batch_texts = [
        "Welcome to our automated customer service.",
        "Your order has been confirmed and will be delivered soon.",
        "Thank you for choosing our services."
    ]
    
    tts.batch_generate(
        texts=batch_texts,
        voice_description="A professional customer service voice.",
        output_dir="./batch_output"
    )
    
    # Example 4: Interactive mode
    print("\n📝 Interactive Mode")
    print("Type 'quit' to exit")
    print("-" * 30)
    
    while True:
        user_text = input("\nEnter text to convert to speech: ")
        
        if user_text.lower() == 'quit':
            print("Goodbye!")
            break
        
        if user_text.strip():
            output_name = f"user_speech_{int(time.time())}.wav"
            tts.generate_speech(
                text=user_text,
                output_file=output_name
            )

if __name__ == "__main__":
    # Set random seed for reproducibility
    set_seed(42)
    
    # Run main function
    main()