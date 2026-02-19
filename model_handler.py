import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel
import streamlit as st
import os

class TTSModelHandler:
    def __init__(self):
        self.model_id = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
    @st.cache_resource
    def load_model(_self):
        """
        Loads the Qwen3-TTS model. cached by Streamlit to avoid reloading on every run.
        """
        print(f"Loading model on {_self.device}...")
        try:
            model = Qwen3TTSModel.from_pretrained(
                _self.model_id,
                device_map=_self.device,  # 'auto' or specific device
                torch_dtype=torch.float16, # Use float16 for GPU
                attn_implementation="eager", # Fallback to standard attention to avoid 'no kernel image' on new GPUs
            )
            return model
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return None

    def generate_audio(self, model, text, language="Auto", speaker="Vivian", prompt_text=None):
        """
        Generates audio from text using the loaded model.
        """
        try:
            # Prepare arguments
            kwargs = {
                "text": text,
                "language": language if language != "Auto" else None,
                "speaker": speaker,
            }
            
            if prompt_text:
                kwargs["instruct"] = prompt_text

            print(f"Generating audio with args: {kwargs}")
            
            # Generate
            wavs, sr = model.generate_custom_voice(**kwargs)
            
            # Return the first audio (single generation)
            return wavs[0], sr
        except Exception as e:
            st.error(f"Error during generation: {e}")
            return None, None

    @st.cache_data
    def get_speakers(_self, _model):
        """
        Returns list of supported speakers.
        """
        try:
            # The model object has methods to get supported speakers/languages
            # If standard API doesn't expose list easily, we might fallback to docs list
            # But let's try the method mentioned in docs:
            return _model.get_supported_speakers()
        except:
             # Fallback list based on typical Qwen models if method fails or is different
            return ["Vivian", "Antony", "Xingchen", "Rachel", "Kangkang", "Zhiyan"] 

    @st.cache_data
    def get_languages(_self, _model):
        try:
            return _model.get_supported_languages()
        except:
            return ["Chinese", "English", "Japanese", "Korean", "Cantonese"]

