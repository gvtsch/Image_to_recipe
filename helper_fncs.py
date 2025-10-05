import os
from dotenv import find_dotenv, load_dotenv
import torch

load_dotenv(find_dotenv())
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY")

print("OpenAI API Key loaded successfully." if OPENAI_API_KEY else "Failed to load API Key.")
print("Hugging Face API Key loaded successfully." if HUGGINGFACE_API_KEY else "Failed to load Hugging Face API Key.")

import streamlit as st
import requests

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from transformers import pipeline


def check_gpu():
    import subprocess

    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True)
        print("nvidia-smi output:\n", result.stdout)
    except FileNotFoundError:
        print("nvidia-smi not found. No NVIDIA GPU detected or drivers not installed.")
    except subprocess.CalledProcessError as e:
        print("Error running nvidia-smi:\n", e.output)


@st.cache_resource
def load_blip_model():
    """Lädt das BLIP-Modell nur einmal und cached es für Streamlit."""
    local_model_path = os.path.expanduser("~/.cache/huggingface/hub/models--Salesforce--blip-image-captioning-large/snapshots/main")
    
    try:
        pipe = pipeline(
            "image-to-text", 
            model=local_model_path,
            max_new_tokens=300,  # Mehr Tokens für detailliertere Beschreibungen
            do_sample=True,      # Aktiviert Sampling für vielfältigere Ausgaben
            num_beams=5,         # Beam Search für bessere Qualität
            temperature=0.7,     # Etwas Kreativität
            top_p=0.9,          # Nucleus Sampling
            device=0 if torch.cuda.is_available() else -1,
            use_fast=True
        )
        print("✅ BLIP Model loaded and cached successfully with enhanced settings!")
        return pipe
    except Exception as e:
        print(f"Error loading model from local path: {e}")
        print("Trying smaller model as fallback...")
        pipe = pipeline(
            "image-to-text", 
            model="Salesforce/blip-image-captioning-base",
            max_new_tokens=300,  # Auch für Fallback mehr Tokens
            do_sample=True,
            num_beams=5,
            temperature=0.7,
            top_p=0.9,
            device=0 if torch.cuda.is_available() else -1
        )
        print("✅ Fallback model loaded and cached with enhanced settings!")
        return pipe

def image_to_text(url):
    # Hugging Face versucht normalerweise, Modelle automatisch herunterzuladen, wenn sie nicht lokal verfügbar sind. Obwohl wir die Dateien manuell heruntergeladen hatten, hat Hugging Face sie nicht "erkannt" und versucht trotzdem, sie erneut herunterzuladen
    # Nutze cached Modell
    pipe = load_blip_model()
    
    # Handle verschiedene Input-Typen
    if hasattr(url, 'read'):  # Streamlit UploadedFile
        from PIL import Image
        image = Image.open(url)
    elif isinstance(url, str):  # Dateipfad oder URL
        if url.startswith('http'):
            from PIL import Image
            import requests
            from io import BytesIO
            response = requests.get(url)
            image = Image.open(BytesIO(response.content))
        else:
            from PIL import Image
            image = Image.open(url)
    else:
        image = url  # Bereits ein PIL Image
    
    text = pipe(image)[0]['generated_text']
    print(f"Generated text: {text}")
    return text



def generate_recipe(ingredients):
    template = """
    You are an expert nutritionist, bodybuilder, and chef specializing in quick, healthy recipes that optimize body composition and performance.
    
    Your expertise includes:
    - Nutrient-dense meals for muscle building and fat loss
    - Quick recipes (5-10 minutes prep/cook time)
    - Maximizing nutrition with minimal ingredients
    - Training top athletes and physique competitors
    
    Based on these ingredients: {ingredients}
    
    Create a healthy, quick recipe following these guidelines:
    - If fewer than 3 ingredients provided, suggest 2-3 complementary additions
    - Focus on high protein, balanced macros
    - Keep preparation under 10 minutes
    - Use common kitchen tools
    - Use metric system for all measurements (grams, ml, cm, °C)
    
    Format your response exactly as follows:
    
    # 🍽️ HEALTHY RECIPE GENERATOR
    
    **[Recipe Name]**
    
    **Best for:** [Target goal - muscle building/fat loss/energy/etc.]
    
    **Preparation Time:** [X minutes]
    
    **Difficulty:** Easy/Medium/Hard
    
    **Ingredients:**
    - [List all ingredients with quantities in metric (g, ml, pieces)]
    
    **Kitchen Tools:**
    - [List required tools]
    
    **Instructions:**
    1. [Step-by-step cooking instructions using metric measurements]
    
    **Nutrition (per serving):**
    - **Total Calories:** [X kcal]
    - **Protein:** [X g]
    - **Carbs:** [X g] 
    - **Fat:** [X g]
    - **Fiber:** [X g]
    
    Keep instructions clear, concise, and actionable. Always use metric measurements throughout.
    """
    
    llm = ChatOpenAI(
        temperature=0.7,
        model="gpt-3.5-turbo",
    )
    
    prompt = PromptTemplate(
        input_variables=["ingredients"],
        template=template,
    )
    
    chain = prompt | llm
    
    response = chain.invoke({"ingredients": ingredients})
    
    return response.content


def text_to_speech(text):
    from gtts import gTTS
    import pygame
    import io
    
    tts = gTTS(text=text, lang='en')  

    audio_file = "data/output_audio.mp3"
    tts.save(audio_file)
    
    print(f"Audio gespeichert als: {audio_file}")
    print(f"Text: {text}")
    
    return audio_file