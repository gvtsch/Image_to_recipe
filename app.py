
import streamlit as st
import requests
from helper_fncs import image_to_text, generate_recipe, text_to_speech, check_gpu

# check_gpu()

def main():

    st.set_page_config(page_title="Image to Recipe Generator", layout="centered")
    st.header("🍲 Image to Recipe Generator")
    st.info("Upload an image of ingredients, and get a recipe along with an audio description!")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    if st.button("Generate Recipe"):
        with st.spinner("Generating recipe..."):
            if uploaded_file is not None:
                caption = image_to_text(url=uploaded_file)
                recipe = generate_recipe(caption)
                audio = text_to_speech(caption)
                st.audio(audio, format="audio/mp3")
                st.image(uploaded_file, caption='Uploaded Image.', use_column_width=True)
                st.success("Recipe generated!")
                st.subheader("Generated Recipe:")
                st.markdown(recipe)

                



if __name__ == "__main__":
    main()
