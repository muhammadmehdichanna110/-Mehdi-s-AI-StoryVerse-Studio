
import io
import numpy as np
import scipy.io.wavfile as wavfile
import streamlit as st
import torch

from PIL import Image
from diffusers import AutoPipelineForText2Image
from transformers import pipeline


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Mehdi AI StoryVerse",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101426, #171d35);
    color: white;
}

h1, h2, h3 {
    color: #a78bfa !important;
}

p, label {
    color: #e2e8f0;
}

.stButton > button {
    background: linear-gradient(90deg, #7c3aed, #2563eb);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px;
    font-weight: bold;
    transition: 0.3s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    border: none;
    transform: scale(1.02);
}

div[data-testid="stTextArea"] textarea {
    background-color: #202944;
    color: white;
    border-radius: 12px;
}

div[data-testid="stSelectbox"] {
    color: white;
}

.stTabs [data-baseweb="tab"] {
    color: white;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 2. HEADER
# =====================================================

st.title("🚀 Mehdi's AI StoryVerse Studio")

st.markdown("""
### Create stories. Generate art. Bring imagination to life.

An AI-powered creative studio built by **Mehdi**.
""")

st.divider()


# =====================================================
# 3. SESSION STATE
# =====================================================

defaults = {
    "story": "",
    "image": None,
    "image_buffer": None,
    "audio_buffer": None,
    "audio_array": None,
    "sample_rate": None,
    "image_prompt": "",
    "last_topic": ""
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# 4. AI MODEL LOADING
# =====================================================

@st.cache_resource
def load_story_model():
    device = 0 if torch.cuda.is_available() else -1

    return pipeline(
        "text-generation",
        model="Qwen/Qwen2.5-0.5B-Instruct",
        device=device
    )


@st.cache_resource
def load_voice_model():
    device = 0 if torch.cuda.is_available() else -1

    return pipeline(
        "text-to-speech",
        model="facebook/mms-tts-eng",
        device=device
    )


@st.cache_resource
def load_image_model():

    if torch.cuda.is_available():
        pipe = AutoPipelineForText2Image.from_pretrained(
            "stabilityai/sd-turbo",
            torch_dtype=torch.float16,
            variant="fp16"
        )

        return pipe.to("cuda")

    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sd-turbo",
        torch_dtype=torch.float32
    )

    return pipe


# =====================================================
# 5. STORY GENERATOR
# =====================================================

def generate_story(topic, genre, length, character):

    model = load_story_model()

    token_limits = {
        "Short": 120,
        "Medium": 250,
        "Long": 450
    }

    messages = [
        {
            "role": "system",
            "content": (
                "You are a professional creative storyteller. "
                "Write original, engaging and well-structured stories. "
                "Use clear English, interesting characters and a satisfying ending."
            )
        },
        {
            "role": "user",
            "content": f"""
            Create a {length.lower()} {genre} story.

            Main topic: {topic}
            Main character: {character if character else "Create your own"}

            Include:
            - An interesting beginning
            - An engaging middle
            - A memorable ending

            Write only the story.
            """
        }
    ]

    result = model(
        messages,
        max_new_tokens=token_limits[length],
        do_sample=True,
        temperature=0.8,
        top_p=0.9
    )

    return result[0]["generated_text"][-1]["content"].strip()


# =====================================================
# 6. IMAGE PROMPT GENERATOR
# =====================================================

def create_image_prompt(topic, genre, art_style):

    return f"""
    {art_style}, {genre} themed cinematic illustration,
    based on this scene: {topic}.
    Beautiful composition, detailed environment,
    expressive characters, professional lighting,
    rich colors, high quality digital artwork.
    """


# =====================================================
# 7. IMAGE GENERATOR
# =====================================================

def generate_image(prompt):

    model = load_image_model()

    result = model(
        prompt=prompt,
        num_inference_steps=4,
        guidance_scale=0.0
    )

    image = result.images[0]

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    return image, buffer


# =====================================================
# 8. VOICE GENERATOR
# =====================================================

def generate_voice(text):

    model = load_voice_model()

    result = model(text)

    audio = np.asarray(result["audio"]).squeeze()
    sample_rate = result["sampling_rate"]

    audio = np.clip(audio, -1, 1)

    audio_int16 = (audio * 32767).astype(np.int16)

    buffer = io.BytesIO()

    wavfile.write(
        buffer,
        sample_rate,
        audio_int16
    )

    buffer.seek(0)

    return audio, sample_rate, buffer


# =====================================================
# 9. SIDEBAR SETTINGS
# =====================================================

with st.sidebar:

    st.title("⚙️ Studio Settings")

    st.markdown("### 🎨 Art Style")

    art_style = st.selectbox(
        "Choose illustration style",
        [
            "Colorful 3D cartoon",
            "Fantasy digital painting",
            "Soft watercolor",
            "Cinematic realistic art",
            "Anime illustration",
            "Pixel art"
        ]
    )

    st.divider()

    st.markdown("### 🤖 AI Models")

    st.success("Story: Qwen 2.5")
    st.success("Image: SD-Turbo")
    st.success("Voice: MMS-TTS")

    device = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"

    st.info(f"Running on: {device}")

    st.divider()

    if st.button("🗑️ Clear All Results", use_container_width=True):

        for key, value in defaults.items():
            st.session_state[key] = value

        st.rerun()

    st.markdown("---")
    st.caption("Developed by Mehdi | AI StoryVerse")


# =====================================================
# 10. MAIN INPUT SECTION
# =====================================================

st.subheader("✨ Create Your Story")

col1, col2 = st.columns(2)

with col1:

    topic = st.text_input(
        "Story Topic",
        placeholder="A robot exploring a magical planet..."
    )

    genre = st.selectbox(
        "Select Story Genre",
        [
            "Adventure",
            "Fantasy",
            "Science Fiction",
            "Mystery",
            "Comedy",
            "Inspirational",
            "Educational"
        ]
    )

with col2:

    character = st.text_input(
        "Main Character",
        placeholder="A brave young explorer..."
    )

    length = st.selectbox(
        "Story Length",
        ["Short", "Medium", "Long"]
    )


# =====================================================
# 11. ACTION BUTTONS
# =====================================================

st.markdown("### 🎯 Choose Your AI Tool")

tab1, tab2, tab3, tab4 = st.tabs([
    "📝 Story",
    "🎨 Image",
    "🔊 Voice",
    "💡 Image Prompt"
])


# STORY TAB

with tab1:

    st.markdown("### AI Story Writer")

    if st.button("✨ Generate Story", use_container_width=True):

        if not topic.strip():
            st.warning("Please enter a story topic.")

        else:
            try:
                with st.spinner("AI is writing your story..."):

                    st.session_state.story = generate_story(
                        topic,
                        genre,
                        length,
                        character
                    )

                    st.session_state.last_topic = topic

            except Exception as e:
                st.error(f"Story generation failed: {e}")

    if st.session_state.story:

        st.markdown("### 📖 Your Generated Story")

        st.write(st.session_state.story)

        st.download_button(
            "⬇️ Download Story",
            data=st.session_state.story,
            file_name="mehdi_ai_story.txt",
            mime="text/plain"
        )


# IMAGE TAB

with tab2:

    st.markdown("### AI Art Generator")

    image_source = st.radio(
        "Generate image from",
        ["Story Topic", "Generated Story"],
        horizontal=True
    )

    if st.button("🎨 Generate Illustration", use_container_width=True):

        if image_source == "Generated Story" and st.session_state.story:

            scene = st.session_state.story[:700]

        else:
            scene = topic

        if not scene.strip():
            st.warning("Please enter a topic or generate a story first.")

        else:
            try:

                prompt = create_image_prompt(
                    scene,
                    genre,
                    art_style
                )

                with st.spinner("AI is creating your artwork..."):

                    img, buffer = generate_image(prompt)

                    st.session_state.image = img
                    st.session_state.image_buffer = buffer
                    st.session_state.image_prompt = prompt

            except Exception as e:
                st.error(f"Image generation failed: {e}")

    if st.session_state.image:

        st.image(
            st.session_state.image,
            caption="Created with Mehdi AI StoryVerse",
            use_container_width=True
        )

        st.download_button(
            "⬇️ Download Image",
            data=st.session_state.image_buffer.getvalue(),
            file_name="mehdi_story_art.png",
            mime="image/png"
        )


# VOICE TAB

with tab3:

    st.markdown("### AI Voice Narrator")

    voice_source = st.radio(
        "Select narration text",
        ["Generated Story", "Story Topic"],
        horizontal=True
    )

    if st.button("🔊 Generate Voice", use_container_width=True):

        if voice_source == "Generated Story":
            voice_text = st.session_state.story
        else:
            voice_text = topic

        if not voice_text.strip():
            st.warning("Please create a story or enter a topic first.")

        else:
            try:

                with st.spinner("Generating AI narration..."):

                    audio, rate, buffer = generate_voice(voice_text)

                    st.session_state.audio_array = audio
                    st.session_state.sample_rate = rate
                    st.session_state.audio_buffer = buffer

            except Exception as e:
                st.error(f"Voice generation failed: {e}")

    if st.session_state.audio_buffer:

        st.audio(
            st.session_state.audio_buffer.getvalue(),
            format="audio/wav"
        )

        st.download_button(
            "⬇️ Download Voice",
            data=st.session_state.audio_buffer.getvalue(),
            file_name="mehdi_story_voice.wav",
            mime="audio/wav"
        )


# IMAGE PROMPT TAB

with tab4:

    st.markdown("### AI Image Prompt Creator")

    if st.button("💡 Create Image Prompt", use_container_width=True):

        if not topic.strip():
            st.warning("Enter a story topic first.")

        else:

            st.session_state.image_prompt = create_image_prompt(
                topic,
                genre,
                art_style
            )

    if st.session_state.image_prompt:

        st.text_area(
            "Your AI Image Prompt",
            value=st.session_state.image_prompt,
            height=180
        )

        st.download_button(
            "⬇️ Download Prompt",
            data=st.session_state.image_prompt,
            file_name="mehdi_image_prompt.txt",
            mime="text/plain"
        )


# =====================================================
# 12. FOOTER
# =====================================================

st.divider()

st.markdown("""
<div style="text-align:center; padding:20px;">

<h3>🚀 Mehdi's AI StoryVerse Studio</h3>

<p>Powered by Artificial Intelligence</p>

<p>Storytelling • Image Generation • Voice AI</p>

<p>Created with ❤️ by Mehdi</p>

</div>
""", unsafe_allow_html=True)
