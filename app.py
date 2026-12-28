"""
Hugging Face Space: Gujarati text-to-speech (F5-TTS fine-tune).
Runs on free CPU hardware; switches to GPU automatically (ZeroGPU or a paid GPU) when available.
"""

import os

import gradio as gr
import torch

try:  # ZeroGPU Spaces provide the `spaces` package; elsewhere this is a no-op
    import spaces

    gpu = spaces.GPU(duration=120)
except ImportError:
    def gpu(fn):
        return fn

from inference import (
    CKPT_NAME,
    DEFAULT_SEED,
    REF_AUDIO_NAME,
    REF_TEXT_NAME,
    REPO_ID,
    VOCAB_NAME,
    clean_text,
    fetch,
    load_tts,
    load_voices,
)

ON_GPU = torch.cuda.is_available() or os.environ.get("SPACES_ZERO_GPU") is not None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(max(1, os.cpu_count() or 1))

TTS = load_tts(fetch(CKPT_NAME), fetch(VOCAB_NAME), device=DEVICE)
DEFAULT_REF_AUDIO = fetch(REF_AUDIO_NAME)
DEFAULT_REF_TEXT = open(fetch(REF_TEXT_NAME), encoding="utf-8").read().strip()
VOICES = load_voices()
VOICE_CHOICES = ["Default"] + [
    f"{n.title()} ({v.get('gender', '')}, {v.get('style', '')})" for n, v in sorted(VOICES.items())
]
MAX_CHARS = 1000 if ON_GPU else 200
DEFAULT_STEPS = 32 if ON_GPU else 16

SAMPLES = []
for name, text in [
    ("output_greeting", "નમસ્તે, તમે કેમ છો?"),
    ("output_weather", "આજે હવામાન ખૂબ સરસ છે."),
    ("output_school", "મારો ભાઈ દરરોજ સવારે શાળાએ જાય છે અને સાંજે ઘરે પાછો આવે છે."),
]:
    try:
        SAMPLES.append((fetch(f"samples/{name}.wav"), text))
    except Exception:
        pass


@gpu
def synthesize(text, voice, ref_audio, ref_text, steps, speed):
    text = clean_text(text or "")
    if not text:
        raise gr.Error("Please enter Gujarati text.")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"Please keep the text under {MAX_CHARS} characters on this hardware.")
    if ref_audio and not (ref_text and ref_text.strip()):
        raise gr.Error("Type the exact words spoken in your reference clip.")
    if ref_audio:
        audio, rtext = ref_audio, ref_text
    elif voice and voice != "Default":
        v = VOICES[voice.split(" ")[0].lower()]
        audio, rtext = fetch(v["file"]), v["text"]
    else:
        audio, rtext = DEFAULT_REF_AUDIO, DEFAULT_REF_TEXT
    kwargs = dict(ref_file=audio, ref_text=clean_text(rtext), gen_text=text, nfe_step=int(steps), speed=float(speed))
    if DEFAULT_SEED != -1:
        kwargs["seed"] = DEFAULT_SEED
    wav, sr, _ = TTS.infer(**kwargs)
    return sr, wav


hardware_note = (
    "Running on GPU."
    if ON_GPU
    else "Running on free CPU hardware: a short sentence takes a few minutes. "
         "Listen to the ready-made samples below for an instant preview."
)

with gr.Blocks(title="Gujarati TTS") as demo:
    gr.Markdown(
        "# Gujarati text-to-speech\n"
        f"F5-TTS fine-tuned on Gujarati · [model]({'https://huggingface.co/' + REPO_ID}) · "
        "by [Harsh Bhanushali](https://harshbhanushali.in) ([GitHub](https://github.com/Harsh772005))\n\n"
        f"{hardware_note}"
    )
    if SAMPLES:
        with gr.Accordion("Ready-made samples", open=True):
            with gr.Row():
                for path, label in SAMPLES:
                    gr.Audio(value=path, label=label, interactive=False)
    text = gr.Textbox(label=f"Gujarati text (up to {MAX_CHARS} characters)", lines=3,
                      value="નમસ્તે, તમે કેમ છો? આજે હવામાન ખૂબ સરસ છે.")
    voice = gr.Dropdown(VOICE_CHOICES, value=VOICE_CHOICES[0], label="Voice")
    with gr.Accordion("Your own voice and settings", open=False):
        ref_audio = gr.Audio(label="Reference clip, 5–10 s (optional, overrides the voice above)", type="filepath")
        ref_text = gr.Textbox(label="Exact transcript of the reference clip")
        steps = gr.Slider(8, 64, value=DEFAULT_STEPS, step=1, label="Generation steps (lower = faster)")
        speed = gr.Slider(0.7, 1.3, value=1.0, step=0.05, label="Speed")
    btn = gr.Button("Speak", variant="primary")
    out = gr.Audio(label="Output")
    gr.Examples(
        [["ગુજરાત ભારતના પશ્ચિમ ભાગમાં આવેલું એક સુંદર રાજ્ય છે."],
         ["નવરાત્રિ દરમિયાન આખું રાજ્ય ગરબાના રંગમાં રંગાઈ જાય છે."],
         ["મારો ભાઈ દરરોજ સવારે શાળાએ જાય છે."]],
        inputs=[text],
    )
    gr.Markdown(
        "Only clone voices you have permission to use. Licence: CC-BY-NC-4.0 (non-commercial)."
    )
    btn.click(synthesize, [text, voice, ref_audio, ref_text, steps, speed], out, concurrency_limit=1)

demo.queue(max_size=20)

if __name__ == "__main__":
    demo.launch()
