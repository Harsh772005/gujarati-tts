# Gujarati text-to-speech

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Harsh772005/gujarati-tts/blob/main/Gujarati_TTS_Colab.ipynb)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Model-yellow)](https://huggingface.co/HarshBhanushali7705/F5-TTS-for-Gujarati-Language)
[![Showcase](https://img.shields.io/badge/%F0%9F%A4%97-Samples%20%26%20results-orange)](https://huggingface.co/spaces/HarshBhanushali7705/Gujarati-TTS)

A Gujarati text-to-speech model fine-tuned from [F5-TTS](https://github.com/SWivid/F5-TTS) on just 3.9 hours of Gujarati studio speech from a single male speaker. It reads native Gujarati script aloud and can speak in other voices from a 5–10 second reference clip.

**Listen to samples and see results:** [showcase page](https://huggingface.co/spaces/HarshBhanushali7705/Gujarati-TTS)

## Try it free in Colab

1. Click **Open in Colab** above.
2. Choose **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**.
3. After about 3 minutes, open the `gradio.live` link it prints, type Gujarati text and press **Speak**.

## Run it on your computer

Python 3.10–3.12 is recommended.

```bash
git clone https://github.com/Harsh772005/gujarati-tts && cd gujarati-tts
pip install -r requirements.txt
python inference.py --text "નમસ્તે, તમે કેમ છો?" --out hello.wav
```

The 0.7 GB model downloads from Hugging Face on first run.

- **Mac (Apple Silicon):** add `--device mps`; the script switches to fp16 on Apple GPUs automatically (about 3× faster than fp32).
- **Your own voice:** `--ref-audio my_voice.wav --ref-text "exact words in the clip"`.
- **Named voices:** `--voice samarth` (male) or `--voice priya` (female, beta); see [Voices](#voices).
- **Long text:** `--text-file story.txt` (split at sentence ends and joined automatically).
- **Web demo:** `python app.py`.

## Voices

| Voice | Gender | Style | Command | Sample | Source |
| --- | --- | --- | --- | --- | --- |
| **Samarth** | male | calm | `--voice samarth` | [listen](https://huggingface.co/HarshBhanushali7705/F5-TTS-for-Gujarati-Language/resolve/main/samples/voice_samarth.wav) | IIT Madras Indic TTS: the speaker the model was trained on (most reliable) |
| **Priya** | female | conversational | `--voice priya` | [listen](https://huggingface.co/HarshBhanushali7705/F5-TTS-for-Gujarati-Language/resolve/main/samples/voice_priya.wav) | [AI4Bharat Rasa](https://huggingface.co/datasets/ai4bharat/Rasa), CC-BY-4.0 |

Priya is **beta**. The model was fine-tuned on one male speaker, so it copies her voice zero-shot: her error rate is 5.5% against 0.0% for Samarth, and an occasional word may be unclear. A female fine-tune is planned. Run `python inference.py --list-voices` to see all voices, or use your own with `--ref-audio`.

## Files

| File | Use |
| --- | --- |
| `Gujarati_TTS_Colab.ipynb` | Free GPU demo in Google Colab |
| `inference.py` | Command-line inference with tuned defaults (seed 42, 32 steps, fp16 on GPUs) |
| `app.py` | Gradio web demo with voice selection and ready-made samples |
| `requirements.txt` | Python dependencies |

## Results

Character error rate when a Gujarati speech recogniser ([whisper-gujarati-medium](https://huggingface.co/vasista22/whisper-gujarati-medium)) transcribes the generated speech: **0.0–1.4%** with the released weights, against 4.3% for the same recogniser on a real human recording. Two short held-out sentences, 4 seeds; a sanity check, not a benchmark. Details are on the [model card](https://huggingface.co/HarshBhanushali7705/F5-TTS-for-Gujarati-Language).

## Licence and responsible use

- **Code** (`inference.py`, `app.py`, the notebook): [MIT](LICENSE).
- **Model weights:** **CC-BY-NC-4.0** (non-commercial), inherited from the F5-TTS base weights; training data from the [IIT Madras Indic TTS database](https://www.iitm.ac.in/donlab/indictts/).
- **Priya's reference clip:** [AI4Bharat Rasa](https://huggingface.co/datasets/ai4bharat/Rasa), CC-BY-4.0.

Only clone voices you have permission to use, and do not use this model to impersonate anyone or deceive listeners.

## Author

**Harsh Bhanushali**: [harshbhanushali.in](https://harshbhanushali.in) · [Hugging Face](https://huggingface.co/HarshBhanushali7705) · with Harsh Ahir. Built on [F5-TTS](https://github.com/SWivid/F5-TTS) by Yushen Chen et al.
