# Telugu Voice Studio — Custom Voice Model Trainer & Local TTS Web App

Build, train, and run your own custom **Telugu** (and multilingual) text-to-speech voice model from your own recordings, then paste any text in a local browser app to generate downloadable **WAV** or **MP3** audio files.

Powered by **Meta MMS-TTS (VITS)** (`facebook/mms-tts-tel` and 1,100+ other languages) + Hugging Face `transformers` + `ylacombe/finetune-hf-vits`.

---

## Quick Start

### 1. Start the Local Web App
Double-click `start.bat`, or run in PowerShell:
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Then open **http://127.0.0.1:8000** in your browser.

> **Immediate test:** You can test generating Telugu speech right away in the **Generate Speech** tab using the built-in base Telugu voice (`facebook/mms-tts-tel`) before you even record your own dataset.

---

## How to Build Your Custom Voice (3 Steps)

### Step 1: Record Your Voice Dataset (10–30+ minutes)
1. Open the **Record Dataset** tab in the Web App.
2. Read the curated Telugu prompts (or paste your own Telugu sentences / upload existing audio clips).
3. Aim for **100–250 clean clips** (about **10–30 minutes** of speech total) in a quiet room, speaking naturally at a consistent distance from your mic.
4. Every recording is automatically converted to clean **16 kHz, 16-bit mono WAV** with silence trimming via `ffmpeg`.

### Step 2: Train Your Custom Voice Model
1. Open the **Train & Models** tab and click **Download Training Dataset (`dataset.zip`)**.
2. **Recommended (Free Cloud GPU — ~20–30 min):**
   - Open `training/train_telugu_voice_colab.ipynb` in [Google Colab](https://colab.research.google.com/).
   - Select **Runtime → Change runtime type → T4 GPU**.
   - Upload `dataset.zip` and run all cells.
   - Download the resulting `my_voice_model.zip`.
3. **Optional (Local Training):**
   - See `training/train_local.py` (recommended on Linux / WSL2 with an 8GB+ GPU; 4GB GPUs like GTX 1650 should use Google Colab's free 16GB T4 for smooth fine-tuning).

### Step 3: Import & Generate Speech with Your Voice
1. Back in the **Train & Models** tab, upload `my_voice_model.zip` and give your voice a name (e.g., `My Telugu Voice`).
2. Switch to **Generate Speech**, select your custom voice from the dropdown, paste any Telugu text, and click **Generate Audio**!
3. Play it directly or download as **MP3** or **WAV**.

---

## Supported Base Languages (Meta MMS-TTS)
- **Telugu** (`tel` — `facebook/mms-tts-tel`, native Telugu script)
- **English** (`eng` — `facebook/mms-tts-eng`)
- **Hindi** (`hin` — `facebook/mms-tts-hin`)
- **Tamil** (`tam` — `facebook/mms-tts-tam`)
- **Kannada** (`kan` — `facebook/mms-tts-kan`)
- **Malayalam** (`mal` — `facebook/mms-tts-mal`)
