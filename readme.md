Smart Compose System (Gmail-Inspired)

Goal:
Build a low-latency, context-aware text suggestion system inspired by Gmail Smart Compose, with a strong focus on:
• Keystroke-level triggering logic (not submit-based)
• Context window construction
• Inference control (timeouts, token limits)
• Safety filtering and suppression
• Model-agnostic design (GPT-2 ↔ GPT-4o-mini ↔ fine-tuned models)
This project prioritizes system design realism over raw text generation quality.

High-Level Architecture:
      User Input (keystrokes)
               ↓
      Triggering Logic
            ↓
      Context Builder
            ↓
      Inference Engine
            ↓
      Post-Processing & Safety
            ↓
      Suggestion OR Suppression

Key Design Principles:
• Keystroke-aware triggering:
   Suggestions trigger after a short idle pause (simulated) rather than explicit submission.
• Strict suppression over hallucination:
   If any constraint fails, the system suppresses suggestions instead of degrading quality.
• Model-agnostic backend
   Easily switch between:
      1. GPT-2 (Local, fine-tuned)
      2. GPT-4.1-mini (API, few-shot)
      3. GPT-4o-mini (Fine-tuned, API, few-shot)
• Production-inspired constraints
   · Token thresholds
   · Inference timeouts
   · Confidence gating
   · Safety filters

Models Supported:

• GPT-2 (local, Hugging Face)
   · Fine-tuned on email-style text
   · Used to validate end-to-end Gen AI system design behavior
• GPT-4o-mini (OpenAI API)
   · Fine-tuned on email-style text using Openai's fine tuning portal
   · Higher quality completions than GPT-2
   · No tokenizer access → confidence handled differently
• GPT-4.1-mini (OpenAI API)
   · Higher quality completions than GPT-2
   · Slightly higher quality completions than GPT-4o-mini
   · No tokenizer access → confidence handled differently

Fine-Tuning Artifacts (Optional):
The following files were used only for fine-tuning and are NOT required to run the system:
• gpt4omini_jsonl_dev.ipynb
   → Used to generate training JSONL data for GPT-4o-mini fine-tuning
• smart_compose_gpt4omini_train.jsonl
   → Training dataset for GPT-4o-mini
• smart_compose_gpt4omini_validation.jsonl
   → Validation dataset (generated using ChatGPT)
You can run the system without any of these files.

Project Structure (Simplified):
smart_compose_system/
│
├── simulator.py              # Keystroke-level simulation loop with Model selection
│
├── models/
│   ├── base.py               # BaseSmartComposeModel interface
│   ├── gpt2_backend.py       # Local GPT-2 implementation
│   ├── gpt4omini_backend.py  # API based, fine-tuned GPT-4o-mini implementation
│   ├── gpt4omini_backend.py  # API based GPT-4.1-mini implementation
│
├── finetune.py               # GPT-2 fine-tuning script
├── requirements.txt
└── README.md

Installation
1. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate

2. Install Python dependencies
pip install -r requirements.txt

spaCy & NLTK Setup (Required only if you want to fine-tune the gpt4omini model):
These libraries require extra downloads after installation.

   spaCy:
   python -m spacy download en_core_web_sm

   NLTK:
   Run once in Python:
   import nltk
   nltk.download("punkt")

(Only needed if tokenizers are used.)

OpenAI API Setup (for GPT-4o-mini):

1. Set your API key as an environment variable:
2. create a .env file & add this-> OPENAI_API_KEY="your_api_key_here"
3. Running the Simulator:
   python simulator.py

You’ll see a prompt simulating live typing.
Suggestions trigger automatically after short pauses (As this is a backend only project, pauses are simulated by pressing 'Enter').

What This Project Is (and Isn’t):
   ✅ Is:
   • A realistic Smart Compose system design
   • A low-latency inference controller
   • A clean example of model-agnostic architecture

   ❌ Is not:
   • A UI product
   • A full Gmail clone
   • A benchmark for raw LLM quality

Future Improvements:
• True keystroke event capture (UI)
• Streaming token-level suggestions
• Better confidence calibration for API models
• Adaptive trigger thresholds per user
• A/B testing framework for suggestion acceptance

Author:
Built as a system-design implementation of real-time LLM-assisted typing, inspired by Gmail Smart Compose.