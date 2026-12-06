# Loop Engineering

DSPy multi-domain prompt optimization factory.

## Setup

```bash
python3 -m venv loop_env
source loop_env/bin/activate
pip install dspy optuna

cp .env.example .env
export GEMINI_API_KEY="your_google_ai_studio_key_here"
```

Replace the placeholder in `.env` with a Google AI Studio API key.

## Run a preset

```bash
./loop_env/bin/python prompt_factory.py --preset cyber
./loop_env/bin/python prompt_factory.py --preset prompt-gen
./loop_env/bin/python prompt_factory.py --preset mech-eng
./loop_env/bin/python prompt_factory.py --preset soft-cloud
./loop_env/bin/python prompt_factory.py --preset anim-video
./loop_env/bin/python prompt_factory.py --preset academic
```
