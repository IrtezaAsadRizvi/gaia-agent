# GAIA agent (HF Agents Course, Unit 4)

smolagents CodeAgent on Claude Sonnet, with tools for web search, webpages, Wikipedia, files (xlsx/csv/pdf/py), audio transcription (local Whisper), YouTube transcripts and image reading.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
hf auth login                     # token with read access to public gated repos
```

The model runs through the logged-in Claude Code CLI (`claude -p`), so no Anthropic API key is needed.
Without the CLI it falls back to an API key (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY` or `GEMINI_API_KEY`).

Attachments: the scoring API's `/files` endpoint can return 404. The agent then downloads the same
attachment file (only that file) from the gated `gaia-benchmark/GAIA` dataset, so accept its terms on
Hugging Face first. The agent's own tools are blocked from benchmark copies and answer keys.

## Run

```bash
python run_local.py run           # ~10-20 min, writes answers.json (resumable)
```

Check `answers.json`. Answers must be bare values (exact match grading).

## Submit

Push this folder to a public GitHub repo, then:

```bash
export CODE_URL=https://github.com/<you>/gaia-agent
python run_local.py submit
```

Need 30% (6/20) for the certificate. Then claim it at
https://huggingface.co/learn/agents-course/en/unit4/get-your-certificate

## Options

- `CLAUDE_CLI_MODEL` sets the Claude CLI model (default `sonnet`); `USE_CLAUDE_CLI=0` disables the CLI.
- `MODEL_ID` sets the model for the API-key path (default `anthropic/claude-sonnet-4-5`).
- `WHISPER_MODEL` sets the local Whisper size (default `small`).
- `app.py` is the Gradio version if you later host this as an HF Space.
