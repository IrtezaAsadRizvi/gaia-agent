# Task: pass Unit 4 of the Hugging Face Agents Course

You are working in this folder on the user's machine. Goal: run the GAIA agent in this repo, get a score of **30% or more (6/20)** on the course scoring API, and submit it under the user's Hugging Face account so they can claim the Certificate of Completion.

## Context

- Course: https://huggingface.co/learn/agents-course/en/unit4/hands-on
- Scoring API: `https://agents-course-unit4-scoring.hf.space`
  - `GET /questions` returns 20 GAIA level-1 questions (`task_id`, `question`, `file_name`)
  - `GET /files/{task_id}` downloads the attachment for a question
  - `POST /submit` takes `{"username", "agent_code", "answers": [{"task_id", "submitted_answer"}]}`
- Grading is **exact match**. Answers must be the bare value (no "FINAL ANSWER", no explanation, no units unless asked).
- HF username: `IrtezaAsad`
- LLM: Anthropic Claude via LiteLLM (`ANTHROPIC_API_KEY`).

## Files

| File | Purpose |
|---|---|
| `agent.py` | `GaiaAgent`: smolagents `CodeAgent` with search, webpage, Wikipedia, file, audio, YouTube and image tools |
| `run_local.py` | `run` answers all questions into `answers.json` (resumable); `submit` posts them |
| `app.py` | Gradio Space version (not needed locally) |
| `requirements.txt` | Dependencies |

## Steps

1. **Environment**
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
   Check that `ANTHROPIC_API_KEY` is set (`test -n "$ANTHROPIC_API_KEY"`). `HF_TOKEN` is optional (audio transcription only). If a key is missing, **stop and ask the user to export it**. Never ask them to paste keys into chat, and never write keys into any file.

2. **Smoke test** on one question before the full run:
   ```bash
   python -c "import requests;from agent import GaiaAgent;q=requests.get('https://agents-course-unit4-scoring.hf.space/questions').json()[0];print(q['question']);print(GaiaAgent()(q['question'],q['task_id'],q.get('file_name','')))"
   ```
   Fix any import or API errors first (see Troubleshooting).

3. **Full run**
   ```bash
   python run_local.py run
   ```
   Takes roughly 10-20 minutes. If it crashes, fix the cause and rerun: finished answers in `answers.json` are kept.

4. **Review `answers.json`**. Empty answers or ones with extra words will score zero. Improve the agent (prompt, tools, `max_steps`, model) and rerun only those questions: delete their entries from `answers.json`, or set `submitted_answer` to `""`, and run again.
   - Do **not** type answers in by hand, look up GAIA ground truth, or hardcode answers. Every answer must come from the agent. The leaderboard links to the code, and the certificate is meant to show the user's own agent.

5. **Publish the code**. The submission needs a public link to it.
   - Ask the user before creating or pushing a repo. With their OK: `git init`, commit (the `.gitignore` excludes `.venv/` and `answers.json`), create a public GitHub repo (e.g. `gh repo create gaia-agent --public --source=. --push`).
   - Before pushing, confirm no secrets are in the diff: `git diff --cached | grep -iE "sk-ant|hf_[A-Za-z0-9]{10}"` should print nothing.

6. **Submit**. Ask the user to confirm first, because it posts to a public leaderboard.
   ```bash
   export CODE_URL=https://github.com/<user>/gaia-agent
   python run_local.py submit
   ```
   Report the score. Under 30%: go back to step 4 and resubmit. Your best score counts.

7. **Done**. Tell the user to claim the certificate at https://huggingface.co/learn/agents-course/en/unit4/get-your-certificate (they sign in themselves).

## Troubleshooting

- **smolagents import errors**: class names change between versions. Check `pip show smolagents` and `python -c "import smolagents; print(dir(smolagents))"`. `InferenceClientModel` was `HfApiModel` in older releases. `WikipediaSearchTool` is optional and is skipped if missing.
- **DuckDuckGo rate limit** (`RatelimitException`): add retries with backoff, slow down, or swap in another search tool.
- **Model not found**: set `MODEL_ID` (and `VISION_MODEL`) to a current Anthropic model in LiteLLM format, e.g. `anthropic/claude-sonnet-4-5`. Check Anthropic's model list if it's rejected.
- **youtube-transcript-api**: newer versions use `YouTubeTranscriptApi().fetch(id)`, older ones use `YouTubeTranscriptApi.get_transcript(id)`. Handle both. Some videos have no captions, so the agent should then reason from search results.
- **Audio without `HF_TOKEN`**: transcription fails. Ask the user for a token, or install `openai-whisper` and transcribe locally.
- **Answers wrapped in quotes or sentences**: tighten `ANSWER_RULES` and the cleanup at the end of `GaiaAgent.__call__`.
- **Costs**: each full run makes many Claude calls. Tell the user before doing repeated full reruns.

## Ground rules

- Ask before: creating repos, pushing, submitting, or installing anything outside the venv.
- Never print, log or commit API keys.
- Keep changes small and explain what you changed and why.
