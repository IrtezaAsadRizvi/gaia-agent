"""GAIA agent for the HF Agents Course final unit (smolagents CodeAgent)."""
import json
import os
import re
import shutil
import subprocess
import tempfile

import requests
from smolagents import (
    CodeAgent,
    DuckDuckGoSearchTool,
    InferenceClientModel,
    LiteLLMModel,
    OpenAIServerModel,
    VisitWebpageTool,
    tool,
)
from smolagents.models import ChatMessage, MessageRole, Model, remove_content_after_stop_sequences
from smolagents.monitoring import TokenUsage

# Claude Code CLI model alias used when running on the logged-in Claude account
CLAUDE_CLI_MODEL = os.getenv("CLAUDE_CLI_MODEL", "sonnet")


def claude_cli(prompt: str, system: str | None = None, model: str = CLAUDE_CLI_MODEL,
               tools: str = "", cwd: str | None = None, timeout: int = 600) -> dict:
    """One headless `claude -p` call on the logged-in Claude account. Returns the parsed JSON."""
    # Drop ANTHROPIC_API_KEY so the CLI uses the account login, not API billing
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    cmd = ["claude", "-p", "--output-format", "json", "--model", model,
           "--tools", tools,                 # "" = no built-in tools: plain LLM
           "--strict-mcp-config",            # ignore the user's MCP servers
           "--setting-sources", "",          # ignore user/project settings and hooks
           "--no-session-persistence"]
    if tools:
        cmd += ["--allowedTools", tools]
    if system:
        cmd += ["--system-prompt", system]
    r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, env=env,
                       cwd=cwd or tempfile.gettempdir(), timeout=timeout)
    try:
        data = json.loads(r.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"claude CLI failed (exit {r.returncode}): {(r.stderr or r.stdout)[-500:]}")
    if data.get("is_error"):
        raise RuntimeError(f"claude CLI error: {data.get('result')}")
    return data


class ClaudeCLIModel(Model):
    """smolagents Model backed by `claude -p`, so calls run on the Claude subscription."""

    def __init__(self, model: str = CLAUDE_CLI_MODEL):
        super().__init__(model_id=f"claude-cli/{model}")
        self.cli_model = model
        self.equiv_cost_usd = 0.0  # API-equivalent cost reported by the CLI (not billed)

    @staticmethod
    def _text(content) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        return "\n".join(c.get("text", "") for c in content if c.get("type") == "text")

    def generate(self, messages, stop_sequences=None, response_format=None,
                 tools_to_call_from=None, **kwargs) -> ChatMessage:
        system, turns = [], []
        for m in messages:
            role = m["role"] if isinstance(m, dict) else m.role
            role = getattr(role, "value", role)
            text = self._text(m["content"] if isinstance(m, dict) else m.content)
            if role == "system":
                system.append(text)
            else:
                label = "ASSISTANT" if role in ("assistant", "tool-call") else "USER"
                turns.append(f"[{label}]\n{text}")
        system.append("The conversation so far is given as a transcript. "
                      "Write ONLY the assistant's next message, with no [ASSISTANT] label.")
        data = claude_cli("\n\n".join(turns), system="\n\n".join(system), model=self.cli_model)
        u = data.get("usage", {})
        self.equiv_cost_usd += data.get("total_cost_usd") or 0.0
        content = remove_content_after_stop_sequences(data.get("result", ""), stop_sequences)
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content=content,
            raw=data,
            token_usage=TokenUsage(
                input_tokens=u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                + u.get("cache_creation_input_tokens", 0),
                output_tokens=u.get("output_tokens", 0),
            ),
        )

# Optional tool: only present in newer smolagents versions
try:
    from smolagents import WikipediaSearchTool
    EXTRA_TOOLS = [WikipediaSearchTool()]
except Exception:
    EXTRA_TOOLS = []

API_URL = "https://agents-course-unit4-scoring.hf.space"


# ---------- Tools ----------

# Copies of the benchmark itself (questions + answer keys). The agent must solve tasks from
# primary sources, so these are hidden from search results and refused by the URL tools.
BLOCKED_SOURCES = re.compile(
    r"gaia-benchmark|harbor-datasets|datasets/gaia|gaia[-_ ]?(agent|benchmark|dataset|validation|solution)"
    r"|agents-course-unit4|unit4.{0,20}(answers|solutions)",
    re.I,
)
BLOCKED_MSG = "Blocked: benchmark datasets and answer keys are off-limits. Use primary sources."


class FilteredSearchTool(DuckDuckGoSearchTool):
    """DuckDuckGo search that drops results pointing at benchmark copies."""

    def forward(self, query: str) -> str:
        if BLOCKED_SOURCES.search(query):
            return BLOCKED_MSG
        out = super().forward(query)
        # Results are markdown blocks separated by blank lines: drop blocked ones
        blocks = [b for b in out.split("\n\n") if not BLOCKED_SOURCES.search(b)]
        return "\n\n".join(blocks)


class BrowserVisitWebpageTool(VisitWebpageTool):
    """VisitWebpageTool with a real User-Agent: Wikipedia returns 403 to the default python-requests one."""

    HEADERS = {"User-Agent": "gaia-agent/1.0 (Hugging Face Agents Course exercise; python-requests)"}

    def forward(self, url: str) -> str:
        from markdownify import markdownify

        if BLOCKED_SOURCES.search(url):
            return BLOCKED_MSG
        try:
            response = requests.get(url, timeout=20, headers=self.HEADERS)
            response.raise_for_status()
            content = re.sub(r"\n{3,}", "\n\n", markdownify(response.text).strip())
            return self._truncate_content(content, self.max_output_length)
        except requests.exceptions.Timeout:
            return "The request timed out. Please try again later or check the URL."
        except Exception as e:
            return f"Error fetching the webpage: {e}"


@tool
def read_file(path: str) -> str:
    """Read a local file and return its contents as text.
    Handles .xlsx/.xls/.csv (as a table), .py/.txt/.json/.md (raw text), .pdf (text).

    Args:
        path: Local path of the file to read.
    """
    import pandas as pd

    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in (".xlsx", ".xls"):
            sheets = pd.read_excel(path, sheet_name=None)
            return "\n\n".join(f"Sheet {n}:\n{df.to_csv(index=False)}" for n, df in sheets.items())
        if ext == ".csv":
            return pd.read_csv(path).to_csv(index=False)
        if ext == ".pdf":
            from pypdf import PdfReader
            return "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
        with open(path, "r", errors="ignore") as f:
            return f.read()
    except Exception as e:
        return f"Error reading {path}: {e}"


_LOCAL_WHISPER = None  # loaded on first use


@tool
def transcribe_audio(path: str) -> str:
    """Transcribe an audio file (e.g. .mp3, .wav) to text.

    Args:
        path: Local path of the audio file.
    """
    from huggingface_hub import InferenceClient

    if BLOCKED_SOURCES.search(path):
        return BLOCKED_MSG
    if not os.path.exists(path):
        return f"Error: no file at {path}. Use the exact attached-file path from the task."
    errors = []
    # 1) Local Whisper (faster-whisper): free, no token, runs on CPU
    try:
        from faster_whisper import WhisperModel

        global _LOCAL_WHISPER
        if _LOCAL_WHISPER is None:
            _LOCAL_WHISPER = WhisperModel(os.getenv("WHISPER_MODEL", "small"), device="cpu", compute_type="int8")
        segments, _ = _LOCAL_WHISPER.transcribe(path)
        return " ".join(s.text.strip() for s in segments)
    except Exception as e:
        errors.append(f"local whisper: {e}")
    # 2) Fallback: hosted Whisper on Hugging Face (uses HF inference credits)
    try:
        from huggingface_hub import get_token

        if get_token():
            client = InferenceClient(token=get_token())
            out = client.automatic_speech_recognition(path, model="openai/whisper-large-v3")
            return out.text if hasattr(out, "text") else str(out)
        errors.append("no HF token")
    except Exception as e:
        errors.append(f"HF API: {e}")
    return f"Error transcribing {path}: {'; '.join(errors)}"


@tool
def youtube_transcript(url: str) -> str:
    """Get the English transcript (captions) of a YouTube video.

    Args:
        url: Full YouTube video URL.
    """
    from youtube_transcript_api import YouTubeTranscriptApi

    m = re.search(r"(?:v=|youtu\.be/|shorts/)([\w-]{11})", url)
    if not m:
        return "Could not find a video id in that URL."
    try:
        api = YouTubeTranscriptApi()
        parts = api.fetch(m.group(1), languages=["en"])
        return " ".join(p.text for p in parts)
    except Exception as e:
        return f"No transcript available: {e}"


@tool
def describe_image(path: str, question: str) -> str:
    """Answer a question about a local image (e.g. a chess board, chart or photo).

    Args:
        path: Local path of the image file.
        question: What you want to know about the image.
    """
    import base64

    try:
        if use_claude_cli():
            # Let the CLI's Read tool open the image (limited to the image's folder)
            data = claude_cli(f"Read the image file {os.path.basename(path)} and answer: {question}",
                              tools="Read", cwd=os.path.dirname(os.path.abspath(path)))
            return data["result"]

        import litellm

        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        mime = "image/jpeg" if path.lower().endswith((".jpg", ".jpeg")) else "image/png"
        # Uses the same provider as the main model (Claude when ANTHROPIC_API_KEY is set)
        resp = litellm.completion(
            model=os.getenv("VISION_MODEL", "anthropic/claude-sonnet-4-5"),
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            }],
            max_tokens=1024,
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"Error reading image {path}: {e}"


# ---------- Model choice ----------
# Locally: the logged-in Claude Code CLI (no API key needed). Set USE_CLAUDE_CLI=0 to disable.
# Otherwise (e.g. on a Space): whichever key is set in the secrets (first match wins).

def use_claude_cli() -> bool:
    return os.getenv("USE_CLAUDE_CLI", "1") != "0" and shutil.which("claude") is not None


def pick_model():
    if use_claude_cli():
        return ClaudeCLIModel()
    if os.getenv("OPENAI_API_KEY"):
        return OpenAIServerModel(model_id=os.getenv("MODEL_ID", "gpt-4o"))
    if os.getenv("ANTHROPIC_API_KEY"):
        return LiteLLMModel(model_id=os.getenv("MODEL_ID", "anthropic/claude-sonnet-4-5"))
    if os.getenv("GEMINI_API_KEY"):
        return LiteLLMModel(model_id=os.getenv("MODEL_ID", "gemini/gemini-2.5-flash"))
    return InferenceClientModel(model_id=os.getenv("MODEL_ID", "Qwen/Qwen2.5-Coder-32B-Instruct"))


# Answer rules: grading is exact match, so the reply must be the bare answer.
ANSWER_RULES = """
Answer the question below. Use your tools to find facts from primary sources; do not guess.
Never search for or use copies of this question, benchmark datasets, or published answer keys.
If an attached file cannot be read with your tools, reason from what you can access instead.
When done, call final_answer with ONLY the answer, nothing else:
- A number: digits only, no commas, no units (unless the question asks for them).
- A string: as few words as possible, no articles, no abbreviations, no trailing period.
- A list: comma-separated, following the rules above for each item, in the order asked.
Never include the words "FINAL ANSWER" or any explanation.
Tip: wikipedia_search may omit sections such as discographies or tables. If it does not
contain what you need, use visit_webpage on the full https://en.wikipedia.org/wiki/... URL.
"""


class GaiaAgent:
    def __init__(self):
        self.agent = CodeAgent(
            tools=[
                FilteredSearchTool(),
                BrowserVisitWebpageTool(),
                *EXTRA_TOOLS,
                read_file,
                transcribe_audio,
                youtube_transcript,
                describe_image,
            ],
            model=pick_model(),
            additional_authorized_imports=["pandas", "numpy", "math", "re", "json", "datetime", "chess"],
            max_steps=20,
            planning_interval=4,
        )

    def _download(self, task_id: str, file_name: str) -> str | None:
        # Fetch the task's attachment, if any, to a temp file
        if not file_name:
            return None
        path = os.path.join(tempfile.gettempdir(), file_name)
        try:
            r = requests.get(f"{API_URL}/files/{task_id}", timeout=30)
            r.raise_for_status()
            with open(path, "wb") as f:
                f.write(r.content)
            return path
        except Exception as e:
            print(f"Scoring API file download failed for {task_id}: {e}")
        # Fallback: the scoring API's /files endpoint can 404. Fetch the same attachment from the
        # gated GAIA dataset (needs an HF token). Only this exact file; never metadata/answer files.
        if file_name.lower().endswith((".jsonl", ".json", ".parquet", ".csv.gz")) or "/" in file_name:
            return None
        try:
            from huggingface_hub import hf_hub_download

            cached = hf_hub_download("gaia-benchmark/GAIA", f"2023/validation/{file_name}", repo_type="dataset")
            shutil.copyfile(cached, path)
            return path
        except Exception as e:
            print(f"Dataset attachment download failed for {task_id}: {e}")
            return None

    def __call__(self, question: str, task_id: str = "", file_name: str = "") -> str:
        prompt = f"{ANSWER_RULES}\nQuestion: {question}"
        path = self._download(task_id, file_name)
        if path:
            prompt += f"\n\nAttached file saved at: {path} (use read_file, transcribe_audio or describe_image on it)."
        try:
            answer = self.agent.run(prompt)
        except Exception as e:
            print(f"Agent error on {task_id}: {e}")
            return ""
        # Strip any stray prefix / trailing period
        ans = str(answer).strip()
        # Hitting max_steps returns the model's raw step text, not an answer: discard it
        # so run_local.py retries this question on the next run.
        if re.search(r"^Thought:|<code>|Calling tools:", ans, flags=re.M):
            print(f"Discarding non-answer for {task_id} (max steps reached)")
            return ""
        # "Answer\n\nexplanation..." -> keep only the answer block before the first blank line
        ans = ans.split("\n\n")[0].strip()
        # Explanations of failure ("I could not...") are not answers: discard so they get retried
        if len(ans) > 80 and re.search(r"\b(I could not|I couldn't|unable to|cannot determine|not available)\b", ans, re.I):
            print(f"Discarding non-answer for {task_id}: {ans[:80]!r}")
            return ""
        ans = re.sub(r"^(final answer[:\s]*)", "", ans, flags=re.I).strip()
        return ans.rstrip(".") if not re.fullmatch(r"[\d.]+", ans) else ans
