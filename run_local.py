"""Run the GAIA agent locally and submit to the Agents Course leaderboard.

Usage:
    python run_local.py run       # answer all 20 questions, save to answers.json
    python run_local.py submit    # send answers.json to the scoring API
"""
import json
import os
import sys

import requests

API_URL = "https://agents-course-unit4-scoring.hf.space"
ANSWERS_FILE = "answers.json"

HF_USERNAME = os.getenv("HF_USERNAME", "IrtezaAsad")
# Public link to this code (e.g. your GitHub repo). Required by the leaderboard.
CODE_URL = os.getenv("CODE_URL", "")


def run():
    from agent import GaiaAgent

    # Resume from previous run so a crash doesn't lose finished answers
    done = {}
    if os.path.exists(ANSWERS_FILE):
        done = {a["task_id"]: a for a in json.load(open(ANSWERS_FILE))}

    questions = requests.get(f"{API_URL}/questions", timeout=15).json()
    agent = GaiaAgent()

    for i, q in enumerate(questions, 1):
        tid = q["task_id"]
        if tid in done and done[tid]["submitted_answer"]:
            continue
        print(f"\n[{i}/{len(questions)}] {q['question'][:100]}")
        ans = agent(q["question"], task_id=tid, file_name=q.get("file_name", ""))
        print(f"  -> {ans!r}")
        done[tid] = {"task_id": tid, "submitted_answer": ans}
        json.dump(list(done.values()), open(ANSWERS_FILE, "w"), indent=2)

    print(f"\nSaved {len(done)} answers to {ANSWERS_FILE}. Review it, then run: python run_local.py submit")


def submit():
    if not CODE_URL:
        sys.exit("Set CODE_URL to the public link of your code first (e.g. export CODE_URL=https://github.com/you/gaia-agent).")
    answers = json.load(open(ANSWERS_FILE))
    payload = {"username": HF_USERNAME, "agent_code": CODE_URL, "answers": answers}
    r = requests.post(f"{API_URL}/submit", json=payload, timeout=60)
    print(r.status_code, r.text)


if __name__ == "__main__":
    {"run": run, "submit": submit}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
