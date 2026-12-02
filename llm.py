"""Gemini wrapper. Set GEMINI_API_KEY (and optionally GEMINI_MODEL) in Streamlit secrets or environment.
If SCHOLARMENTOR_MOCK=1, returns canned replies (for testing without an API key)."""
import os
from pathlib import Path

PROMPT_DIR = Path(__file__).parent / "prompts"


def build_system_prompt(supervisor: str, institution: str) -> str:
    # Use the prompts/ folder if present (easy to edit); otherwise the built-in copy in prompts_text.py
    try:
        template = (PROMPT_DIR / "system_instructions.md").read_text(encoding="utf-8")
        knowledge = (PROMPT_DIR / "knowledge.md").read_text(encoding="utf-8")
    except FileNotFoundError:
        from prompts_text import KNOWLEDGE as knowledge, SYSTEM_INSTRUCTIONS as template
    return (
        template.replace("{SUPERVISOR}", supervisor)
        .replace("{INSTITUTION}", institution)
        .replace("{KNOWLEDGE}", knowledge)
    )


class Mentor:
    def __init__(self, api_key: str | None, model: str = "gemini-2.5-flash", system_prompt: str = ""):
        self.model = model
        self.system_prompt = system_prompt
        self.mock = os.environ.get("SCHOLARMENTOR_MOCK") == "1" or not api_key
        if not self.mock:
            from google import genai

            self.client = genai.Client(api_key=api_key)

    def _contents(self, history):
        from google.genai import types

        return [
            types.Content(role="user" if m["role"] == "user" else "model", parts=[types.Part(text=m["content"])])
            for m in history
        ]

    def _config(self, temperature=0.4):
        from google.genai import types

        return types.GenerateContentConfig(system_instruction=self.system_prompt, temperature=temperature)

    def stream_reply(self, history):
        """Yield the reply text in chunks. history = list of {role, content}, last item is the user's message."""
        if self.mock:
            yield ("[Demo mode: no API key] Good start. Before we go further, tell me: who will use this, "
                   "what real problem do they face, and what data exists?")
            return
        stream = self.client.models.generate_content_stream(
            model=self.model, contents=self._contents(history), config=self._config()
        )
        for chunk in stream:
            if chunk.text:
                yield chunk.text

    def ask(self, text, temperature=0.3):
        """One-off grounded request (e.g. gap finding over retrieved papers)."""
        if self.mock:
            return "[Demo mode] Gap 1: ... [P1][P3]. Which gap fits your interest?"
        resp = self.client.models.generate_content(
            model=self.model, contents=self._contents([{"role": "user", "content": text}]),
            config=self._config(temperature=temperature),
        )
        return resp.text or ""

    def summarise(self, milestone_label, history):
        """Create a short milestone summary the scholar takes to the supervisor."""
        instruction = (
            f"Write a milestone summary for the supervisor for milestone '{milestone_label}', based only on "
            "what the scholar said in this conversation. Use exactly these headings: Project idea, "
            "What the scholar decided, Open questions, Ready for review? (Yes/No with one reason). "
            "Maximum 120 words. Do not add anything the scholar did not say."
        )
        if self.mock:
            return ("Project idea: (demo)\nWhat the scholar decided: (demo)\nOpen questions: (demo)\n"
                    "Ready for review? No - demo mode.")
        contents = self._contents(history + [{"role": "user", "content": instruction}])
        resp = self.client.models.generate_content(
            model=self.model, contents=contents, config=self._config(temperature=0.2)
        )
        return resp.text or ""
