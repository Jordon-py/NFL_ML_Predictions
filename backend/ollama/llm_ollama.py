"""One analyst for FastAPI, notebooks and the local terminal."""
from __future__ import annotations

import asyncio
from functools import cached_property

from backend.ollama import coach
from backend.ollama.client import (
    FALLBACK_MODEL, OLLAMA_HOST, OLLAMA_MODEL, OllamaClient, _primary_model,
    chat_messages, chat_once, explain_prediction, ollama_host_candidates, ollama_unavailable_reply,
)
from backend.ollama.memory import NFLMemory


class NFLAgent:
    def __init__(self, csv_path=None, model=None, host=None, api_key=None):
        self.csv_path = csv_path
        self.model = model or _primary_model()
        self.host = next(iter(ollama_host_candidates(host, self.model, api_key)), "")
        self._api_key = api_key

    @cached_property
    def client(self):
        return OllamaClient(self.host, self.model, api_key=self._api_key).client

    @cached_property
    def memory(self):
        return NFLMemory(csv_path=self.csv_path)

    @property
    def df(self):
        return self.memory.df

    async def respond(self, question, facts, *, timeout_s=None):
        """Never add raw CSV data, a second prediction, or shared conversation state."""
        result = await chat_once(host=self.host, model=self.model, api_key=self._api_key,
                                 messages=coach.messages(question, facts), timeout_s=timeout_s)
        if result.get("ok") and not coach.verified_text(result.get("content"), facts):
            return {"ok": False, "error_code": "inconsistent_answer"}
        return result

    async def ask(self, question):
        facts = {"historical_summary": self.memory.relevant_context(question)} if self.csv_path else {}
        result = await self.respond(question, facts)
        return result.get("content") if result.get("ok") else ollama_unavailable_reply()

    async def predict(self, payload, df=None):
        """Compatibility API. Return feedback only, never adjusted scores or probabilities."""
        return await self.explain_prediction(payload)

    async def explain_prediction(self, pred):
        return await explain_prediction(pred, host=self.host, model=self.model, api_key=self._api_key)

    async def chat(self):
        print("NFL Coach. Type 'exit' to finish.")
        while True:
            try:
                question = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                return
            if question.lower() in {"exit", "quit"}:
                return
            if question:
                print(await self.ask(question))


async def chat():
    await NFLAgent().chat()


__all__ = [
    "FALLBACK_MODEL", "NFLAgent", "OLLAMA_HOST", "OLLAMA_MODEL", "OllamaClient",
    "chat", "chat_messages", "explain_prediction",
]

if __name__ == "__main__":
    asyncio.run(chat())
