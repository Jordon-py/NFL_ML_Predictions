"""Compatibility for the original interactive notebook. Importing never runs inference."""
import asyncio
from backend.ollama.client import chat_messages, ollama_unavailable_reply


class OllamaClient:
    def __init__(self, log=None, host=None, model=None, timeout_s=None, conversation=None):
        self.host = host
        self.model = model
        self.timeout_s = timeout_s
        self.conversation = list(conversation or [])

    async def chat(self, question=None):
        question = question if question is not None else input("Enter your message: ")
        self.conversation.append({"role": "user", "content": question})
        response = await chat_messages(self.conversation, host=self.host, model=self.model, timeout_s=self.timeout_s)
        content = response.get("reply") or ollama_unavailable_reply()
        self.conversation.append({"role": "assistant", "content": content})
        return self.conversation


async def main():
    return await OllamaClient().chat()


if __name__ == "__main__":
    print(asyncio.run(main())[-1]["content"])
