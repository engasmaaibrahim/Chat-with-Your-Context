import os
from typing import Optional, List
from langchain_core.language_models.llms import LLM
from langchain_core.outputs import Generation, LLMResult
from groq import Groq
from dotenv import load_dotenv
load_dotenv()

class GroqLLM(LLM):
    model: str = "mixtral-8x7b-32768"
    temperature: float = 0.1
    max_tokens: int = 512
    api_key: Optional[str] = None

    @property
    def _llm_type(self) -> str:
        return "groq-llm"

    def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs) -> str:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set")
        try:
            client = Groq(api_key=api_key)
            chat_completion = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                stop=stop,
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            return f"[groq_error] {type(e).__name__}: {e}"

    def _generate(self, prompts: List[str], **kwargs) -> LLMResult:
        generations = []
        for prompt in prompts:
            text = self._call(prompt)
            generations.append([Generation(text=text)])
        return LLMResult(generations=generations)
