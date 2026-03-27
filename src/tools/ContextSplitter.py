import json, re
from pydantic import BaseModel
from langchain.tools import StructuredTool
from groq_wrapper import GroqLLM

class SplitInput(BaseModel):
    text: str

def create_context_splitter_tool(llm=None):
    llm = llm or GroqLLM(model="gemma2-9b-it", temperature=0.0, max_tokens=128)

    def splitter(inp: SplitInput) -> dict:
        prompt = f"""
        Separate the user's question from background context.
        Text: {inp}

        Return STRICT JSON with keys exactly:
        {{ "context": "...", "question": "..." }}
        Do not include backticks or extra text.
        """
        try:
            reply = llm(prompt) or ""
            reply = reply.strip()
            reply = re.sub(r"^```(?:json)?|```$", "", reply, flags=re.IGNORECASE|re.MULTILINE).strip()
            data = json.loads(reply)
            context = str(data.get("context","")).strip()
            question = str(data.get("question","")).strip() or inp.text
            return {"context": context, "question": question}
        except Exception:
            parts = re.split(r"([?.!])", inp.text)
            if len(parts) >= 2:
                question = "".join(parts[-2:]).strip()
                context = inp.text[: -len(question)].strip()
                return {"context": context, "question": question or inp.text}
            return {"context": "", "question": inp.text}

    return StructuredTool.from_function(
        name="ContextSplitter",
        func=splitter,
        args_schema=SplitInput,
        description="Separates background context from the user's actual question. Input JSON: {text}."
    )
