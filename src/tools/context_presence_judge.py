from langchain.tools import Tool
from langchain.prompts import PromptTemplate
from src.llm.groq_wrapper import GroqLLM

def create_context_presence_judge_tool(llm=None):
    llm = llm or GroqLLM(model="gemma2-9b-it", temperature=0.0, max_tokens=8)
    prompt = PromptTemplate.from_template("""
    Determine if the following user message includes background context
    or is just a direct question.
    Output ONLY "context_provided" or "context_missing".

    Message: {input}
    """)
    chain = prompt | llm

    def run(x: str) -> str:
        try:
            raw = chain.invoke({"input": x})
            text = raw["text"] if isinstance(raw, dict) else raw
            norm = (text or "").strip().lower()
            if "context_provided" in norm:
                return "context_provided"
            return "context_missing"
        except Exception:
            return "context_missing"

    return Tool.from_function(
        func=run,
        name="ContextPresenceJudge",
        description="Checks if context is present in user input"
    )
