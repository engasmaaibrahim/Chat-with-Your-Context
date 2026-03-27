from langchain.prompts import PromptTemplate
from groq_wrapper import GroqLLM
from langchain.tools import Tool

def create_context_relevance_checker_tool(llm=None):
    llm = llm or GroqLLM(model="gemma2-9b-it", temperature=0.0)

    def relevance_checker(context: str, question: str) -> bool:
        prompt = f"""
        Determine if the context is relevant to the question.
        Context: {context}
        Question: {question}
        Return STRICTLY "true" or "false" only.
        """
        try:
            reply = llm(prompt).strip().lower()
            return reply == "true"
        except Exception:
            return False
    
    return Tool.from_function(
        func=relevance_checker,
        name="ContextRelevanceChecker",
        description="Checks if the provided context is relevant to the actual question."
    )
