from langchain.agents import create_react_agent, AgentExecutor
from langchain.prompts import PromptTemplate
from functools import lru_cache

from src.llm.groq_wrapper import GroqLLM
from src.tools.context_presence_judge import create_context_presence_judge_tool
from src.tools.web_search import create_web_search_tool
from src.tools.context_relevance_checker import create_context_relevance_checker_tool
from src.tools.ContextSplitter import create_context_splitter_tool



@lru_cache(maxsize=1)
def create_agent_executor() -> AgentExecutor:
    tools = [
        create_context_presence_judge_tool(),
        create_web_search_tool(),
        create_context_relevance_checker_tool(),
        create_context_splitter_tool()
    ]

    llm = GroqLLM(model="gemma2-9b-it", temperature=0.1)

    prompt = PromptTemplate.from_template("""
You are a reasoning assistant that can use tools to answer user questions.

TOOLS: {tools}
TOOL NAMES: {tool_names}

INSTRUCTIONS:
- Always think step by step.
- Use tools only if needed.
- Follow this exact format:
  Thought: <reasoning>
  Action: <tool name>
  Action Input: <tool input>
- When the tool returns an Observation, continue reasoning.
- ONLY when completely done, write:
  Final Answer: <answer>
- DO NOT write Final Answer and Action in the same step.

Scratchpad:
{agent_scratchpad}

User Question: {input}
""")

    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        handle_parsing_errors=True,
        verbose=True,
        return_intermediate_steps=True
    )
    return executor

def answer_question(user_input: str):
    executor = create_agent_executor()
    return executor.invoke({"input": user_input})

while True:
    user_input = input("Enter your question (or 'exit' to quit): ")
    if user_input.lower() == 'exit':
        break
    response = answer_question(user_input)
    print("Response:", response['output'])
