# Chat-with-Your-Context

## Overview 
This project is an intelligent AI chatbot built using a **LangChain ReAct Agent**.
It dynamically reasons through user queries, determines whether sufficient context is available, and takes appropriate actions such as performing web searches to generate accurate and context-aware responses.


Unlike traditional chatbots, this system actively decides what to do next, making it more adaptive and intelligent.
---

## Key Features
 - **Context-Awareness:** The agent uses a Context Presence Judge to determine if a user's query includes necessary background information.
 - **Autonomous Web Search:** If context is missing, the Web Search Tool is triggered to find relevant information online.
 - **Context Validation:** The Context Relevance Checker ensures that any retrieved or provided context is actually useful for answering the question.
 - **Clean Input Processing:** The Context Splitter separates the context from the core question, providing a clean input for the final LLM response.
 - **ReAct Reasoning Framework:** The agent's reasoning is based on the ReAct (Reasoning and Acting) framework, allowing it to "think" step-by-step and choose tools dynamically.

---

## Agent Workflow
  -  User submits a query
  - Check if context exists
  - If missing → perform web search
  - Validate context relevance
  - Split context and question
  - Send structured input to LLM
  - Generate final answer

---

## Flowchart

![App Screenshot](flowchart.png)

---

## Tools Used
ContextPresenceJudge

WebSearch (Tavily)

ContextRelevanceChecker

ContextSplitter

---

## Requirements
 - Groq API Key
   
 - Tavily API Key

---

## How to Run

1- Clone the repo:

~~~
git clone https://github.com/AsmaaIbrahimMoussa/Chat-with-Your-Context.git
cd Chat-with-Your-Context
~~~

2- Install dependencies:

~~~
pip install -r requirements.txt
~~~

3- Set up environment variables:
Create a .env file in the project root and add your API keys:

~~~
GROQ_API_KEY="your_groq_api_key"
TAVILY_API_KEY="your_tavily_api_key"
~~~

4- Run the agent_runner.py script to start the chatbot in your terminal:

~~~
python agent_runner.py
~~~

You can then type your questions and observe the agent's step-by-step reasoning and final response.

---

## Auther
**Asmaa Ibrahim** 
AI & Machine Learning Engineer 
