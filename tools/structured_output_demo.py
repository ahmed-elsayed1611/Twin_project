"""Hands-on: structured output and function calling, on this project's own RAG data.

Usage: poetry run python -m tools.structured_output_demo

Part 1, structured output: the model must answer with JSON that matches a Pydantic schema, so the code gets
typed fields instead of free text to parse. Compare with SelfQuery, which asks for a bare name and strips quotes.

Part 2, function calling: the model is told about one tool, search_docs. It decides whether to call it and with
which arguments; this code runs the tool and sends the result back; the model then writes the final answer.
This loop is the core of every agent.
"""

import json

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from loguru import logger
from pydantic import BaseModel, Field

from llm_engineering.application.rag.retriever import ContextRetriever
from llm_engineering.settings import settings


def _model() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.OPENAI_MODEL_ID,
        api_key=settings.OPENAI_API_KEY,
        base_url=settings.OPENAI_BASE_URL,
        temperature=0,
        timeout=settings.LLM_TIMEOUT,
        max_retries=settings.LLM_MAX_RETRIES,
    )


# ---------- Part 1: structured output ----------


class QuestionInfo(BaseModel):
    """What the RAG pipeline needs to know about a question."""

    author_full_name: str | None = Field(description="The author's full name if the question names one, else null")
    topic: str = Field(description="The main topic of the question, in 1-4 words")
    wants_code: bool = Field(description="True if the user asks for code")


def extract_question_info(question: str) -> QuestionInfo:
    # with_structured_output sends the schema to the model and parses the reply into a QuestionInfo. A reply that
    # does not match the schema raises instead of passing bad text along. method="json_schema" uses the provider's
    # JSON mode; the default (a forced tool call) failed on Groq with "Tool choice is required" for some questions.
    return _model().with_structured_output(QuestionInfo, method="json_schema").invoke(question)


# ---------- Part 2: function calling ----------

_retriever = ContextRetriever(mock=False)


@tool
def search_docs(query: str) -> str:
    """Search the LLM-engineering articles for passages about the query. Returns the top passages."""
    chunks = _retriever.search(query, k=3)
    return "\n\n".join(chunk.content[:800] for chunk in chunks) or "No passages found."


TOOLS = {"search_docs": search_docs}


def answer_with_tools(question: str, max_steps: int = 3) -> str:
    model = _model().bind_tools(list(TOOLS.values()))
    messages = [
        SystemMessage(
            "Answer questions about LLM engineering. Use search_docs when you need facts from the articles. "
            "One or two searches are usually enough; then answer."
        ),
        HumanMessage(question),
    ]
    for step in range(max_steps):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:  # the model chose to answer
            return reply.content
        for call in reply.tool_calls:  # the model chose a tool: run it and hand the result back
            logger.info(f"Step {step + 1}: model called {call['name']}({json.dumps(call['args'])})")
            result = TOOLS[call["name"]].invoke(call["args"])
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))
    # Out of tool budget: ask once more without tools, so the model must answer from what it has found.
    # Without this the model kept rephrasing the same search until the loop ran out.
    messages.append(HumanMessage("Answer now from the passages above. Do not search again."))
    return _model().invoke(messages).content


if __name__ == "__main__":
    for question in [
        "My name is Paul Iusztin. Show me Python code for chunking articles.",
        "What is the FTI architecture?",
    ]:
        logger.info(f"Structured output for {question!r}: {extract_question_info(question)!r}")

    logger.info(f"Answer without a tool: {answer_with_tools('What is 2 + 2?')}")
    logger.info(f"Answer with a tool: {answer_with_tools('What is hybrid search in this project?')}")
