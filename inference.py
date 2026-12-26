import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

from context import SYSTEM
from tools import tools, handle_tool_calls

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

MODEL_NAME = "gemini-3.1-flash-lite"

# Stop the tool loop after this many rounds to avoid infinite loops.
MAX_TOOL_ROUNDS = 8


def _final_answer(messages):
    """Ask the model for a final answer without any more tool calls."""
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        tools=tools,
        tool_choice="none",
    )
    content = response.choices[0].message.content
    return content or "I don't have enough information to answer that."


def ask_digital_twin(question: str, history: list | None = None):
    """Answer a question. `history` is a list of prior {"role", "content"} messages."""
    messages = [{"role": "system", "content": SYSTEM}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": question})

    for _ in range(MAX_TOOL_ROUNDS):

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=tools,
        )

        assistant = response.choices[0].message

        # If the model has finished, return the answer.
        if not assistant.tool_calls:
            if assistant.content:
                return assistant.content
            return _final_answer(messages)

        # Add assistant tool request.
        messages.append(assistant)

        # Execute tool(s).
        tool_results = handle_tool_calls(assistant.tool_calls)

        # Add tool outputs.
        messages.extend(tool_results)

    # Tool loop limit reached. Force a final answer.
    return _final_answer(messages)
