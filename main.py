import chainlit as cl
from dotenv import load_dotenv

from context import USER, STARTERS
from inference import ask_digital_twin

load_dotenv()

# Number of past messages kept for follow-up questions.
MAX_HISTORY_MESSAGES = 10


@cl.set_starters
async def set_starters():
    return STARTERS


@cl.on_chat_start
async def start():
    cl.user_session.set("history", [])
    cl.user_session.set("checklist_state", {"checklist": [], "completed": []})
    await cl.Message(content=USER).send()


@cl.on_message
async def main(message: cl.Message):
    history = cl.user_session.get("history") or []

    try:
        answer = await cl.make_async(ask_digital_twin)(
            message.content, list(history)
        )
    except Exception as e:
        print(f"Digital Twin error: {e}", flush=True)
        await cl.Message(
            content="Sorry, I could not answer right now. Please try again in a moment."
        ).send()
        return

    history.append({"role": "user", "content": message.content})
    history.append({"role": "assistant", "content": answer})
    cl.user_session.set("history", history[-MAX_HISTORY_MESSAGES:])

    await cl.Message(
        content=answer
    ).send()
