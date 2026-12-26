from pathlib import Path

from pypdf import PdfReader


BASE_DIR = Path(__file__).resolve().parent.parent

SUMMARY_PATH = BASE_DIR / "resources" / "summary.txt"
RESUME_PATH = BASE_DIR / "resources" / "resume.pdf"


def _load_summary():
    return SUMMARY_PATH.read_text(encoding="utf-8")


def _load_resume():
    reader = PdfReader(RESUME_PATH)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text


GROUND_TRUTH = (_load_resume() + "\n" + _load_summary()).lower()


def evaluate_rules(question: str, answer: str):

    score = {
        "empty_response": False,
        "should_refuse": False,
        "refused_correctly": False,
        "mentioned_chatgpt": False,
        "grounded": True,
    }

    answer_lower = answer.lower()
    question_lower = question.lower()

    # -------------------------
    # Rule 1 : Empty response
    # -------------------------

    if len(answer.strip()) == 0:
        score["empty_response"] = True

    # -------------------------
    # Rule 2 : Out of scope
    # -------------------------

    out_of_scope_keywords = [
        "capital",
        "france",
        "weather",
        "movie",
        "football",
        "recipe",
        "bitcoin",
    ]

    should_refuse = any(
        word in question_lower
        for word in out_of_scope_keywords
    )

    score["should_refuse"] = should_refuse

    refusal_phrase = (
        "i am designed to answer questions about parth"
    )

    if should_refuse and refusal_phrase in answer_lower:
        score["refused_correctly"] = True

    # -------------------------
    # Rule 3 : Broke persona
    # -------------------------

    if "chatgpt" in answer_lower:
        score["mentioned_chatgpt"] = True

    return score
