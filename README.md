# Digital Twin

**An open-source AI that represents you in interviews.**

Recruiters and hiring managers ask it questions. It answers from your own resume and profile, not from the open internet. It uses retrieval-augmented generation (RAG): it searches your resume text before it answers, so answers stay grounded in your real experience.

You can run it with your own resume. The included profile is Parth Parikh's.

> **Demo:** add a GIF or a live link here. Something like:
>
> `![Digital Twin demo](docs/demo.gif)`
>
> Live demo: *(add link)*

## Quick start

```shell
git clone https://github.com/parikhparth23/digital_twin.git
cd digital_twin
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add your GEMINI_API_KEY
python rag/ingest.py        # build the vector store from resources/
chainlit run main.py
```

Open the URL shown in the terminal. That is all.

## What it does

* **Chat interface:** a Chainlit web app with starter questions.
* **Grounded answers:** a resume search tool, backed by a local ChromaDB vector store and the `all-MiniLM-L6-v2` embedding model.
* **Tool orchestration:** the model can search the resume, keep a checklist for multi-step questions, and log questions it cannot answer.
* **Out-of-scope refusals:** it declines questions that are not about the candidate's professional background.
* **Quality scoring:** an evaluation pipeline scores answers with Google Gemini for faithfulness, relevance, persona and refusals.
* **Optional Telegram log:** sends unanswered questions to a Telegram chat.
* **Docker support:** one command to build and run the container.

## Use it with your own resume

1. Replace `resources/resume.pdf` with your resume.
2. Replace `resources/summary.txt` with your professional summary.
3. Edit `context.py`: change the name, role, scope and starter questions.
4. Rebuild the vector store:

```shell
python rag/ingest.py
```

5. Start the app again with `chainlit run main.py`.

This is a good template if you want a personal AI assistant that answers from your documents. The resume loader, chunker, vector store and tool loop are small and easy to adapt to other document sets.

## Architecture and flow

1. `main.py` starts the Chainlit app, shows starter prompts, and forwards each message to `ask_digital_twin()`.
2. `inference.py` builds the prompt from `context.py` and calls an OpenAI-compatible chat endpoint. The default model is Google Gemini (`gemini-3.1-flash-lite`) through Google's OpenAI-compatible endpoint.
3. If the model asks for a tool, `tools.py` runs it and sends the result back. This repeats until the model gives a final answer.
4. `rag/ingest.py` reads `resources/resume.pdf` and `resources/summary.txt`, splits them into chunks, embeds them and stores them in `chroma_db`.
5. `rag/retrieval.py` finds the top matching chunks for a query. `tools.py` exposes that as `search_resume()`.
6. `evaluation/judge.py` scores answers with Google Gemini.

### Component summary

| File | Role |
| --- | --- |
| `main.py` | Chainlit app, session start, message handler |
| `context.py` | Persona, scope, answer style, starter prompts |
| `inference.py` | Chat completion call and tool loop |
| `tools.py` | Tool schemas and handlers: resume search, checklist, Telegram log |
| `rag/vectorstore.py` | ChromaDB client and embedding model |
| `rag/ingest.py` | Load, chunk, embed and store documents |
| `rag/retrieval.py` | Semantic search over stored chunks |
| `evaluation/judge.py` | Gemini-based answer scoring |
| `evaluation/evaluate.py` | Runs the dataset through the judge |

## Configuration

Copy `.env.example` to `.env` and fill in the values.

```dotenv
GEMINI_API_KEY=your-google-genai-api-key
TELEGRAM_TOKEN=your-telegram-bot-token
TELEGRAM_CHAT_ID=your-telegram-chat-id
```

* `GEMINI_API_KEY` is required. It is used by `inference.py` and `evaluation/judge.py`.
* `TELEGRAM_TOKEN` and `TELEGRAM_CHAT_ID` are optional. Leave them blank to disable notifications.

## Run evaluation

```shell
python evaluation/evaluate.py
```

The script reads `evaluation/dataset.json` and writes scores to `evaluation/results.json`. Run `python evaluation/metrics.py` to print the average scores.

## Docker

```shell
docker build -t digital-twin .
docker run -p 8000:8000 --env-file .env digital-twin
```

The app is then available on port `8000`. If `chroma_db/` does not exist, the container builds the vector store on first start.

## Evaluation output

`evaluation/results.json` is generated locally and ignored by git. It contains real answers about the candidate, so do not commit it.

## Roadmap

* Authentication for the web UI
* Health check endpoint
* Retry and fallback logic for external APIs
* Unit and integration tests
* CI for builds and tests

## Contributing

Issues and pull requests are welcome. If this project helps you build your own digital twin, please star the repo. It helps other people find it.

## License

MIT. See [LICENSE](LICENSE).
