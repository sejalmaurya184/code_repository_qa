# Code Repository Q&A Assistant

A Django web app that answers questions about any public GitHub repository. Paste a repo URL, ask in plain English, and get a short explanation with the exact file, function and line numbers as evidence.

**Built with:** Django, Tree-sitter, Sentence Transformers, FAISS and Google Gemini (free tier).

## How it works
1. Clones the repository (code is never executed) and records the commit.
2. Tree-sitter splits the code into functions, methods and classes.
3. Embeddings + FAISS (meaning) and BM25 (keywords) find the top 5 matching chunks.
4. Gemini explains them using only that evidence. If nothing relevant is found, it says "Not enough evidence".

## Requirements
- Python 3.12
- Git
- Free Gemini API key: https://aistudio.google.com/apikey

## Run it
```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env
```
Open `.env` and set `GEMINI_API_KEY` and `DJANGO_SECRET_KEY`, then:
```bash
python manage.py migrate
python manage.py test repository_qa    # optional: 63 tests
python manage.py runserver
```
Open http://127.0.0.1:8000/ and index a repo such as `https://github.com/pallets/itsdangerous`. The first run downloads the embedding model (about 90 MB).

## Example questions
- What does the URLSafeSerializer do?
- How are signatures verified and timestamps checked?
- What is the weather forecast in Paris tomorrow? (answers "Not enough evidence")

## Notes
- Never commit your `.env` file.
- The free Gemini tier may use submitted content to improve Google's products, so don't index private code.
- Search quality depends on the embedding model. A 20-question benchmark is included: `python manage.py evaluate <repo_id>`.
