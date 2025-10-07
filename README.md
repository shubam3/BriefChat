# Dialogue Summarization (Full‑Stack App)

A minimal full‑stack application to summarize multi‑turn dialogues. It is inspired by the DSM (Dialogue Structure Modeling) idea in the included notebook, but engineered to run locally with a FastAPI backend and a simple web UI.

## What it does (NLP focus)
- Input: a multi‑turn conversation with speaker tags (e.g., `#Person1#: ...`).
- Preprocessing (configurable):
  - Cleans filler words (e.g., “uh”, “um”, “you know”), normalizes whitespace.
  - Preserves turn structure (`Speaker: utterance`).
  - Optionally prepends lightweight DSM‑style dialogue act tags per turn (e.g., `[Question]`, `[Statement]`, `[Agreement]`).
- Summarization model:
  - Default: `google/flan-t5-base` (changeable via `DSM_MODEL`).
  - Prompt: “Summarize the following conversation:\n…”.
  - Generation: beam search (default 4), 128 token cap, `no_repeat_ngram_size=3`.
- Output: a concise abstractive summary.

Why this approach:
- Lightweight tagging gives the model structural hints without heavy dependencies.
- FLAN‑T5 is strong at instruction following and summarization out‑of‑the‑box.
- Parameters are exposed via environment variables for quick iteration.

## Repo structure (added files)
- `app/main.py`: FastAPI app, root route serving UI, `/summarize` endpoint.
- `app/model.py`: Model/tokenizer loader and summarization callable.
- `app/preprocess.py`: Cleaning + optional DSM‑style tagging.
- `templates/index.html`: Minimal UI to paste dialogue and get summary.
- `requirements.txt`: Pinned dependencies.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you plan to use larger models or run on GPU, ensure you have a recent PyTorch build (CUDA) and sufficient VRAM. You can also choose smaller models like `google/flan-t5-small` for CPU‑only setups.

## Run the API + UI
```bash
# from NLPFinal directory
uvicorn app.main:app --reload --port 8000
```
- Open `http://localhost:8000` (serves `templates/index.html`).
- Open `http://localhost:8000/docs` for interactive API docs.

## Environment variables
- `DSM_MODEL` (default: `google/flan-t5-base`) – try `google/flan-t5-small`, `google/flan-t5-large` as resources allow.
- `DSM_MAX_INPUT` (default: `1024`) – tokenizer input cap.
- `DSM_MAX_SUMMARY` (default: `128`) – max generated tokens.
- `DSM_NUM_BEAMS` (default: `4`) – beam size.

Example:
```bash
DSM_MODEL=google/flan-t5-large DSM_NUM_BEAMS=6 \
uvicorn app.main:app --reload --port 8000
```

## Using the Web UI
1. Paste a conversation into the textarea, e.g.:
```
#Person1#: Hello, could you help me with my bill?
#Person2#: Sure, what seems to be the issue?
#Person1#: I was charged for laundry I didn't use.
#Person2#: I'll check and correct it.
```
2. Keep “Add DSM‑style tags” checked for structure cues (you can toggle it to compare).
3. Click “Summarize”. The summary appears below.

## API usage
- Endpoint: `POST /summarize`
- Request JSON:
```json
{
  "dialogue": "#Person1#: ...\n#Person2#: ...",
  "add_tags": true
}
```
- Response JSON:
```json
{ "summary": "..." }
```

## NLP details and extensibility
- Preprocessing heuristics live in `app/preprocess.py`. You can:
  - Refine tagging logic (e.g., improve disagreement detection, add `[Action]`, `[Plan]`).
  - Add speaker role normalization (e.g., map diverse speaker IDs to A/B).
  - Integrate coreference resolution (optional): `spacy-coref` is included in requirements but not required. For reliability across platforms, it is disabled by default in code.
- Modeling options in `app/model.py`:
  - Swap `DSM_MODEL` to BART (`facebook/bart-large-cnn`), PEGASUS, or long‑context variants if dialogues are long.
  - Adjust decoding: `length_penalty`, `min_length`, temperature/sampling for more diversity.
  - For bigger models on limited GPUs, consider 8‑bit loading (bitsandbytes) and device mapping.

## Reproducibility and performance tips
- Pin your `DSM_MODEL` and decoding params when comparing runs.
- For long dialogues, consider chunk‑then‑merge summarization.
- Batch requests on the client if summarizing many dialogues offline (the current API handles one at a time by design).

## Optional: evaluate on DialogSum files (local)
If you have `dialogsum.test.jsonl` locally (included in this project):
- Write a small script that iterates dialogues, calls the local API, and computes ROUGE with `evaluate`:
```bash
python - << 'PY'
import json, evaluate, requests
rouge = evaluate.load('rouge')
refs, preds = [], []
for i, line in enumerate(open('dialogsum.test.jsonl')):
    if i >= 50: break
    d = json.loads(line)
    dialogue = d['dialogue']
    r = requests.post('http://localhost:8000/summarize', json={
        'dialogue': dialogue,
        'add_tags': True,
    })
    pred = r.json()['summary']
    # choose best of provided refs just for quick local analysis
    candidates = [d.get('summary1',''), d.get('summary2',''), d.get('summary3','')]
    best = max(candidates, key=lambda x: rouge.compute(predictions=[pred], references=[x])['rougeL'])
    refs.append(best)
    preds.append(pred)
print(rouge.compute(predictions=preds, references=refs))
PY
```
Note: For fair test reporting, avoid best‑of‑N selection and evaluate against a fixed reference or average over all.

## Troubleshooting
- Slow or OOM:
  - Use a smaller model (`flan-t5-small`), reduce `DSM_MAX_INPUT`, or lower `DSM_NUM_BEAMS`.
- Non‑English text:
  - FLAN‑T5 is primarily English; consider multilingual models if needed.
- Summaries too short/long:
  - Tune `DSM_MAX_SUMMARY` and decoding parameters.

## License and datasets
- DialogSum JSONL files are used for academic purposes only. Respect original dataset licenses.