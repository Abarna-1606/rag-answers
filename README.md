# Retrieval-Augmented Answers

A small Python app that answers questions **from my own documents**, not from a model's memory.
It shows which passages the answer came from, and says so honestly when the answer is not in the documents.

The documents are three short text files about a made-up college ("Sunrise Engineering College"): admissions and fees, hostel and transport, exams and placements.

## How it works (`rag.py`)

1. **Documents chunked**: each file in `docs/` is split into sentences, then grouped into chunks of up to 250 characters. The last sentence of a chunk is repeated at the start of the next one, so a fact on a boundary is not lost.
2. **Documents embedded**: every chunk becomes a TF-IDF vector (a weight for each word, rarer words weigh more). Words are lightly stemmed, so "attendance" matches "attend". A question is embedded the same way.
3. **Retrieval**: cosine similarity between the question vector and every chunk vector. The top 2 chunks are kept.
4. **Retrieved passages shown with the answer**: output lists the source file, chunk number, similarity score and the passage text.
5. **Honest "not in the documents" response**: if the best score is below `THRESHOLD` (0.17), the app replies `I could not find this in the documents.` and shows no passages. Question words that appear nowhere in the documents also lower the score.

## Run it

No API key is needed.

```bash
pip install -r requirements.txt
python main.py                          # interactive
python main.py "What is the annual tuition fee?"
```

Optional: if you set `ANTHROPIC_API_KEY` (and `pip install anthropic`), a model writes the answer using only the retrieved passages. Without a key, the app returns the best matching sentence. The retrieved passages are shown in both modes.

## Sample output

```
Q: What is the annual tuition fee?
A: The annual tuition fee for BE programmes is Rs 85,000.
   - source: admissions_fees.txt (chunk 3, score 0.40)

Q: Who won the football world cup in 2018?
A: I could not find this in the documents.

Q: Is there a library on campus?
A: I could not find this in the documents.
```

## Tests

```bash
pytest
```

Tests check chunking, that the right source file is retrieved for fee, hostel and placement questions, and that questions not in the documents get the "not found" response.

## Decisions and limits

- **TF-IDF instead of a neural embedding model**: it runs offline with no API key, no download and no extra libraries, which makes the project easy to run and test. Its weakness is that it matches words, not meaning: "cost" will not match "fee". A neural embedding model would fix this and is the natural next step.
- **Threshold 0.17** was tuned by hand on about a dozen questions. It is a trade-off: higher means more "not found" answers, lower means more wrong answers on unrelated questions.
- Sentences are split on full stops, so the documents avoid abbreviations with dots ("Rs 85,000", not "Rs. 85,000").
- The optional model-written answer path has not been tested against the live API.
