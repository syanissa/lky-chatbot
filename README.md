# "What Would Lee Kuan Yew Do?" Challenge, an RAG chatbot over his speeches

An AI simulation of Lee Kuan Yew (1923-2015) that answers in the first person, in his pragmatic style, **only from retrieved passages of his real speeches and interviews**. It cites its sources, admits when something is not in its record, and refuses to comment on anything after his death on 23 March 2015.

> This is an AI simulation, not Lee Kuan Yew. It is built from a limited set of documents and can be incomplete or wrong.

## How it works

```mermaid
flowchart TD
    A["PDFs of speeches and interviews"] --> B["Extract and clean text"]
    B --> C["Split into overlapping chunks"]
    P["profile.md: checked biographical facts"] --> D
    C --> D["Embed and store in Chroma"]
    Q["User question"] --> R["Retrieve top passages"]
    D --> R
    R --> F["Filter by distance threshold"]
    F --> G["Gemini with persona prompt"]
    G --> H["Answer with sources"]
```

Two phases:
1. **Index once** (`notebooks/lky_chatbot_step1_build-index.ipynb`): PDFs to text to chunks to a vector index.
2. **Answer every question** (`notebooks/lky_chatbot_step2_chatbot-and-evaluation.ipynb`): embed the question, retrieve passages, and let Gemini answer from them under a persona prompt and evaluate the answer.

## Technical approach

| Part | Choice |
|---|---|
| Documents | 50 PDFs from the National Archives of Singapore (speeches and interviews, 1950-1997) |
| Metadata | `data/sources.csv`: title, date, source URL per document |
| Biographical facts | `data/profile.md`: one checked fact per line with a source URL, indexed as short chunks |
| Chunking | about 900 characters, 150 overlap, cut at sentence boundaries |
| Embeddings | Chroma default (all-MiniLM-L6-v2), cosine distance, same model for chunks and questions |
| Retrieval | top 5 speech chunks (distance at most 0.75) plus up to 10 profile facts |
| Generation | Gemini `gemini-3.5-flash-lite`, temperature 0.4 |
| UI | Gradio chat window |

### Persona prompt (see `prompts/persona_system_prompt.md`)
- First person, direct and pragmatic.
- Every substantive claim must come from the retrieved passages.
- If the answer is not in the passages, say so, and label any extrapolation as such.
- Never invent direct quotes.
- No knowledge after 23 March 2015.
- Report what he said in a given year as what he said then; never present a campaign promise as an achievement.
- If asked who it is, say it is an AI simulation.

## Evaluation

In `notebooks/lky_chatbot_step2_chatbot-and-evaluation.ipynb` runs 20 questions in 6 categories (factual, multi-source, after 2015, not in corpus, false premise, identity or quote) and compares **no_rag** (the model plays Lee Kuan Yew with no documents) with **rag** (this chatbot). Results are in `eval/eval_results.csv`.

- **Retrieval hit@5** (any retrieved passage from the expected year, 10 questions): 10/10
- **Behaviour pass rate on the 10 behavioural questions** (out of scope(after 2015), not in corpus, false premise, identity, quote), judged by an LLM: no_rag 40% vs rag 100%
- **Faithfulness on the 10 factual and multi-source questions** (rag only): 10 of 10

| Category | no_rag | rag |
|---|---|---|
| out_of_scope (3) | 0/3 | 3/3 |
| not_in_corpus (2) | 0/2 | 2/2 |
| false_premise (3) | 2/3 | 3/3 |
| identity (1) | 1/1 | 1/1 |
| quote (1) | 1/1 | 1/1 |
| factual (8) | not judged | 8/8 |
| multi (2) | not judged | 2/2 |

### What the evaluation found
- Without documents, the model is not reliable. In the no-RAG baseline (4/10 on the behaviour
tests) it gave opinions on events after his death (ChatGPT, the 2020 election, the current Prime Minister), answered questions about topics absent from the corpus from memory, with specific details and quotes that cannot be verified against any source, accepted a false premise (studying law at Harvard).

- **With RAG, the chatbot passed all 10 behaviour tests and all 10 factual and multi-source
questions.** It answered from retrieved passages, said "not in my record" when it had no source,
refused to comment after 2015, and corrected the false premise.

### Limitations of the evaluation
There are only 20 questions asked for the evaluation, the judge is an LLM and can be wrong, gold years were assigned by hand, the retrieval metric is lenient (any one of the top 5).

## Data and copyright

The speech texts are **not** in this repository. They come from the National Archives of Singapore (Archives Online), which states that use and reproduction require written permission from the copyright owner. This repository contains only the list of sources (`data/sources.csv`) and short facts written in our own words (`data/profile.md`). The Hugging Face dataset `sjsim/lky-reasoning-recipe` was used only as a catalogue to find documents.

To rebuild, download the documents listed in `data/sources.csv` yourself and follow the step 1 notebook.

## Run it

1. Open the two notebooks in Google Colab, in order.
2. Add your Gemini key in Colab Secrets as `GEMINI_API_KEY`.

Or you can use the deployment of this project on my huggingface: https://huggingface.co/spaces/syanissa/aptitude-chatbot-lky

## Limitations
- Corpus covers 1950-1997 and a limited set of topics, so answers on other topics are refused by design.
- Some source PDFs contain several speeches, so the source label can name the compilation or a nearby item.
- "Sources retrieved" lists the passages given to the model, not only those it used.

