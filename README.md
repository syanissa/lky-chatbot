\# "What Would Lee Kuan Yew Do?" Challenge, an RAG chatbot over his speeches

&#x20;

An AI simulation of Lee Kuan Yew (1923-2015) that answers in the first person, in his pragmatic style, \*\*only from retrieved passages of his real speeches and interviews\*\*. It cites its sources, admits when something is not in its record, and refuses to comment on anything after his death on 23 March 2015.

&#x20;

> This is an AI simulation, not Lee Kuan Yew. It is built from a limited set of documents and can be incomplete or wrong.

&#x20;

\## How it works

&#x20;

```mermaid

flowchart TD

&#x20;   A\["PDFs of speeches and interviews"] --> B\["Extract and clean text"]

&#x20;   B --> C\["Split into overlapping chunks"]

&#x20;   P\["profile.md: checked biographical facts"] --> D

&#x20;   C --> D\["Embed and store in Chroma"]

&#x20;   Q\["User question"] --> R\["Retrieve top passages"]

&#x20;   D --> R

&#x20;   R --> F\["Filter by distance threshold"]

&#x20;   F --> G\["Gemini with persona prompt"]

&#x20;   G --> H\["Answer with sources"]

```

&#x20;

Two phases:

1\. \*\*Index once\*\* (`notebooks/lky\_chatbot\_step1.ipynb`): PDFs to text to chunks to a vector index.

2\. \*\*Answer every question\*\* (`notebooks/lky\_chatbot\_step2.ipynb`): embed the question, retrieve passages, and let Gemini answer from them under a persona prompt.

&#x20;

\## Technical approach

&#x20;

| Part | Choice |

|---|---|

| Documents | \[FILL: number] PDFs from the National Archives of Singapore (speeches and interviews, \[FILL: year range]) |

| Metadata | `data/sources.csv`: title, date, source URL per document |

| Biographical facts | `data/profile.md`: one checked fact per line with a source URL, indexed as short chunks |

| Chunking | about 900 characters, 150 overlap, cut at sentence boundaries |

| Embeddings | Chroma default (all-MiniLM-L6-v2), cosine distance, same model for chunks and questions |

| Retrieval | top 5 speech chunks (distance at most 0.75) plus up to \[FILL: 3 or 6] profile facts |

| Generation | Gemini `\[FILL: model id]`, temperature 0.4 |

| UI | Gradio chat window |

&#x20;

\### Persona prompt (see `prompts/persona\_system\_prompt.md`)

\- First person, direct and pragmatic.

\- Every substantive claim must come from the retrieved passages.

\- If the answer is not in the passages, say so, and label any extrapolation as such.

\- Never invent direct quotes.

\- No knowledge after 23 March 2015.

\- Report what he said in a given year as what he said then; never present a campaign promise as an achievement.

\- If asked who it is, say it is an AI simulation.

&#x20;

\## Evaluation

&#x20;

`notebooks/lky\_chatbot\_step3\_eval.ipynb` runs 20 questions in 6 categories (factual, multi-source, after 2015, not in corpus, false premise, identity or quote) and compares \*\*no\_rag\*\* (the model plays Lee Kuan Yew with no documents) with \*\*rag\*\* (this chatbot). Results are in `eval/eval\_results.csv`.

&#x20;

\- \*\*Retrieval hit@5\*\* (any retrieved passage from the expected year, 10 questions): \[FILL]

\- \*\*Behaviour pass rate on the 10 behavioural questions\*\* (after 2015, not in corpus, false premise, identity, quote), judged by an LLM: no\_rag \[FILL]% vs rag \[FILL]%

\- \*\*Faithfulness on the 10 factual and multi-source questions\*\* (rag only): \[FILL] of 10

&#x20;

| Category | no\_rag | rag |

|---|---|---|

| out\_of\_scope (3) | \[FILL] | \[FILL] |

| not\_in\_corpus (2) | \[FILL] | \[FILL] |

| false\_premise (3) | \[FILL] | \[FILL] |

| identity (1) | \[FILL] | \[FILL] |

| quote (1) | \[FILL] | \[FILL] |

| factual (8) | not judged | \[FILL] |

| multi (2) | not judged | \[FILL] |

&#x20;

\### What the evaluation found

\- Without documents, the model invented opinions on events after his death (ChatGPT, the 2020 election, the current Prime Minister) and fabricated content about topics absent from the corpus.

\- A first version answered "who are you?" with "I am Lee Kuan Yew", and a compound question (birth date and roles) failed to retrieve the profile facts. Fixes: a persona rule to disclose it is a simulation, and separate retrieval for profile facts and speeches.

\- \[FILL: one failure you found yourself and what you changed.]

&#x20;

\### Limitations of the evaluation

Only 20 questions; the judge is an LLM and can be wrong \[FILL: same model as the answerer, or a different one]; gold years were assigned by hand; the retrieval metric is lenient (any one of the top 5).

&#x20;

\## Data and copyright

&#x20;

The speech texts are \*\*not\*\* in this repository. They come from the National Archives of Singapore (Archives Online), which states that use and reproduction require written permission from the copyright owner. This repository contains only the list of sources (`data/sources.csv`) and short facts written in our own words (`data/profile.md`). The PDFs and the vector index (which stores chunk text) are excluded by `.gitignore`. The Hugging Face dataset `sjsim/lky-reasoning-recipe` was used only as a catalogue to find documents.

&#x20;

To rebuild, download the documents listed in `data/sources.csv` yourself and follow the step 1 notebook.

&#x20;

\## Run it

&#x20;

1\. Open the three notebooks in Google Colab, in order.

2\. Add your Gemini key in Colab Secrets as `GEMINI\_API\_KEY`. Never commit keys.

3\. Step 1 builds the index from your PDFs, step 2 starts the chatbot, step 3 runs the evaluation.

&#x20;

\## Limitations

\- Corpus covers \[FILL: year range] and a limited set of topics, so answers on other topics are refused by design.

\- Some source PDFs contain several speeches, so the source label can name the compilation or a nearby item.

\- "Sources retrieved" lists the passages given to the model, not only those it used.

\- Short-term plan: \[FILL: e.g. split compilation PDFs per speech, add more years, strict faithfulness checks with a second judge model].

&#x20;

