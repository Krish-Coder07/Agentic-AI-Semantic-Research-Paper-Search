# Agentic-AI-Semantic-Research-Paper-Search

This builds on an earlier project, [Semantic-Research-Paper-Search-Engine](https://github.com/Krish-Coder07/Semantic-Research-Paper-Search-Engine-), which let you search ML research papers by meaning instead of keywords and get a summary, keywords, and named entities for each result.

The earlier version was a fixed pipeline: you called one function and it ran through search, summary, keywords, and entities in that order. This version adds an agentic layer on top, using LangChain, so an LLM decides which tool to call based on what you actually ask instead of running the whole pipeline every time.

Built on top of the [ML-ArXiv-Papers dataset](https://huggingface.co/datasets/CShorten/ML-ArXiv-Papers), which contains titles and abstracts of machine learning papers from arXiv.

## What's new in this version

- An agent (LangChain's `create_agent`) that picks the right tool for a query instead of running a fixed pipeline
- Five tools the agent can call: search + summarize, keyword extraction, paper comparison, citation generation, and a novelty check
- The comparison, citation, and novelty tools use an LLM on top of the retrieved papers, not just raw retrieval
- Everything from the earlier version is still here underneath: FAISS search, summarization, KeyBERT, clustering, and the two-model NER setup

## What it does

- Takes a query like "find papers on Vision Transformers" and lets the agent decide it needs the search tool, then returns ranked results with summaries
- Extracts keywords from any text you give it
- Compares two papers by topic and returns a structured comparison across objective, methodology, contributions, and limitations
- Generates a citation for the closest matching paper in the index
- Checks how novel a research idea is against the papers in the index, and flags where the retrieval might be misleading (for example, "diffusion" matching MRI papers instead of diffusion models)

## How it works

1. **Data loading and cleaning** - loads the dataset, checks for missing values, looks at abstract/title length
2. **Embeddings and FAISS index** - `all-MiniLM-L6-v2` embeddings, indexed with FAISS for fast nearest-neighbor search
3. **Summarization** - `distilbart-cnn-12-6` shortens each abstract
4. **Keyword extraction** - KeyBERT pulls representative phrases
5. **Clustering** - KMeans groups papers into topics, labeled with top TF-IDF terms
6. **Named entity recognition** - a general-purpose spaCy model plus a biomedical model (`d4data/biomedical-ner-all`), filtered down to the labels that are actually reliable
7. **Metadata cards** - combines summary, keywords, and entities into one profile per paper
8. **Agentic layer** - the five tools above are wrapped with LangChain's `@tool` decorator and handed to an agent built with `create_agent`, backed by Claude

## API used

- **Anthropic Claude** (via LangChain's `ChatAnthropic`) powers the agent itself and the comparison, citation, and novelty tools. Needs an `ANTHROPIC_API_KEY` set in Colab secrets.
- No other external APIs. The embedding, summarization, and NER models all run locally through Hugging Face `transformers` and `sentence-transformers`.

## Entity recognition

The biomedical model is trained on clinical text, not ML papers, so it misfires on ML-specific terms with high confidence. The code keeps only the labels that turned out reliable in practice and drops generic ones that matched almost anything.

## Notes on the agent's output

The paper index only has 15,000 papers, so well-known papers (like the original Vision Transformer paper) sometimes aren't in it. When that happens, the agent says so instead of citing the closest match as if it were correct - worth knowing before trusting a citation or novelty check at face value.

## Requirements

- Python
- pandas, matplotlib
- sentence-transformers
- faiss-cpu
- transformers (pinned below version 5)
- keybert
- scikit-learn
- spacy (with the `en_core_web_sm` model)
- langchain, langchain-community, langchain-core, langchain-huggingface, langchain-anthropic

## Running it

Meant to be run in Google Colab, since it uses Google Drive to cache embeddings, the FAISS index, and entity counts between sessions. Run the cells top to bottom. Add your `ANTHROPIC_API_KEY` to Colab secrets before running the agent cells. The first run takes longer since it builds embeddings and the index from scratch; later runs load the cached files.

## Possible next steps

- Give the agent memory across turns so it can handle follow-up questions about the same paper
- Add a proper trend analysis, which would need a dataset with publication dates
- Add a search filter based on entities (for example, only show papers that mention a specific model or dataset)
- Package this into a simple web app instead of a notebook
