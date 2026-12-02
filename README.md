# LangChain Document Q&A

A document question-answering pipeline built with **LangChain**. Users ask questions in plain language and get answers drawn from a set of business documents, with the sources listed.

The code here is a **clean demo version** with two fictional sample documents (`refund_policy.txt`, `onboarding_guide.txt`). It runs in two modes: full LangChain + OpenAI mode when `OPENAI_API_KEY` is set, and an offline TF-IDF mode so the whole pipeline can be tried and inspected without any API key.

## Features

- **Document loading** reads text files (swap in PDF/Word loaders for production)
- **Text splitting** breaks documents into overlapping chunks
- **Embeddings and a FAISS vector store** make the chunks searchable by meaning
- A **retrieval chain** passes the best-matching chunks to the LLM with the question
- Answers stay grounded in the documents, with the **sources listed**
- Offline mode demonstrates the same load -> split -> retrieve flow with TF-IDF

## How it works

```
Documents  ->  Loader  ->  Text splitter  ->  Embeddings  ->  Vector store
                                                                  |
Question  ------------------------------------------------>  Retriever
                                                                  |
                                                     Prompt + LLM chain
                                                                  |
                                                     Answer + sources
```

## Run it

```bash
pip install -r requirements.txt

# offline mode, no API key needed:
python qa_pipeline.py "What is the refund window for damaged items?" --offline

# full mode:
export OPENAI_API_KEY=your-key
python qa_pipeline.py "How long is the probation period?"
```

## Tech stack

Python, LangChain, FAISS, OpenAI API (embeddings + chat), TF-IDF fallback for offline runs. Production version also supports PDF/Word loaders and Gemini.

## Related

- [RAG knowledge search](https://github.com/mrsaurabhkumarsharma/rag-knowledge-search)
- [MCP business tools server](https://github.com/mrsaurabhkumarsharma/mcp-business-tools-server)

## Author

**Saurabh Kumar Sharma**, Automation Specialist  
[Portfolio](https://mrsaurabhkumarsharma.github.io) · [LinkedIn](https://www.linkedin.com/in/saurabh-sharma-7aa432416) · mrsaurabhkumarsharma@gmail.com
