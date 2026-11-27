# LangChain Document Q&A

A document question-answering pipeline built with **LangChain**. Users ask questions in plain language and get answers drawn from a set of business documents.

> The source code is not public. This repository documents how the pipeline works. A live walkthrough is available on request.

## Features

- **Document loaders** read PDF, Word and text files
- **Text splitters** break documents into overlapping chunks
- **Embeddings and a vector store** make the chunks searchable by meaning
- A **retrieval chain** passes the best-matching chunks to the LLM with the question
- Answers stay grounded in the documents, with the sources listed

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

## Tech stack

Python, LangChain, LLMs (OpenAI and Gemini APIs), embeddings, vector store, prompt templates

## My role

I designed and built the pipeline: loaders, chunking, retrieval and the answer prompt.

## Related

- [RAG knowledge search](https://github.com/mrsaurabhkumarsharma/rag-knowledge-search)
- [MCP business tools server](https://github.com/mrsaurabhkumarsharma/mcp-business-tools-server)

## Author

**Saurabh Kumar Sharma**, Automation Specialist  
[Portfolio](https://mrsaurabhkumarsharma.github.io) · [LinkedIn](https://www.linkedin.com/in/saurabh-sharma-7aa432416) · mrsaurabhkumarsharma@gmail.com
