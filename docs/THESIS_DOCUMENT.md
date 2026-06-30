# Thesis Project Document

## 1. Project Title

**Development of an AI-powered chatbot for common maternity health problems**

The project builds a Vietnamese maternity-information chatbot that combines a cleaned medical-information corpus, retrieval-augmented generation (RAG), a locally served Qwen2.5 7B model, and a LoRA/QLoRA adaptation workflow. The system is designed as a research prototype for thesis demonstration, not as a replacement for professional medical diagnosis.

## 2. Motivation

Pregnant users often need quick explanations about common symptoms, nutrition, prenatal care, warning signs, and postpartum issues. Existing web information is scattered across hospital pages, health articles, and community-style posts. Some sources contain useful information, but they also include advertisements, navigation text, repeated boilerplate, and personal case details that are not suitable for direct model training or retrieval.

The project addresses this by building a pipeline that:

- crawls and preprocesses Vietnamese maternity-related content;
- removes unrelated, duplicated, private, or advertisement-heavy text;
- builds a final RAG corpus for retrieval;
- creates supervised fine-tuning data for a maternity-domain assistant;
- evaluates whether LoRA adaptation improves model answers;
- serves the final chatbot locally through a web application.

## 3. Main Objectives

The thesis has five main objectives.

1. Build a Vietnamese maternity-health corpus from crawled web data.
2. Clean and filter the corpus so it is suitable for RAG and model adaptation.
3. Implement a retrieval pipeline using Qdrant, BGE-M3 embeddings, BM25 hybrid search, and BGE reranking.
4. Fine-tune or adapt a Qwen2.5 7B instruction model using LoRA/QLoRA with curated maternity QA samples.
5. Evaluate the model and demonstrate the system through a local FastAPI + React web application.

## 4. Dataset Summary

The project uses three important final data artifacts.

| Artifact | Count | Purpose |
|---|---:|---|
| Final RAG corpus | 2,077 chunks | Indexed into Qdrant for retrieval |
| Training QA dataset | 991 samples | Used for LoRA/QLoRA model adaptation |
| Validation QA dataset | 125 samples | Used for final model-quality evaluation |

The intermediate cleaned corpus contains 3,280 chunks, but the deployed RAG corpus uses the stricter 2,077-chunk version. The reduction was intentional: noisy passages, duplicated content, advertisements, weak maternity relevance, and personal-case details were removed or generalized.

## 5. Data Processing Pipeline

The data pipeline follows a staged design.

1. **Crawling**  
   The crawler collects web pages from selected Vietnamese maternity and health-related sources. Each raw page is saved with metadata such as title, source, URL, and crawl timestamp.

2. **Text extraction and normalization**  
   Raw HTML is converted into readable text. Encoding problems, whitespace issues, boilerplate fragments, and repeated page elements are cleaned.

3. **Filtering**  
   Text that is unrelated to maternity, too short, too noisy, duplicated, or unsuitable for medical-information support is removed. Personal case details are not copied directly into training samples; only generalizable medical knowledge is kept.

4. **Chunking**  
   Cleaned documents are split into focused chunks. The goal is to keep enough context for retrieval without creating passages that are too broad.

5. **Final RAG sweep**  
   A stricter final pass keeps only chunks that are useful for retrieval. This produces the final RAG corpus used by the web app.

6. **SFT data creation**  
   Useful chunks are converted into instruction-style QA samples. The final dataset is split into training and validation sets.

## 6. RAG Architecture

The RAG pipeline is designed to retrieve evidence before generating an answer.

The current retrieval stack includes:

- **Qdrant** as the vector database;
- **BAAI/bge-m3** as the dense embedding model;
- **BM25** as the lexical keyword matching component;
- **hybrid score fusion** to combine dense and lexical retrieval;
- **BAAI/bge-reranker-v2-m3** as the cross-encoder reranker;
- **document diversity filtering** so top results are not dominated by one source.

The retrieval process works as follows.

1. User question is received by the backend.
2. The query is embedded using BGE-M3.
3. Dense search retrieves semantically similar chunks from Qdrant.
4. BM25 retrieves keyword-relevant chunks from the local chunk corpus.
5. Dense and BM25 scores are normalized and merged.
6. Candidate chunks are optionally reranked by the BGE reranker.
7. The final evidence is inserted into the prompt sent to the LLM.

This design is useful because Vietnamese user questions may be informal, while the source documents often use more formal medical language. Dense retrieval handles semantic similarity, while BM25 helps preserve exact medical terms.

## 7. Model Adaptation

The project uses the Qwen2.5 7B instruction model family. Full fine-tuning a 7B model is too expensive for the available hardware, so the thesis uses LoRA/QLoRA-style parameter-efficient adaptation.

The model adaptation setup includes:

- base model family: Qwen2.5 7B Instruct;
- training method: LoRA/QLoRA through Unsloth-compatible workflow;
- final train split: 991 samples;
- validation split: 125 samples;
- target behavior: concise, Vietnamese, maternity-focused answers with cautious medical wording.

The adapted model is exported to a local GGUF model for llama.cpp / llama-server inference. The web backend sends OpenAI-compatible chat-completion requests to the local llama-server endpoint.

## 8. Web Application

The web application is built with:

- **FastAPI** backend;
- **React + Vite** frontend;
- **SQLite** for demo chat sessions and chat history;
- **Qdrant** for RAG retrieval;
- **llama-server** for local GGUF inference.

Main web app features:

- demo login;
- chat session list;
- persistent chat history;
- RAG evidence display;
- local model generation through llama-server;
- hybrid retrieval and reranking;
- safety-oriented prompt and guard logic;
- fallback/mock mode for testing without the model.

## 9. Safety and Limitations

The assistant is designed for information support only. It should not diagnose, prescribe, or replace a doctor.

Safety-related measures include:

- limiting the assistant to maternity-related topics;
- using retrieved evidence to reduce hallucination;
- conservative system prompt;
- guard logic for grounding and risky cases;
- warning behavior for high-risk symptoms;
- avoiding direct use of private personal cases in the training data.

Important limitations:

- automatic metrics do not guarantee clinical correctness;
- the validation set is useful for thesis-level comparison but still small;
- the RAG retrieval benchmark should be expanded in future work;
- medical expert review is required before any real healthcare deployment;
- the system currently uses a fixed local corpus and does not automatically update medical guidance.

## 10. Evaluation Summary

The final model-quality evaluation compares the base Qwen2.5 7B model against the LoRA-adapted model on all 125 validation samples.

| Metric | Base model | LoRA-adapted model |
|---|---:|---:|
| ROUGE-1 F1 | 0.457936 | 0.638498 |
| ROUGE-2 F1 | 0.213977 | 0.301186 |
| ROUGE-L F1 | 0.272607 | 0.380482 |
| BLEU | 3.531274 | 9.138915 |
| Token-F1 | 0.261807 | 0.392570 |
| Average generated tokens | 172.872 | 45.488 |
| Average generation time | 21.734285 s | 8.832751 s |

The LoRA-adapted model achieved higher ROUGE-1 F1 on 110 out of 125 validation samples. The base model performed better on 15 samples. This indicates that the LoRA adapter improved alignment with the curated maternity QA reference answers.

The base model had higher recall because it generated much longer responses, but the LoRA model achieved better F1 and BLEU because its answers were shorter and closer to the expected answer style.

## 11. Final Project Outcome

The thesis project produced:

- a cleaned Vietnamese maternity RAG corpus;
- a supervised fine-tuning dataset;
- a Qwen2.5 7B LoRA adaptation workflow;
- a local GGUF inference path;
- a Qdrant-based hybrid retrieval system;
- a FastAPI + React chatbot interface;
- model-quality evaluation notebooks and figures;
- thesis-ready documentation and report materials.

The final system is suitable as a thesis prototype demonstrating how RAG and LoRA adaptation can be combined for a Vietnamese maternity-information assistant.
