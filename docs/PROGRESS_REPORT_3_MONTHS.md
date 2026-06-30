# Three-Month Progress Report

## Project

**Development of an AI-powered chatbot for common maternity health problems**

This progress report summarizes the work completed across three months of thesis development. The project evolved from data collection and preprocessing into a working local RAG chatbot with model adaptation and evaluation.

## Month 1: Data Collection, Cleaning, and Corpus Construction

### Main goals

- Identify relevant Vietnamese maternity and health-information sources.
- Crawl source pages and store raw text, HTML, and metadata.
- Build the first preprocessing pipeline.
- Produce an initial chunk dataset for retrieval experiments.

### Work completed

1. **Source collection and crawling**
   - Collected Vietnamese maternity-related pages from multiple medical and parenting sources.
   - Saved source metadata such as URL, title, source name, and crawl timestamp.
   - Built a raw data folder containing HTML, text, and metadata files.

2. **Initial preprocessing**
   - Removed obvious boilerplate, navigation text, empty fragments, and duplicated page content.
   - Fixed Vietnamese encoding issues where possible.
   - Split cleaned text into chunk-level records.

3. **Manual data review**
   - Inspected noisy chunks that were removed.
   - Checked whether removed chunks still contained useful medical content.
   - Decided to keep useful medical information while removing advertising, unrelated content, and private personal details.

4. **RAG corpus refinement**
   - Created an intermediate chunk dataset with 3,280 chunks.
   - Performed additional final sweeps to create a stricter RAG corpus.
   - Final RAG corpus contains 2,077 cleaned chunks from 590 unique URLs and 583 source text files.

### Output artifacts

- Raw crawled source files.
- Intermediate RAG chunk dataset.
- Final RAG corpus for Qdrant indexing.
- Data-cleaning logic and preprocessing scripts.

### Issues found

- Many crawled pages contained advertisement blocks or generic introductions.
- Some chunks mixed useful health information with personal case details.
- A strict final sweep was needed to make the RAG corpus suitable for retrieval.

### Result of Month 1

By the end of Month 1, the project had a usable Vietnamese maternity corpus and a clear data pipeline from raw crawl to cleaned RAG chunks.

## Month 2: SFT Dataset Creation, LoRA Training Workflow, and GGUF Export

### Main goals

- Create supervised fine-tuning samples from useful corpus content.
- Remove unsuitable training data.
- Prepare a LoRA/QLoRA training workflow for Qwen2.5 7B.
- Export a local model artifact suitable for llama.cpp / llama-server.

### Work completed

1. **Training data creation**
   - Reviewed source chunks and converted useful medical information into instruction-style QA samples.
   - Avoided training directly on personal user cases.
   - Generalized private case information into broader medical guidance.
   - Removed irrelevant or unreliable samples.

2. **Final SFT split**
   - Produced 991 training samples.
   - Produced 125 validation/test samples.
   - Verified JSONL parsing consistency.

3. **Training notebook preparation**
   - Built and edited Kaggle/Unsloth training notebooks.
   - Updated notebook comments and logs into English.
   - Added DDP training script support for Kaggle T4x2.
   - Added validation dataset usage in the training workflow.

4. **GGUF export workflow**
   - Created notebook for converting the trained adapter/model workflow into GGUF format.
   - Adjusted the notebook for Kaggle dataset folders rather than ZIP uploads.
   - Added Hugging Face upload logic and token handling.

5. **Local model testing**
   - Downloaded and placed GGUF model into the local `models/` folder.
   - Tested local inference through llama.cpp / llama-server.
   - Adjusted decoding settings for more stable Vietnamese answers.

### Output artifacts

- Final SFT train and validation datasets.
- QLoRA training notebook.
- DDP training script.
- GGUF export notebook.
- Local GGUF model file.

### Issues found

- Small training data size required realistic expectations.
- Some notebook dependencies caused Kaggle compatibility warnings.
- WandB import conflicts appeared and were handled by disabling/removing WandB usage.
- GGUF export required careful handling of Kaggle folder paths.

### Result of Month 2

By the end of Month 2, the project had a complete model adaptation workflow, final SFT datasets, and a local GGUF model path for inference.

## Month 3: RAG Web App, Evaluation, Report, and Final Cleanup

### Main goals

- Build and connect the local web application.
- Index the RAG corpus into Qdrant.
- Add hybrid retrieval, BM25, and BGE reranking.
- Evaluate model quality.
- Prepare thesis report materials and project documentation.

### Work completed

1. **Qdrant indexing**
   - Created indexing script for the final RAG corpus.
   - Indexed 2,077 cleaned chunks into Qdrant.
   - Added payload metadata such as chunk ID, source name, title, URL, and source tier.

2. **Retrieval improvements**
   - Added dense retrieval through BGE-M3 embeddings.
   - Added BM25 lexical retrieval for exact-term matching.
   - Added hybrid score fusion.
   - Added BGE cross-encoder reranking.
   - Added query expansion for selected maternity topics.

3. **Web application**
   - Connected FastAPI backend with React/Vite frontend.
   - Added demo login, sessions, chat history, and SQLite persistence.
   - Connected backend to llama-server through an OpenAI-compatible endpoint.
   - Added RAG evidence display.
   - Adjusted prompts and answer formatting for longer, more coherent answers.

4. **Evaluation**
   - Built a model-quality evaluation notebook.
   - Compared base Qwen2.5 7B model and LoRA-adapted model on 125 validation samples.
   - Reported ROUGE, BLEU, token overlap, generation length, latency, and win/loss results.
   - Added charts for model-quality comparison and ROUGE-1 F1 win/loss.

5. **Thesis report editing**
   - Replaced old quick-evaluation content with the final 125-sample model-quality evaluation.
   - Added tables and figures.
   - Generalized confusing dataset/file names in the report.
   - Added explanations for figures and evaluation metrics.

6. **Project cleanup**
   - Organized notebooks, artifacts, screenshots, and documents.
   - Added `.gitignore`.
   - Added project structure documentation.
   - Removed source-level Python cache folders.

### Output artifacts

- Working local web app.
- Qdrant-indexed RAG corpus.
- Hybrid retrieval and reranking implementation.
- Model-quality evaluation notebook.
- Final evaluation figures.
- Updated thesis report text.
- README and project documentation.

### Issues found

- Some retrieved chunks still needed final cleaning before indexing.
- Short answers sometimes lacked continuity, so history handling and prompt settings were adjusted.
- Safety warnings could appear too often and required prompt/guard tuning.
- Some report tables and filenames needed simplification for readability.

### Result of Month 3

By the end of Month 3, the project became a complete thesis prototype with data, model adaptation, retrieval, evaluation, and a local web application.

## Final Status

| Component | Status |
|---|---|
| Raw data crawl | Completed |
| RAG corpus cleaning | Completed |
| Final RAG chunks | Completed: 2,077 chunks |
| SFT training data | Completed: 991 samples |
| Validation data | Completed: 125 samples |
| Qdrant indexing | Completed |
| Hybrid RAG retrieval | Implemented |
| BGE reranking | Implemented |
| LoRA/QLoRA workflow | Implemented |
| GGUF local inference | Implemented |
| Web application | Implemented |
| Model-quality evaluation | Completed |
| Thesis report materials | Updated |

## Remaining Future Work

- Expand the validation set with expert-reviewed examples.
- Build a stronger labeled retrieval benchmark for Recall@K and MRR@K.
- Add medical expert review for safety and correctness.
- Improve corpus updating so new medical information can be added safely.
- Optimize local inference speed and frontend user experience.
