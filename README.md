# Physics Domain Embedding Model Finetuning

This project provides a complete pipeline for fine-tuning a sentence-embedding model for a specialized domain (in this case, physics education) using hard-negative mining. The entire process is automated, from generating synthetic training data to evaluating the final model.

## Features

- **Automated QA Generation**: Uses a large language model (DeepSeek) to generate question-answer pairs from raw text chunks.
- **Hard Negative Mining**: Employs `sentence-transformers` to find hard negatives, creating high-quality training triplets.
- **Efficient Fine-tuning**: Utilizes Alibaba's SWIFT framework for efficient LoRA-based fine-tuning of Qwen3-Embedding models.
- **Comprehensive Evaluation**: Compares the performance of the baseline model, the original pre-trained model, and the fine-tuned model using standard information retrieval metrics.
- **Modular & Configurable**: The entire pipeline is orchestrated by a single `main.py` script and can be easily configured via `config.py`.

## Project Structure

```
embedding_finetune_project/
├── .env                  # Store your API keys here
├── main.py               # The main script to run the entire pipeline
├── config.py             # Central configuration for paths, models, and parameters
├── requirements.txt      # Project dependencies
├── README.md             # Project description and instructions
│
├── data/                 # Directory for all data files
│
└── src/                  # Source code for different pipeline stages
    ├── data_preparer.py
    ├── negative_miner.py
    ├── trainer.py
    └── evaluator.py
```

## Setup

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd embedding_finetune_project
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Set up environment variables:**
    Create a file named `.env` in the project root and add your API keys:
    ```
    DEEPSEEK_API_KEY="your_deepseek_api_key_here"
    DEEPSEEK_BASE_URL="[https://api.deepseek.com](https://api.deepseek.com)"
    ```

4.  **Prepare Initial Data:**
    Place your raw document data, a parquet file named `text_units.parquet`, inside the `data/` directory.

5.  **Configure Paths:**
    Open `config.py` and adjust the paths to your local models (e.g., `BASE_EMBEDDING_MODEL`, `TARGET_EMBEDDING_MODEL_PATH`) if they differ from the defaults.

## How to Run

Execute the main script from the project's root directory. It will run all the steps in sequence.

```bash
python main.py
```

The script is designed to be idempotent. If it finds that a step's output file already exists (e.g., `generated_qa_data.json`), it will skip that step and move to the next one. To re-run the entire pipeline from scratch, simply delete the contents of the `data/` (except your initial parquet file) and `output/` directories.