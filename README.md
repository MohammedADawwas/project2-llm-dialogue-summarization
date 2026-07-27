# Project 2: Large Language Models with AI
## Dialogue Summarization with Transformer-Based Models

**Student:** Mohammed Dawwas  
**Project:** Dialogue Summarization using Language Models  
**Business goal:** Help users catch up on long conversations faster by automatically generating concise summaries that preserve key decisions, dates, and action items.

---

## BLUF

Messaging platforms can create information overload when users miss long conversations. This project proposes a dialogue summarization system that can summarize group chats into short, useful summaries. The system is designed around the SAMSum dialogue summarization task and includes:

- A reproducible Jupyter Notebook.
- A local SAMSum-style sample dataset so the notebook can run without internet access.
- A baseline summarizer.
- An action-aware summarizer focused on decisions, dates, and action items.
- A BERT-based encoder-decoder implementation path for full fine-tuning in a GPU environment.
- A ChatGPT-style autoregressive prompt template for comparison.
- ROUGE-style evaluation metrics, visualizations, error analysis, limitations, and future work.

The main business value is reducing the time users spend catching up on missed messages while lowering the chance that they miss important decisions or tasks.

---

## Repository Structure

```text
project2_llm_dialogue_summarization/
├── Project_2_LLM_Dialogue_Summarization.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── samsum_style_sample.csv
├── figures/
│   ├── length_distribution.png
│   ├── model_comparison.png
│   ├── summary_length_error.png
│   └── system_workflow.png
├── outputs/
│   ├── evaluation_results.csv
│   ├── final_example_summaries.csv
│   └── error_analysis_examples.csv
├── model_artifacts/
│   ├── demo_summarizer_config.pkl
│   └── model_card.md
├── src/
│   └── summarizer.py
└── docs/
    └── project_report.md
```

---

## Business Problem

In workplace chats, customer support threads, and group conversations, users often return to long message histories and must spend time reading through every message. This can cause:

- Missed decisions.
- Missed deadlines.
- Lower user satisfaction.
- Reduced engagement with the platform.
- Extra time spent catching up on conversations.

A dialogue summarization feature can reduce this friction by giving users a short summary of the main topic, decisions, action items, and important dates.

---

## Dataset

The intended dataset is the **SAMSum Corpus**, a human-annotated dialogue dataset for abstractive summarization. The notebook is built to try loading the full SAMSum dataset through Hugging Face when internet access and the `datasets` package are available.

For reproducibility, the repository also includes a local SAMSum-style sample dataset in `data/samsum_style_sample.csv`. This allows the notebook to run end-to-end even when the full dataset is not available.

---

## Technical Approach

The project includes four main modeling components:

1. **Lead baseline**  
   Uses the first few turns of a conversation as a simple baseline summary.

2. **Action-aware summarizer**  
   Scores conversation turns based on words related to decisions, deadlines, actions, dates, and follow-up tasks.

3. **BERT-based encoder-decoder implementation path**  
   Provides code for a BERT2BERT summarization model using Hugging Face Transformers. The full fine-tuning path is designed for a GPU environment such as Google Colab.

4. **ChatGPT-style autoregressive prompt template**  
   Shows how an autoregressive language model could be prompted to summarize long conversations into a structured format.

---

## Evaluation

The notebook uses ROUGE-style F1 metrics:

- ROUGE-1 F1
- ROUGE-2 F1
- ROUGE-L F1

It also includes qualitative error analysis because ROUGE alone does not fully capture whether a summary is accurate, useful, or safe.

### Demo Results

In the included executable sample, the action-aware summarizer outperforms the lead baseline on the main ROUGE-style metrics:

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
|---|---:|---:|---:|
| Lead baseline | ~0.383 | ~0.176 | ~0.325 |
| Action-aware summarizer | ~0.447 | ~0.226 | ~0.378 |

These results are from the lightweight demo dataset. Full model results should be generated after fine-tuning the transformer model on the complete SAMSum dataset.

---

## Key Findings

The action-aware summarizer performs better than the baseline because important decisions and tasks often appear later in the conversation. A simple “first turns only” approach can miss the final decision, deadline, or assignment.

From a business perspective, this matters because users do not only need a short summary. They need the summary to preserve what was decided and what they need to do next.

---

## Error Analysis

The project includes error analysis focused on:

- Missing final decisions.
- Missing dates or deadlines.
- Missing action items.
- Summaries that are too vague.
- Generated content that may not be supported by the original conversation.

This is important because a model can have acceptable average metrics but still fail in ways that matter to users.

---

## Limitations

The included lightweight summarizer is not a full language model. It is used as a reproducible fallback and baseline comparison. The full BERT2BERT model requires additional compute and is best run in Google Colab or another GPU environment.

ROUGE scores are also limited because they measure word overlap, not full meaning. A production system should include human evaluation and hallucination checks.

---

## Future Work

If I had more time and resources, I would improve the project by:

1. Fine-tuning the full BERT2BERT model on the complete SAMSum dataset.
2. Comparing BERT2BERT with other summarization models such as BART, T5, and modern instruction-tuned LLMs.
3. Adding human evaluation for accuracy, usefulness, completeness, and readability.
4. Measuring hallucination risk by checking whether generated summaries include unsupported information.
5. Testing entity preservation for names, dates, tasks, and decisions.
6. Adding long-conversation chunking for large threads.
7. Building a simple deployment interface where users can generate summaries on demand.
8. Monitoring latency, user satisfaction, correction rate, and summary failure patterns after deployment.

The model should be used as a support tool, not as a replacement for human judgment. Users should always be able to open the original conversation and verify important details.

---

## How to Run

### Option 1: Run the lightweight version locally

```bash
pip install -r requirements.txt
jupyter notebook Project_2_LLM_Dialogue_Summarization.ipynb
```

The notebook will use the included local sample dataset if the full SAMSum dataset cannot be loaded.

### Option 2: Run full transformer training in Google Colab

1. Upload the repository files to Colab or clone the GitHub repository.
2. Install requirements:

```bash
pip install -r requirements.txt
```

3. Open the notebook.
4. Change:

```python
RUN_TRANSFORMER_TRAINING = False
```

to:

```python
RUN_TRANSFORMER_TRAINING = True
```

5. Run the notebook with GPU enabled.

---

## References

- SAMSum Corpus: A Human-annotated Dialogue Dataset for Abstractive Summarization: https://aclanthology.org/D19-5409/
- SAMSum dataset on Hugging Face: https://huggingface.co/datasets/knkarthick/samsum
- ROUGE: A Package for Automatic Evaluation of Summaries: https://aclanthology.org/W04-1013/
