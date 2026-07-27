# Model Card: Dialogue Summarization Demo Pipeline

## Model Type
This repository contains a lightweight action-aware extractive summarizer as a reproducible fallback, plus code for a BERT-based encoder-decoder summarization model using Hugging Face Transformers.

## Intended Use
The system is intended to summarize long group conversations into short summaries that highlight key decisions, dates, and action items. It is a support tool for users, not a replacement for human review.

## Limitations
The fallback summarizer is not a true language model and may miss context, names, or implied meaning. The BERT2BERT model requires GPU compute and additional training time for stronger results.

## Monitoring
Future deployment should monitor summary accuracy, hallucinations, latency, user satisfaction, and whether key entities such as people, dates, and action items are preserved.