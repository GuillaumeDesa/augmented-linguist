# XLM-RoBERTa Training Pipeline

A production-ready Python pipeline for training and evaluating multilingual text classification models using XLM-RoBERTa with comprehensive quality assessment.

## Overview

This project provides an end-to-end solution for training transformer-based text classification models on both annotated and unannotated datasets. It includes automatic device detection, memory optimization, and extensive quality testing and visualization tools.

## Features

- **Multilingual Support**: Built on XLM-RoBERTa for 100+ language support
- **Memory Efficient**: Optimized for GPU/CPU with automatic batch sizing
- **Quality Assessment**: Comprehensive testing with confusion matrices, precision analysis, and prediction distributions
- **Production Ready**: Object-oriented architecture with type hints and proper error handling
- **Easy to Use**: Simple main function with sensible defaults

## What It Does

1. **Data Loading**: Efficiently loads annotated and unannotated datasets from Excel files
2. **Model Training**: Fine-tunes XLM-RoBERTa on your labeled data with early stopping
3. **Batch Prediction**: Makes predictions on unannotated data with confidence scores
4. **Quality Testing**: Generates confusion matrices, precision plots, and prediction distributions
5. **Export Results**: Saves predictions to Excel and trained model to disk

## Quick Start

```bash
pip install -r requirements.txt
python train.py
```

Provide your data in Excel format:
- `cool.annotated.filtered.cleaned.xlsx` - Labeled data with columns: `occurrences`, `interpretation`
- `cool.unannotated.filtered.xlsx` - Unlabeled data with column: `match_context`

## Output

- `cool.unannotated.with_predictions.xlsx` - Predictions with confidence scores
- `final_model/` - Trained model and tokenizer
- Visualization plots (confusion matrix, precision by class, prediction distributions)

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.30+
- See `requirements.txt` for full list