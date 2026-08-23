# Fine-Tuned LLM Merging

## Overview

This project investigates whether independently fine-tuned language models can be combined through **model merging** instead of retraining a single model jointly from scratch.

Using a shared pretrained **DistilBERT** backbone, task-specific models are fine-tuned on multiple natural language understanding tasks and then merged using different parameter-space merging strategies.

The goal is to analyze how effectively model merging can combine specialized model knowledge while reducing the need for storing and training multiple separate models.

---

## Research Questions

This project explores:

* Can independently fine-tuned language models be merged into a single model that performs well across multiple tasks?
* How do different merging strategies compare?
* How does model merging perform compared with traditional multi-task fine-tuning?
* What factors contribute to successful or unsuccessful model merging?

---

## Experimental Setup

### Base Model

* **Pretrained Model:** DistilBERT (`distilbert-base-uncased`)
* **Frameworks:**

  * PyTorch
  * Hugging Face Transformers
  * Hugging Face Datasets
  * PEFT (Parameter-Efficient Fine-Tuning)

---

## Datasets

The experiments use benchmark datasets from the GLUE benchmark:

### SST-2

**Sentiment Classification**

* Task: Binary sentiment classification
* Input: Single sentence
* Labels:

  * Positive
  * Negative

### MRPC

**Paraphrase Identification**

* Task: Determine whether two sentences are semantically equivalent
* Input: Sentence pair
* Labels:

  * Equivalent
  * Not equivalent

### CoLA (Extension Experiment)

An additional three-task merging experiment is performed using:

* SST-2
* MRPC
* CoLA

This experiment studies whether merging remains effective when combining more than two task-specific models.

---

# Methodology

The overall pipeline consists of:

1. Loading and preprocessing datasets
2. Fine-tuning task-specific models
3. Creating merging baselines
4. Applying different merging techniques
5. Evaluating merged models against single-task and multi-task baselines

---

# Fine-Tuning Process

Two independent task-specific models are created:

```
                 DistilBERT
                     |
        -----------------------------
        |                           |
   Fine-tune SST-2             Fine-tune MRPC
        |                           |
   Model_A                    Model_B
```

Each model is initialized from the same pretrained checkpoint to ensure parameter alignment during merging.

---

# Model Merging Techniques

## 1. Weight Averaging

A simple parameter interpolation approach:

[
M = \alpha M_A + (1-\alpha)M_B
]

The method combines final fine-tuned model parameters using different interpolation weights.

---

## 2. Task Arithmetic

Task arithmetic merges task-specific parameter updates:

[
M = M_0 + \lambda \Delta_A + \mu \Delta_B
]

where:

* (M_0) is the original pretrained model
* (\Delta_A) and (\Delta_B) represent task-specific updates

This method aims to preserve task knowledge while reducing parameter interference.

---

## 3. LoRA-Based Merging

The project also investigates parameter-efficient merging using LoRA adapters.

Implemented approaches:

* Linear LoRA Adapter Merging
* TIES-style LoRA Adapter Merging

These methods merge task-specific low-rank adaptations instead of full model parameters.

---

# Baselines

Merged models are compared against:

### Single-Task Models

Models individually fine-tuned on:

* SST-2
* MRPC

### Multi-Task Fine-Tuning

A jointly trained model using multiple tasks simultaneously.

---

# Evaluation Metrics

Models are evaluated using:

* Accuracy
* Binary F1-score

Validation sets are used for selecting merging hyperparameters, while final performance is reported on held-out test sets.

---

# Key Results

## Two-Task Merging

The experiments show that model merging can recover a significant portion of multi-task performance.

The strongest merging approach was:

### Task Arithmetic

Performance:

* SST-2:

  * Accuracy: **92.79%**
  * F1-score: **93.27%**

* MRPC:

  * Accuracy: **80.81%**
  * F1-score: **86.29%**

Task arithmetic achieved the best overall performance among the tested merging strategies.

---

## Weight Averaging

Weight averaging provided a strong baseline but performed below task arithmetic.

Results:

* SST-2:

  * Accuracy: **89.42%**
  * F1-score: **89.97%**

* MRPC:

  * Accuracy: **77.97%**
  * F1-score: **84.38%**

---

## Multi-Task Baseline

Joint multi-task fine-tuning achieved the strongest overall performance when all task data was available.

Results:

* SST-2:

  * Accuracy: **94.73%**
  * F1-score: **95.26%**

* MRPC:

  * Accuracy: **82.38%**
  * F1-score: **87.10%**

This indicates that model merging is a practical alternative, but it does not completely replace supervised multi-task training.

---

# Three-Task Extension

The project also evaluates merging across:

* SST-2
* MRPC
* CoLA

Results show that:

* Three-way task arithmetic achieved the strongest merging performance.
* Three-way weight averaging remained competitive.
* LoRA merging showed more difficulty as the number of combined tasks increased.

---

# Analysis Performed

The project includes additional investigations:

* Parameter distance analysis
* Task interference analysis
* Qualitative error analysis
* Comparison between merging strategies
* Investigation of when merging succeeds or fails

---

# Repository Structure

```
Fine-Tuned-LLM-Merging/

│
├── Fine_Tuned_LLM_Model_Merging.ipynb
│
└── README.md
```

---

# How to Run

## Requirements

Install dependencies:

```bash
pip install transformers datasets evaluate accelerate peft torch
```

## Execution

The notebook can be executed using:

* Google Colab
* Jupyter Notebook
* Kaggle Notebook

A GPU environment is recommended for training experiments.

---

# Technologies Used

* Python
* PyTorch
* Hugging Face Transformers
* Hugging Face Datasets
* PEFT / LoRA
* Google Colab
* Jupyter Notebook

---

# Conclusion

This project demonstrates that fine-tuned language models can be effectively combined through parameter-space merging.

Among the tested approaches, **task arithmetic provides the best merging performance**, showing that combining task-specific updates is generally more effective than directly averaging final model weights.

The results highlight model merging as a promising approach for building efficient multi-task language systems while reducing storage and training requirements.
