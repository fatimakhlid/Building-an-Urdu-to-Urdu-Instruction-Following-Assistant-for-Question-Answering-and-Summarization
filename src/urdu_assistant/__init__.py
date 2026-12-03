"""Shared code for the Group 12 Urdu-to-Urdu assistant.

Modules
-------
normalize   Urdu text normalisation and word tokenisation (protocols "v1" and "v2").
metrics     QA EM/F1 with strict/lenient abstention, ROUGE, CER/WER, output diagnostics.
stats       Bootstrap confidence intervals and paired significance tests.
baselines   Non-neural reference systems (always-abstain, Lead-k).
io_utils    JSONL reading/writing, hashing, frozen-set verification.
env         GPU / CUDA / BF16 detection for Colab runs.
"""

__version__ = "0.1.0"
