"""SliCK knowledge categorisation.

Splits a QA dataset by what a given base model already knows, following the
protocol of Gekhman et al., *Does Fine-Tuning LLMs on New Knowledge Encourage
Hallucinations?* (EMNLP 2024). See README.md in this directory.
"""

__all__ = ["SliCKCategorizer"]


def __getattr__(name):
    if name == "SliCKCategorizer":
        from .categorization import SliCKCategorizer
        return SliCKCategorizer
    raise AttributeError(name)
