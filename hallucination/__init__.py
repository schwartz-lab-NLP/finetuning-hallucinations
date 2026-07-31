"""Fine-tuning and hallucination experiments on SliCK-categorised knowledge.

Reference implementation for *Why Fine-Tuning Encourages Hallucinations and
How to Fix It*.
"""

__all__ = ["SliCKHallucinationExperiment"]

__version__ = "1.0.0"


def __getattr__(name):
    # Imported lazily so that `import hallucination` stays cheap and does not
    # pull in torch/transformers unless an experiment is actually built.
    if name == "SliCKHallucinationExperiment":
        from .experiment.core import SliCKHallucinationExperiment
        return SliCKHallucinationExperiment
    raise AttributeError(name)
