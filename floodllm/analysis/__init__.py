"""Analysis entry points for the floodllm paper workflow."""

ANALYSIS_REGISTRY = {
    "sc_check": "floodllm.analysis.sc_check:main",
    "fidelity": "floodllm.analysis.fidelity:main",
    "invariance": "floodllm.analysis.invariance:main",
    "determinism": "floodllm.analysis.determinism:main",
    "attributes": "floodllm.analysis.attributes:main",
}

__all__ = ["ANALYSIS_REGISTRY"]
