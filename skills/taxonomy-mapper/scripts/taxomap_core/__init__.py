"""taxomap_core: engine behind the taxonomy-mapper skill.

Maps free-text strings onto the concepts of a taxonomy with a staged pipeline:
alias/exact match -> dense retrieval (+ optional lexical fusion) -> optional
reranker -> optional LLM judge -> decision (matched / review / no_match).
"""

__version__ = "0.1.0"
