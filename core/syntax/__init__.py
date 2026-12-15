"""Structured models of text formats that are not ordinary source code:
XLA HLO (hlo), Lean 4 (lean) and WebAssembly text (wat). The fusion
strategies, the pre-analysis and the adapters all read and write these
formats through them, so they agree on how a file is cut."""
