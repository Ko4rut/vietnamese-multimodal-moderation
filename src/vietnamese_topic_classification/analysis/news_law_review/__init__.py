"""LLM-assisted review of the Bronze ``News`` articles that sit next to ``Law_and_Government``.

The package asks a local LLM to *propose* a label for each article of one KMeans cluster,
checks the proposals against two gates (a control set and a human spot check) and only then
writes a decision file. Nothing here writes into the Data Lake and nothing runs a model unless
the ``transformers`` backend is explicitly loaded. See ``docs/NEWS_LAW_REVIEW.md``.

Importing the package is cheap: the core modules use only the standard library and PyYAML.
"""
