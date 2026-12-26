"""Vulture whitelist: public API exercised by notebooks/tests, and pydantic framework hooks.

Hand-checked. Each entry marks a definition that is genuinely used outside the files vulture scans
(notebooks, tests, the pipeline entrypoints) or is required by a framework (pydantic-settings).
"""

sorted_neighbourhood_window  # unused variable (src/config.py:52)
model_config  # unused variable (src/config.py:91)
cls  # unused variable (src/config.py:116)
dotenv_settings  # unused variable (src/config.py:120)
file_secret_settings  # unused variable (src/config.py:121)
comparison_counts  # unused function (src/evaluation/comparison.py:194)
pair_completeness  # unused function (src/resolve/blocking.py:125)
reduction_ratio  # unused function (src/resolve/blocking.py:117)
load_records  # unused function (src/generate/corrupt.py:192)
sorted_neighbourhood_pairs  # unused function (src/resolve/blocking.py:101)
entity_count_summary  # unused function (src/evaluation/cluster_metrics.py:19)
_.settings_customise_sources  # unused method (src/config.py:114)
cluster_quality  # unused function (src/evaluation/cluster_metrics.py:42)
