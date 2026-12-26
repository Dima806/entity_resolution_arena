"""Vulture whitelist: public API exercised by notebooks/tests/app, and pydantic framework hooks.

Hand-checked. Each entry marks a definition genuinely used outside the files vulture scans (notebooks,
tests, pipeline entrypoints) or required by a framework (pydantic-settings).
"""

sorted_neighbourhood_window  # unused variable (src/config.py:52)
model_config  # unused variable (src/config.py:91)
cls  # unused variable (src/config.py:116)
dotenv_settings  # unused variable (src/config.py:120)
file_secret_settings  # unused variable (src/config.py:121)
METHOD_COLORS  # unused variable (src/visualisation.py:29)
METHOD_LABELS  # unused variable (src/visualisation.py:35)
comparison_counts  # unused function (src/evaluation/comparison.py:224)
pair_completeness  # unused function (src/resolve/blocking.py:127)
reduction_ratio  # unused function (src/resolve/blocking.py:119)
save_fig  # unused function (src/visualisation.py:82)
sorted_neighbourhood_pairs  # unused function (src/resolve/blocking.py:102)
_.settings_customise_sources  # unused method (src/config.py:114)
cluster_quality  # unused function (src/evaluation/cluster_metrics.py:44)
entity_count_summary  # unused function (src/evaluation/cluster_metrics.py:19)
load_records  # unused function (src/generate/corrupt.py:212)
lines  # unused function (src/visualisation.py:171)
hist_overlay  # unused function (src/visualisation.py:189)
setup_style  # unused function (src/visualisation.py:45)
labelled_bars  # unused function (src/visualisation.py:91)
grouped_metric_bars  # unused function (src/visualisation.py:131)
