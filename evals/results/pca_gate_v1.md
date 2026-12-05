# Spatial Renderer 3D PCA layout gate (`media-index#2`)

Leave-one-out 5-NN label agreement in the renderer's 3D PCA (rows L2-normalized, fitted on the whole set). OmniEVIE alone passes a set when its best variant is within 0.02 of WeMM-Embedding-4B. 95% CIs are paired bootstrap (10,000 resamples of items) of the difference to WeMM.

| Variant | imagenette-val (n=500, 10 labels) | imagenette-test (n=500, 10 labels) | msrvtt (n=300, 20 labels) | mixed (n=700, 24 labels) |
|---|---:|---:|---:|---:|
| `omnievie_64d_mu_avg` | 0.906 (+0.008 [-0.024, +0.040]) | 0.884 (-0.082 [-0.112, -0.052]) | 0.263 (+0.050 [-0.007, +0.110]) | 0.606 (-0.010 [-0.039, +0.017]) |
| `omnievie_mean_2048d` | 0.874 (-0.024 [-0.058, +0.010]) | 0.886 (-0.080 [-0.108, -0.052]) | 0.287 (+0.073 [+0.020, +0.130]) | 0.630 (+0.014 [-0.009, +0.036]) |
| `omnievie_muvera_fde` | 0.872 (-0.026 [-0.060, +0.010]) | 0.890 (-0.076 [-0.104, -0.048]) | 0.237 (+0.023 [-0.030, +0.077]) | 0.633 (+0.017 [-0.007, +0.040]) |
| `wemm-4b` | 0.898 | 0.966 | 0.213 | 0.616 |
| `qwen3-vl-2b` | 0.944 (+0.046 [+0.018, +0.076]) | 0.964 (-0.002 [-0.020, +0.016]) | 0.260 (+0.047 [-0.013, +0.107]) | 0.613 (-0.003 [-0.024, +0.019]) |
| `ovis-omni-3b` | 0.284 (-0.614 [-0.660, -0.568]) | 0.376 (-0.590 [-0.634, -0.546]) | 0.237 (+0.023 [-0.033, +0.080]) | 0.530 (-0.086 [-0.113, -0.059]) |

| Set | Best OmniEVIE variant | Passes |
|---|---|---|
| imagenette-val | `omnievie_64d_mu_avg` | yes |
| imagenette-test | `omnievie_muvera_fde` | no |
| msrvtt | `omnievie_mean_2048d` | yes |
| mixed | `omnievie_muvera_fde` | yes |

**Decision: `hybrid_omnievie_plus_single_vector`**
