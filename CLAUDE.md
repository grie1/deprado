# De Prado ML for Asset Managers

This project applies Marcos López de Prado's *Machine Learning for Asset Managers* (2022) methodology to the financial data pipeline in `../fetcher`.

## Key Files

- `deprado-data-prep-pipeline.md` — Research document mapping all book chapters to our data
- `snippets/` — Python code extracted from the book, organized by chapter

## Snippets Reference

All code snippets from the book are in `snippets/`, named by chapter and topic:

| File | Book Reference | What It Does |
|---|---|---|
| `ch2_s1_marcenko_pastur_pdf.py` | Snippet 2.1 (p.25) | Marcenko-Pastur PDF for random matrix eigenvalues |
| `ch2_s2_test_marcenko_pastur.py` | Snippet 2.2 (p.25) | PCA helper + KDE fitting, validates MP theorem |
| `ch2_s3_random_cov_with_signal.py` | Snippet 2.3 (p.27) | Generate random covariance matrix with embedded signal |
| `ch2_s4_fit_marcenko_pastur.py` | Snippet 2.4 (p.27) | Fit MP distribution to find σ² and λ+ cutoff |
| `ch2_s5_denoise_constant_residual.py` | Snippet 2.5 (p.29) | Denoise correlation matrix via constant residual eigenvalue |
| `ch2_s6_denoise_targeted_shrinkage.py` | Snippet 2.6 (p.30) | Denoise via targeted shrinkage (preferred method) |
| `ch3_s1_entropy_mutual_info.py` | Snippet 3.1 (p.43) | Entropy, mutual information, variation of information |
| `ch4_s1_base_clustering.py` | Snippet 4.1 (p.56) | Base k-means clustering with silhouette optimization |
| `ch4_s2_top_level_clustering_onc.py` | Snippet 4.2 (p.59) | ONC top-level clustering + test matrix generators |
| `ch5_s1_trend_scanning_labels.py` | Snippets 5.1-5.3 (p.69) | Trend-scanning labels via t-value of linear regression |
| `ch6_s1_test_data_generator.py` | Snippet 6.1 (p.77) | Generate informative/redundant/noise test features |
| `ch6_s2_mean_decrease_impurity.py` | Snippet 6.2 (p.79) | Ensemble MDI (Mean Decrease Impurity) |
| `ch6_s3_mean_decrease_accuracy.py` | Snippet 6.3 (p.82) | MDA (Mean Decrease Accuracy / permutation importance) |
| `ch6_s4_clustered_mdi.py` | Snippet 6.4 (p.86) | Clustered MDI (solves substitution effects) |
| `ch6_s5_clustered_mda.py` | Snippet 6.5 (p.87) | Clustered MDA |
| `ch6_s6_s7_s8_clustering_and_usage.py` | Snippets 6.6-6.8 (p.88) | End-to-end CFI pipeline example |
| `ch7_s1_block_diagonal_corr.py` | Snippets 7.1-7.2 (p.96) | Block-diagonal correlation matrices + condition numbers |
| `ch7_s3_s4_s5_s6_nco.py` | Snippets 7.3-7.6 (p.98) | NCO algorithm (clustering + intra/inter optimization) |
| `ch7_s7_s8_s9_nco_experiments.py` | Snippets 7.7-7.9 (p.101) | NCO vs Markowitz Monte Carlo experiments |
| `ch8_s1_s2_false_strategy_theorem.py` | Snippets 8.1-8.2 (p.110) | False Strategy theorem + Deflated Sharpe Ratio |

## Book PDF

The source PDF is at: `Machine Learning for Asset Managers -- Marcos M_ Lopez de Prado -- 2022.pdf`
