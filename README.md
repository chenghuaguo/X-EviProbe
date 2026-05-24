# X-EviProbe: Post-hoc Parameter-free Evidential Uncertainty Quantification for Frozen Graph Neural Networks

This repository contains the official implementation and experiments for the paper:

**X-EviProbe: Post-hoc Parameter-free Evidential Uncertainty Quantification for Frozen Graph Neural Networks**  
Chenghua Guo, Sihong Xie, Xi Zhang  
*ICML 2026*

This is an initial public release, and documentation, reproduction scripts, and code organization may be refined over time.

## Installation

This codebase is developed on top of the implementation of *Evidential Uncertainty Probes for Graph Neural Networks* by Yu et al. (AISTATS 2025), which is based on the Graph Energy-based Model (GEBM) implementation from *Energy-based Epistemic Uncertainty for Graph Neural Networks* by Fuchsgruber et al. (NeurIPS 2024).

Please follow the installation instructions in the original GEBM repository:

https://github.com/dfuchsgruber/graph-ebm/tree/main

## Running X-EviProbe

**Misclassification Detection:**

```bash
python main.py with seed=0 "cora_ml" xgepnevidence no_distribution_shift dissonance_evi_prop softmax_uncertainty data.num_splits=5 model.num_inits=5 logging.logger=memory logging.output_dir="runs_clean/xgepn"
```

**OOD Detection (Leave-Out-Classes):**

```bash
python main.py with seed=0 "cora_ml" xgepnevidence leave_out_classes data.distribution_shift.leave_out_classes_type="first" evidence_evi_prop data.num_splits=5 model.num_inits=5 logging.logger=memory logging.output_dir="runs_first/xgepn_loc"
```

Replace `"cora_ml"` with other dataset names (e.g., `"citeseer"`, `"pubmed"`, `"amazon_photo"`, `"amazon_computers"`, `"coauthor_cs"`, `"coauthor_physics"`) to run on different benchmarks.

## Supplementary Materials

- **`tsne_visualizations/`** — t-SNE visualizations of the frozen latent spaces, covering well-structured (CiteSeer), overlapping (PubMed), large-scale (OGBN-Arxiv), and severely distorted heterophilous (Chameleon, Actor, Squirrel) settings.

## Citation

If you use this repository or X-EviProbe, please cite our paper. The official BibTeX entry will be updated after the camera-ready version is available.

```bibtex
@misc{guo2026xeviprobe,
  title={X-EviProbe: Post-hoc Parameter-free Evidential Uncertainty Quantification for Frozen Graph Neural Networks},
  author={Guo, Chenghua and Xie, Sihong and Zhang, Xi},
  year={2026},
  note={Accepted at ICML 2026}
}
```

This codebase builds on the implementation of *Evidential Uncertainty Probes for Graph Neural Networks*. Please also cite:

```bibtex
@article{yu2025evidential,
  title={Evidential Uncertainty Probes for Graph Neural Networks},
  author={Yu, Linlin and Li, Kangshuo and Saha, Pritom Kumar and Lou, Yifei and Chen, Feng},
  journal={arXiv preprint arXiv:2503.08097},
  year={2025}
}
```

Please also cite the original GEBM implementation:

```bibtex
@article{fuchsgruber2024energy,
  title={Energy-based Epistemic Uncertainty for Graph Neural Networks},
  author={Fuchsgruber, Dominik and Wollschl{\"a}ger, Tom and G{\"u}nnemann, Stephan},
  journal={arXiv preprint arXiv:2406.04043},
  year={2024}
}
```
