# TopoNTK

## TopoNTK: A Neural Tangent Kernel Theory of Higher-Order Learning

The [reproducibility package](reproducibility/) contains the TopoNTK implementation, experiments, tests and aggregate results for the revised [preprint](https://arxiv.org/abs/2605.01110). See the [study README](reproducibility/README.md) for data preparation, dependencies and instructions for reproducing the results.

To run the demonstration and unit tests with NumPy and SciPy installed:

```sh
cd reproducibility
python demo.py
python -m unittest discover -v
```

## Original experiments

The scripts in the repository root reproduce the synthetic and DBLP experiments in the [original preprint](https://arxiv.org/abs/2605.01110v1), including triangle-count prediction, Hodge-component prediction and DBLP simplicial-closure prediction.

Copyright Sanjukta Krishnagopal. Please cite the paper if you use this code.
