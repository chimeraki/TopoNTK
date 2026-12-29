# TopoNTK
## A Neural Tangent Kernel Theory of Higher-Order Learning

This supplement contains a standalone NumPy/SciPy library, two layers of numerical checks, the experiments and anonymized aggregate results. Work from the extracted directory. The library and the checks of the reported results run offline. No example requires an account or a hosted model.

## Try it in under a minute

With NumPy and SciPy installed, run

    python demo.py
    python -m unittest discover -v
    python check_spectrum.py

The spectral check evaluates both unit-step and non-unit-step recurrences on 1,004 training sets in signed and unsigned examples. It also checks the tetrahedron example and the expression for the change in squared error.

For the aggregate checks, also install pandas. The experiments used Python 3.12. The exact study packages are in requirements.txt. PyTorch is needed only for the message-passing comparison.

    python -m pip install -r requirements.txt
    python verify.py
    python reproduce.py figures

The last two commands check the headline numbers and rebuild the two plots and the three appendix table bodies from the included split-level records. The geometry and controller experiments contain only random synthetic draws. No raw participant data, identifiers or edge-level reconstructions are bundled.

## Test whether training transfers to unobserved edges

The following example computes the predicted reduction in squared error from zero, using only the observed labels and the triangle incidence. Both models have the same edges. The final column fills the center.

    from experiments.annulus import ring
    from topontk import first_gain
    C, mask, y = ring(1)
    print(first_gain(C[:, :-1], mask, y[mask]))  # 0.28
    print(first_gain(C, mask, y[mask]))          # zero up to rounding

The identity assumes the target belongs to the column space of the model, a normalized limiting kernel and a step strictly between zero and two. A near-zero answer can be affected by rounding. This does not guarantee a finite network will reduce its error in every run.

Run python experiments/annulus.py for the common-target experiments and the 32 learning curves before and after filling. The controlled stage includes these checks. After preparing the network cache, run python experiments/fill.py for the comparison with triangle completion and the summed loss. Run python experiments/new_groups.py for the separately tuned comparison on counts including new groups. Both are included in the comparisons stage. The new CSVs contain anonymous trial or split summaries. The sum objective uses the same starting weights, scaling and line search as the two main objectives.

## Correct an existing prediction

    import topontk as topo
    C, edges = topo.from_triangles([(0, 1, 2), (0, 1, 3)])
    observed = [edges.index((0, 1))]
    result = topo.correct(C, observed, labels=[10.], prior=[2., 2., 2., 2.])
    print(result.query, result.prediction, result.squared_change)

The shared pair has count 10. The four missing counts remain ambiguous. Updating all predictions to 5 saves exactly 36 units of squared error for every allowed split of the ten events.

C has one row per edge and one column per possible group. Columns can also be other signal generators. Use signed=True for oriented boundaries. The labels are observed entries only, in the order of the supplied indices. Supply prior in increasing order on the complementary edges. A boolean mask also works. The change and prediction use the same query order. A large operator should be a SciPy sparse matrix.

The guarantee requires the true full signal to lie in the column space of C. Set nonnegative=True only when both the incidence matrix and the latent contributions are nonnegative. This option removes columns touching an observed zero. It does not impose a general positivity constraint on the fitted coefficients. Aggregate improvement does not imply improvement for each pair.

Inconsistent observations cause the exact solve to fail. Passing the residual check is necessary and cannot establish that hidden data obey the model. Under model discrepancy, use damping in (0,1] and call result.lower_gain(epsilon) only if you have a defensible upper bound epsilon on the distance to the working span. At damping=1 the prior is unchanged. The gain_interval method additionally uses a bound on the norm of the latent coefficients and includes the measured dual residual. These diagnostics are computed in floating point. They do not certify rounding error.

For a large or densely overlapping incidence structure, try solver="minres" to limit factorization memory. The direct solver is useful on sparse complexes with low fill. The SVD reference is intended for small matrices. Tolerance, rank decisions and scaling matter for nearly dependent columns.

## Diagnose a proposal and train a model

- audit_change(C, observed, labels, prior, proposal) checks whether the error difference for an arbitrary update is determined by the observations. If the model is compatible but a change is ambiguous, the returned coefficient witness can produce conflicting completions. Always check identifiable before interpreting estimate.
- make_readout(C, observed) factors a small model. Its predict method lifts a candidate's measured outputs and preserves the prior's hidden component. Its loss_gradient method returns half the variable squared error and a gradient on the measured outputs. The prior must be held fixed across models being compared. Its safeguard method returns the nearest prediction to a given proposal that cannot harm the prior under the exact linear model.
- SparseReadout and SparseProjector reuse sparse factorizations. See experiments/real_training.py for an end-to-end parameter update on both layers.
- readout(C, flat=True), tangent(V) and audit(C, observed, K) expose the normalized network, its kernel and an explicit target witnessing the largest one-step increase. These use small dense matrices. network_step computes an actual nonlinear update for comparison.

To import the package from elsewhere in an environment with the dependencies, install from this directory with python -m pip install .

## Real-data replay

The small replay with --fetch obtains one public numeric catalog, checks its SHA-256 digest, rebuilds the Enron design, and compares a fresh tree and a paired neural trajectory to the bundled records. It writes only data, cache and local_check subdirectories.

    python reproduce.py small --fetch

To use an existing extracted catalog, omit --fetch and pass --data followed by the directory containing the ten catalog directories. The full stages below replace result files in evidence, so run them in a working copy. A complete CPU run takes substantially longer than the offline checks and reads large files. Allow several GB of free memory. Wall times depend on sparse fill, processor and linear algebra libraries. The one-thread settings are part of the protocol.

    python reproduce.py all --fetch

Stages can also be invoked separately.

    python reproduce.py controlled
    python reproduce.py teams --fetch
    python reproduce.py comparisons --fetch
    python reproduce.py citations
    python reproduce.py timing --fetch
    python reproduce.py figures

The controlled stage regenerates the paired geometry tests, fixed-task trials, finite trajectories, dimension sweep and additional width checks. Teams rebuilds the primary 300 masks, alternative priors and open-roster stress tests. Comparisons rebuilds the paired nonlinear experiment, the one-step spectral calculation, five tuned kernels and two message-passing priors. The citations stage retrieves the pinned release only if missing. Its three checksums are verified before reading any NumPy objects, using a restricted reader. Do not substitute untrusted object arrays. The timing stage includes direct and iterative solvers with the same target and an explicit time-to-tolerance stopping rule.

## Data sources

For the Cornell higher-order network data, the catalog pages have the form https://www.cs.cornell.edu/~arb/data/coauth-DBLP/ with the final directory replaced by the relevant identifier in experiments/fetch.py. If a download is unavailable, place the timestamped archive, named with the catalog identifier followed by .tar.gz, in the data directory and rerun with --fetch. The script checks every digest and extracts only times, nverts and simplices. Follow the provider's terms and citation requests. The collaboration data of Ebli, Defferrard and Spreemann are taken from the public simplicial_neural_networks release at revision 094c0f00834a7b1daab6a0cb31be33b168fd38c1. No user identity or private access is required.

## Reading the results

All primary paired SSEs are sums on the same query rows. Aggregate within a source by summing over the five masks before forming a ratio. A zero-energy target has no relative error. Masks reuse the same source and are not independent datasets. The neural step counts use an absolute threshold of 1e-7. The design notes in evidence distinguish the original local plan from exploratory comparisons. The exact-span results quantify the size of the improvement under a known model. When new teams contribute, this guarantee can fail. Predicting future links is a different task.


## One-step spectral comparison

The paper compares a unit gradient step of the normalized kernel with either the ordinary or weighted loss, then separately studies finite networks with backtracking. The two unit-step predictions in evidence/spectrum.csv use the initial boosted-tree estimate and the measured counts. The column mean_h gives the mean fraction of observed energy weighted by the initial squared error on unobserved edges in each partially observed direction. The columns ordinary and weighted give the corresponding fractions of reducible squared error remaining. The script verify.py checks these results and compares ordinary with a separate implementation of kernel descent.

This calculation was performed after the neural experiments. It was not used to select the splits or objectives. It is part of the comparisons stage. To run just this calculation after preparing the five datasets, use

    python experiments/spectrum.py
