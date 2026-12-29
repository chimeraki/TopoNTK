"""A complete offline example. Run python demo.py from the kit directory."""

import numpy as np
import topontk as topo


def main():
    # Two teams share one pair. Only their combined count of ten is observed.
    C, edges = topo.from_triangles([(0, 1, 2), (0, 1, 3)])
    i = [edges.index((0, 1))]
    g = np.full(4, 2.0)
    update = topo.correct(C, i, [10.0], g)
    print("Query edges", [edges[j] for j in update.query])
    print("Prior", g, "Updated", update.prediction.round(6))
    print("Guaranteed SSE reduction within the model", round(update.squared_change, 6))
    assert np.allclose(update.prediction, 5.0)
    audit = topo.audit_change(C, i, [10.0], g, update.prediction)
    assert audit.identifiable and np.isclose(audit.estimate, 36.0)
    uncertain = g + np.array([1.0, -1.0, 1.0, -1.0])
    other = topo.audit_change(C, i, [10.0], g, uncertain)
    print("Gain known for an asymmetric update?", other.identifiable)
    assert not other.identifiable
    for a in range(11):
        # Verification only. These targets were never supplied to the model.
        truth = (C @ np.array([a, 10 - a]))[update.query]
        gap = np.sum((truth - g) ** 2) - np.sum((truth - update.prediction) ** 2)
        assert np.isclose(gap, 36.0)
    print("All eleven integer completions verified.")
    # This score can be differentiated w.r.t. model predictions on observed edges.
    mapping = topo.make_readout(C, i)
    loss, grad = mapping.loss_gradient([4.0], [10.0])
    print("Half of reducible query error", round(loss, 6), "Gradient", grad.round(6))


if __name__ == "__main__":
    main()
