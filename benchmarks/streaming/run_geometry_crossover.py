"""A stump where feature distance and shared leaves retrieve disjoint rows."""

import numpy as np

from residual_memory_adapter.core import _exact_topk_candidates


def run():
    # Query +0.01, stump split at zero. Close rows are just across the split;
    # distant rows share the query leaf. Coordinates are in retrieval space.
    ref = np.r_[np.linspace(-0.20, -0.01, 16), np.linspace(1, 2, 16)][:, None]
    leaves = (ref > 0).astype(np.int32)
    embeddings = np.eye(2, dtype=np.float32)[leaves[:, 0]]
    query_leaf = np.array([[1]])
    query = np.array([[0.01]])
    embedding = np.array([[0, 1]], dtype=np.float32)

    def retrieve(k_tree, k_cont):
        ids, _, _ = _exact_topk_candidates(
            query, ref, embedding, embeddings, query_leaf, leaves,
            k_tree=k_tree, k_cont=k_cont,
        )
        return ids[0]

    raw = retrieve(0, 16)
    rng = np.random.default_rng(14)
    noise = rng.choice([-4.0, 4.0], size=(20000, len(ref)))
    print("regime n tree-MSE(expected,observed) raw-MSE(expected,observed)")
    for name, aligned in [("leaf", ref[:, 0] > 0), ("distance", ref[:, 0] < 0)]:
        residual = np.where(aligned, 1, -1)
        for n in (2, 4, 8):
            row = []
            for ids in (retrieve(n, 0), raw):
                contamination = np.mean(~aligned[ids])
                expected = 4 * contamination**2 + 16 / len(ids)
                observed = np.mean(((noise[:, ids] + residual[ids]).mean(axis=1) - 1)**2)
                row.extend([round(expected, 3), round(observed, 3)])
            print(name, n, *row)


def correlated_neighbors():
    # Each row is one independent neighborhood. Within a row, labels
    # share one disturbance and have independent idiosyncratic noise.
    rng = np.random.default_rng(21)
    shared = rng.standard_normal((20000, 1))
    individual = rng.standard_normal((20000, 25))
    for rho in (0, 0.2):
        noise = 10 * (np.sqrt(rho) * shared + np.sqrt(1 - rho) * individual)
        risk = np.mean(noise.mean(axis=1)**2)
        expected = 100 * (rho + (1-rho)/25)
        print(f"rho={rho}: predicted variance {expected:.2f}, observed {risk:.2f}")


if __name__ == "__main__":
    run()
    correlated_neighbors()
