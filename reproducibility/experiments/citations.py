from pathlib import Path
import hashlib, numpy as np, pickle, codecs, urllib.request

prefix = "https://raw.githubusercontent.com/stefaniaebli/simplicial_neural_networks/094c0f00834a7b1daab6a0cb31be33b168fd38c1/data/s2_3_collaboration_complex/150250_"
checks = {
    "cochains": "d583d5ec7a151d819081d481394f46e345bb5a6d119650f339360605ca37f516",
    "percentage_30_known_values": "952bafc59b3c35cff118ed598b183d6d57eb0670f3f47f31b1916e571b3bd90d",
    "simplices": "0777e3bff7d5d2b9226ed5bb786db852006680354575eb5b30251ff9abb14121",
}


class Reader(pickle.Unpickler):
    def find_class(self, mod, name):
        return {
            ("numpy", "dtype"): np.dtype,
            ("numpy", "ndarray"): np.ndarray,
            ("__builtin__", "frozenset"): frozenset,
            ("_codecs", "encode"): codecs.encode,
            ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
        }[(mod, name)]


def fetch(name):
    Path("cache").mkdir(exist_ok=True)
    path = Path("cache") / ("collab_" + name + ".npy")
    if not path.exists():
        urllib.request.urlretrieve(prefix + name + ".npy", path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != checks[name]:
        raise ValueError("archive checksum mismatch")
    with path.open("rb") as f:
        assert np.lib.format.read_magic(f) == (1, 0)
        np.lib.format.read_array_header_1_0(f)
        return Reader(f).load()


if __name__ == "__main__":
    for k in checks:
        a = fetch(k)
        print(k, [len(d) for d in a], list(a[1].items())[:3])
    s = fetch("simplices")
    y = fetch("cochains")
    known = fetch("percentage_30_known_values")
    for i, d in enumerate(s):
        print(
            i,
            set(y[i]) == set(d),
            all(s[i][k] == v for k, v in known[i].items()),
            np.percentile(list(y[i].values()), [0, 25, 50, 75, 100]),
        )
