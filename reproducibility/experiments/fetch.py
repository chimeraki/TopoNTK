"""Check provenance, download missing timestamped catalogs and extract numeric fields."""

from hashlib import sha256
from pathlib import Path
import argparse
import tarfile
from urllib.request import urlopen

CATALOGS = {
    "coauth-DBLP": (
        "15YpIK8vvzQJXyQC4bt-Sz951e4eb0rc_",
        "0cf134f8342690e76e5f54b634d851a5b5b498eb8f3b2a608d80e63353f38071",
    ),
    "congress-bills": (
        "1gH1uJMZpn_SCJSRbORPH4JRQeevLwTyO",
        "e5a43bcc2815f86c96e8f6e64802bdcb19adcfd630106aba91b282eb746049cf",
    ),
    "email-Enron": (
        "1tTVZkdpgRW47WWmsrdUCukHz0x2M6N77",
        "c5440bb84ce969d5f0ad7cdca7549457206b8fdad5e160e6d19db1452e4ba9ae",
    ),
    "email-Eu": (
        "1amLeVudLBDRglCXKlieg6HHE-vu81EVF",
        "cf6632dfffd64739ed252ea8c0fbf29bf450fd3119bf9ac7358477ec832f0e17",
    ),
    "contact-high-school": (
        "1VA2P62awVYgluOIh1W4NZQQgkQCBk-Eu",
        "b0ce4f74cf27544d0af85e645f6b823fab02e671b869785f6b6cf730a468b7fe",
    ),
    "contact-primary-school": (
        "1sBHSEIyvVKavAho524Ro4cKL66W6rn-t",
        "61586d1f66c00a55f084c072266ebb3bfc5de4cb30672ec535264d3bdf009e26",
    ),
    "tags-ask-ubuntu": (
        "1tb1ZJlXEJnlRkXpTuBZlOqqsFknWCkUV",
        "8e29b3ab11871c78f0df86f514304bafdb976a5e2e32ea6e64683c0303421a95",
    ),
    "tags-math-sx": (
        "1eDevpF6EZs19rLouNpiKGLIlFOLUfKKG",
        "1d57c2e7e4014396936fde21c6a222d8781b411a9bae504a2bebf4ed176cc90a",
    ),
    "threads-ask-ubuntu": (
        "1ppdJ7CvF_aJ9GLJmVWgKpNL55YVH8MYh",
        "5cc8caf81c330c25f8815be78208c4a313077226be2f68c170a05e7178779b1f",
    ),
    "threads-math-sx": (
        "1aoNCO5IfY14cIKyTir-qAZl78sgMixhA",
        "55d7adc2d78257e22eb51df11b58ffd4c1f8411bc46b328abf61502479da7414",
    ),
}


def fetch(root, d):
    uid, digest = CATALOGS[d]
    archive = root / (d + ".tar.gz")
    if not archive.exists():
        url = (
            "https://drive.usercontent.google.com/download?id="
            + uid
            + "&export=download&confirm=t"
        )
        with urlopen(url, timeout=180) as response:
            data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(
                "Unexpected download. Use the timestamped archive from https://www.cs.cornell.edu/~arb/data/"
                + d
                + "/"
            )
        archive.write_bytes(data)
    if sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Archive mismatch for {d}. No extraction performed.")
    with tarfile.open(archive) as tar:
        for key in ("nverts", "simplices", "times"):
            p = Path(d) / (d + "-" + key + ".txt")
            member = tar.getmember(p.as_posix())
            if not member.isfile():
                raise ValueError("Expected a regular numeric data file.")
            blob = tar.extractfile(member).read()
            target = root / p
            target.parent.mkdir(exist_ok=True)
            if target.exists() and target.read_bytes() != blob:
                raise FileExistsError(target)
            target.write_bytes(blob)
    print("Verified", d, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sources", nargs="+", default=list(CATALOGS), choices=list(CATALOGS)
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    for d in args.sources:
        fetch(args.data, d)
