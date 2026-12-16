"""Check optional local upstream files without downloading or importing their code."""

from pathlib import Path
import argparse
import hashlib
import json
import subprocess

BASE = Path(__file__).resolve().parent
SPECS = json.loads((BASE / "models.json").read_text(encoding="utf-8"))


def verify_file(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for part in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(part)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def verify(root, name, write):
    spec = SPECS[name]
    repo = root / "upstream" / name
    if not repo.is_dir():
        raise FileNotFoundError(f"Missing upstream checkout for {name}")
    if (repo / ".git").exists():
        commit = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        if commit != spec["commit"]:
            raise ValueError(f"Different commit for {name}")
        print(name, "Git HEAD matches")
    else:
        print(name, "source archive, Git revision unchecked")
    for relpath, digest in spec.get("bundled_weights", {}).items():
        verify_file(repo / relpath, digest)
    if "checkpoint" in spec:
        manifest = spec["checkpoint"]
        directory = root / "checkpoints" / name
        weight = directory / manifest["file"]
        if weight.stat().st_size != manifest["bytes"]:
            raise ValueError(f"Wrong size for {weight.name}")
        verify_file(weight, manifest["sha256"])
        if write:
            dest = directory / "manifest.json"
            if dest.exists() and json.loads(dest.read_text(encoding="utf-8")) != manifest:
                raise ValueError(f"Existing {name} manifest differs. Check it before replacing it.")
            if not dest.exists():
                dest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(name, "weights verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE / "src" / "conference_2026")
    parser.add_argument("--model", choices=sorted(SPECS), help="Check only this model.")
    parser.add_argument("--write-manifests", action="store_true",
                        help="Create missing local manifests for summarize_audit.py.")
    args = parser.parse_args()
    for name in ([args.model] if args.model else SPECS):
        verify(args.root, name, args.write_manifests)
