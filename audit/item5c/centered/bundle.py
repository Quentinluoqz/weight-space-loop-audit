"""Bundle the centered condition for the existing vLLM environment; mount models/ beside run.py."""
import argparse
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ITEM5C = HERE.parent
ROOT = HERE.parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    target = parser.parse_args().archive
    sources = {f: HERE / f for f in ("run.py", "centered.npz", "calibration.json")}
    sources.update({f: ITEM5C / f for f in ("evaluate_400.py", "steering_plugin.py", "revised_gate.py", "validate.py")})
    sources.update({"wsp_colab.py": ROOT / "colab/wsp_colab.py",
                    "problems_test.jsonl": ROOT / "results/problems_test.jsonl",
                    "exp8_math/code/mathqa.py": ROOT / "lm_understand-logs/exp8_math/code/mathqa.py"})
    with tarfile.open(target, "w:gz") as archive:
        for name, path in sources.items():
            archive.add(path, arcname=name)


if __name__ == "__main__":
    main()
