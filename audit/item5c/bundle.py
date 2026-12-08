"""Package the remote entry point, fixed inputs and original grader for colab upload."""
import argparse
import tarfile
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    target=parser.parse_args().archive
    here=Path(__file__).resolve().parent
    root=here.parents[1]
    repo=root
    sources = {f:here/f for f in ["run_a100.py","evaluate_400.py","validate.py","revised_gate.py","steering_plugin.py","prefixes.json","bias.npz"]}
    sources.update({"wsp_colab.py":repo/"colab/wsp_colab.py", "problems_test.jsonl":repo/"results/problems_test.jsonl",
                    "exp8_math/code/mathqa.py":root/"lm_understand-logs/exp8_math/code/mathqa.py"})
    with tarfile.open(target,"w:gz") as archive:
        for name,source in sources.items():
            archive.add(source, arcname="item5c/"+name)
if __name__=="__main__":
    main()
