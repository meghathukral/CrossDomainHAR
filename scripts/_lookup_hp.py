"""Tiny CLI: print a hyperparameter from cfg/hyperparameters.yaml.

Used by the bash pipeline scripts to look up the (source, target) HP cell
without parsing YAML in bash. Outputs a single value to stdout.

Usage:
    python scripts/_lookup_hp.py teacher mobiact learning_rate
    python scripts/_lookup_hp.py student mobiact hhar batch_size
    python scripts/_lookup_hp.py few_shot mobiact hhar weight_decay
"""
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    print("PyYAML is required (see environment.yml)", file=sys.stderr)
    sys.exit(1)


def main():
    if len(sys.argv) < 4:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    stage = sys.argv[1]
    repo = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load((repo / "cfg" / "hyperparameters.yaml").read_text())

    if stage == "teacher":
        source, key = sys.argv[2], sys.argv[3]
        try:
            val = cfg["teacher"][source][key]
        except KeyError:
            print(f"no teacher HP for source={source} key={key}", file=sys.stderr); sys.exit(3)
    elif stage in ("student", "few_shot"):
        source, target, key = sys.argv[2], sys.argv[3], sys.argv[4]
        try:
            val = cfg[stage][source][target][key]
        except KeyError:
            print(f"no {stage} HP for {source}->{target} key={key}", file=sys.stderr); sys.exit(3)
    else:
        print(f"unknown stage {stage}; expected teacher | student | few_shot", file=sys.stderr); sys.exit(2)

    print(val)


if __name__ == "__main__":
    main()
