"""Downloads the real IAMCOOL-AD dataset from Hugging Face into the nested
layout data_loader.py expects directly, no conversion step.

    python examples/download_dataset.py --out data
    # -> data/IAMCOOL-AD/{train,val,test}/{data,label}/<store_id>/<unit_id>/...
    python run.py --is_training 1 --model ExampleAutoencoder \
        --root_path data --data IAMCOOL-AD --variable_context
"""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "lavis-nlp/IAMCOOL-AD"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--out", default="data", help="Parent directory to download into.")
    args = parser.parse_args()

    local_dir = Path(args.out) / "IAMCOOL-AD"
    snapshot_download(repo_id=REPO_ID, repo_type="dataset", local_dir=str(local_dir))
    print(f"Downloaded {REPO_ID} to {local_dir}")


if __name__ == "__main__":
    main()
