"""Delete the downloaded Pegasus and BERT models from the Hugging Face cache to free disk space.

    python cleanup.py          # show what would be deleted, then ask
    python cleanup.py --yes    # delete without asking
"""
import argparse

from huggingface_hub import scan_cache_dir

from summarizers import BERT_NAME, PEGASUS_NAME

TARGETS = {PEGASUS_NAME, BERT_NAME}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yes", action="store_true", help="delete without asking")
    a = p.parse_args()

    cache = scan_cache_dir()
    repos = [r for r in cache.repos if r.repo_id in TARGETS]
    if not repos:
        print("Nothing to delete: the models are not in the cache.")
        return
    for r in repos:
        print(f"  {r.repo_id}: {r.size_on_disk_str}")
    if not a.yes and input("Delete these models? [y/N] ").strip().lower() != "y":
        print("Nothing deleted.")
        return
    hashes = [rev.commit_hash for r in repos for rev in r.revisions]
    strategy = cache.delete_revisions(*hashes)
    strategy.execute()
    print(f"Deleted. Freed {strategy.expected_freed_size_str}.")


if __name__ == "__main__":
    main()
