"""Run the Max-Cut chain-strength study on Advantage system 6.

Run from the repository root with the project environment activated:
  python scripts/max_cut_chain_strength_advantage6.py

The study resumes Library_10028 and adds missing instances without overwriting
existing results. Copy the library, solutions, and embedding cache to the VM
to continue the existing study.
"""

import os

import scripts.max_cut_chain_strength_study as study

if __name__ == "__main__":
    study.LIBRARY_NUMBER = 10028
    study.SIZES = [50, 80, 110, 140, 160]
    study.NUM_INSTANCES_PER_SIZE = 10
    study.SAMPLER_NAME = "Advantage_system6"
    study.EMBEDDING_CACHE_DIR = os.path.join(
        "qubo_library", "data", "embedding_cache", "max_cut_study_advantage6"
    )
    study.main()
