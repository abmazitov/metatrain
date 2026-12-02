import hashlib
import os
import secrets
from pathlib import Path

from ._version import __version__  # noqa: F401


PACKAGE_ROOT = Path(__file__).parent.resolve()


def _default_random_seed() -> int:
    """Draw the default random seed used when the user does not set ``seed``.

    In a multi-task SLURM job, every rank imports metatrain separately, so a seed
    drawn with :py:mod:`secrets` would differ between ranks. This makes the ranks
    disagree on everything that depends on the seed (e.g. the random
    training/validation split), so they end up with different numbers of batches
    and the collective operations of distributed training desynchronize. In that
    case, the seed is derived from the SLURM job and step IDs instead, which are
    the same for all ranks of a job step.

    :return: The default random seed, in ``[0, 2**32)``.
    """
    job_id = os.environ.get("SLURM_JOB_ID")
    num_tasks = int(os.environ.get("SLURM_NTASKS", "1"))
    if job_id is not None and num_tasks > 1:
        key = (
            f"{job_id}.{os.environ.get('SLURM_STEP_ID', '')}."
            f"{os.environ.get('SLURM_RESTART_COUNT', '')}"
        )
        return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")
    return secrets.randbelow(2**32)


# A constant as "session" variable to set the random seed to a fixed value that do not
# change within the execution of the program.
RANDOM_SEED = _default_random_seed()
