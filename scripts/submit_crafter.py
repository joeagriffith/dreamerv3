"""Submit DreamerV3 Crafter training to the on-prem Ray cluster."""

import argparse
import time

from ray.job_submission import JobSubmissionClient

RAY_DASHBOARD = "http://100.78.208.119:8265"

RUNTIME_ENV = {
    "working_dir": ".",
    "excludes": [
        ".git/",
        "*.pyc",
        "__pycache__/",
        "scores/",
        "*.egg-info/",
        ".mypy_cache/",
        ".ruff_cache/",
        ".venv/",
    ],
    "pip": [
        "jax[cuda12]==0.6.2",
        "crafter",
        "elements>=3.19.1",
        "granular>=0.20.3",
        "ninjax>=3.5.1",
        "portal>=3.5.0",
        "scope>=0.4.4",
        "numpy<2",
        "optax",
        "chex",
        "einops",
        "av",
        "colored_traceback",
        "tqdm",
        "jaxtyping",
        "ipdb",
        "wandb[media]",
    ],
    "env_vars": {
        "JAX_PLATFORMS": "gpu",
        "WANDB_API_KEY": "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",
        "WANDB_PROJECT": "DreamerV3",
        "WANDB_ENTITY": "joeagriffith-home",
    },
}


def submit(args):
    client = JobSubmissionClient(RAY_DASHBOARD)

    configs = "crafter"
    if args.debug:
        configs += " debug"
    entrypoint = (
        f"python dreamerv3/main.py"
        f" --configs {configs}"
        f" --logdir /tmp/dreamerv3_logdir/crafter/{{timestamp}}"
        f" --run.train_ratio {args.train_ratio}"
        f" --logger.outputs jsonl,scope,wandb"
    )
    if args.extra:
        entrypoint += f" {args.extra}"

    print(f"Submitting job to {RAY_DASHBOARD}")
    print(f"Entrypoint: {entrypoint}")

    submission_id = client.submit_job(
        entrypoint=entrypoint,
        runtime_env=RUNTIME_ENV,
        entrypoint_num_gpus=1,
        metadata={
            "project": "dreamerv3",
            "task": "crafter",
        },
    )
    print(f"Submitted: {submission_id}")
    print(f"Dashboard: {RAY_DASHBOARD}/#/jobs/{submission_id}")

    if args.follow:
        print("\n--- Following logs (Ctrl+C to detach) ---\n")
        try:
            while True:
                status = client.get_job_status(submission_id)
                logs = client.get_job_logs(submission_id)
                if logs:
                    print(logs, end="", flush=True)
                if status.is_terminal():
                    print(f"\nJob finished with status: {status}")
                    break
                time.sleep(5)
        except KeyboardInterrupt:
            print(f"\nDetached. Job {submission_id} is still running.")
            print(f"Re-attach: ray job logs --address {RAY_DASHBOARD} {submission_id} --follow")

    return submission_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Submit DreamerV3 Crafter training to Ray cluster")
    parser.add_argument("--train-ratio", type=int, default=512, help="Train ratio (default: 512, paper uses 512)")
    parser.add_argument("--debug", action="store_true", help="Use debug config (small model, CPU, fast iteration)")
    parser.add_argument("--follow", action="store_true", help="Follow job logs after submission")
    parser.add_argument("--extra", type=str, default="", help="Extra flags to pass to dreamerv3/main.py")
    args = parser.parse_args()
    submit(args)
