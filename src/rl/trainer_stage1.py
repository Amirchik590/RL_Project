from __future__ import annotations

from src.rl.trainer_common import run_stage


def main() -> None:
    run_stage("stage1", use_stage1_objective=True)


if __name__ == "__main__":
    main()
