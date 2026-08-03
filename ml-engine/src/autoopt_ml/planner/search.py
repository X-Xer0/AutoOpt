from typing import Any

try:
    import optuna
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False


def run_optuna_search(
    objective_fn: callable,
    directions: list[str],
    n_trials: int = 10,
    timeout_seconds: int = 600,
    seed: int = 42,
) -> Any | None:
    if not HAS_OPTUNA:
        return None

    study = optuna.create_study(
        directions=directions,
        sampler=optuna.samplers.NSGAIISampler(seed=seed),
    )

    study.optimize(objective_fn, n_trials=n_trials, timeout=timeout_seconds)

    if len(study.trials) == 0:
        return None

    pareto_trials = study.best_trials
    results = []
    for trial in pareto_trials:
        results.append({
            "params": trial.params,
            "values": trial.values,
            "number": trial.number,
        })

    return {
        "pareto_front": results,
        "n_trials": len(study.trials),
        "n_completed": len(study.trials),
    }
