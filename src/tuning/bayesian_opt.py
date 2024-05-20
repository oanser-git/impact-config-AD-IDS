"""Bayesian Optimization using Optuna TPESampler."""

import optuna
from optuna.samplers import TPESampler


def make_objective(
    inner_eval_fn,
    config_space: list,
    n_inner_folds: int = 4,
):
    """Build an Optuna objective that averages over inner CV folds.

    Parameters
    ----------
    inner_eval_fn : callable
        Function with signature ``inner_eval_fn(config: dict) -> float``.
        It should internally perform the inner CV and return the mean ROC-AUC.
    config_space : list of dict
        Hyperparameter definitions from model.yaml.
    n_inner_folds : int
        Number of inner folds (used only for logging/context).

    Returns
    -------
    objective : callable
        ``objective(trial: optuna.Trial) -> float``
    """
    def objective(trial: optuna.Trial) -> float:
        config = {}
        for hp in config_space:
            name = hp["name"]
            if hp["type"] == "integer":
                if hp.get("log_scale", False):
                    config[name] = trial.suggest_int(name, hp["low"], hp["high"], log=True)
                else:
                    config[name] = trial.suggest_int(name, hp["low"], hp["high"])
            elif hp["type"] == "real":
                if hp.get("log_scale", False):
                    config[name] = trial.suggest_float(name, hp["low"], hp["high"], log=True)
                else:
                    config[name] = trial.suggest_float(name, hp["low"], hp["high"])
            else:
                raise ValueError(f"Unknown HP type: {hp['type']}")

        mean_auc = inner_eval_fn(config)
        return mean_auc

    return objective


def run_bayesian_optimization(
    inner_eval_fn,
    config_space: list,
    n_trials: int = 200,
    n_startup_trials: int = 5,
    random_state: int = 42,
    direction: str = "maximize",
    study_name: str = "bo_study",
) -> dict:
    """Run Optuna BO and return the best configuration.

    Parameters
    ----------
    inner_eval_fn : callable
        See ``make_objective``.
    config_space : list of dict
        Hyperparameter search space.
    n_trials : int
        Total BO iterations (including startup trials).
    n_startup_trials : int
        Number of initial quasi-random trials before TPE takes over.
    random_state : int
        Seed for reproducibility.
    direction : str
        "maximize" because we maximize ROC-AUC.
    study_name : str
        Optuna study name.

    Returns
    -------
    best_config : dict
        Best hyperparameter setting found.
    """
    sampler = TPESampler(
        n_startup_trials=n_startup_trials,
        seed=random_state,
    )

    study = optuna.create_study(
        study_name=study_name,
        direction=direction,
        sampler=sampler,
    )

    objective = make_objective(inner_eval_fn, config_space)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_config = study.best_params
    return best_config
