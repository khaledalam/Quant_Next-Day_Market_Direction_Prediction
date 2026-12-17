"""End-to-end study: python -m src.pipeline [--refresh-data]

Steps: data -> labels/features -> walk-forward tuning on
2019-2022 -> one-time test on 2023-2024 -> backtest -> tables and figures.
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import backtest as bt
from src import config, plots
from src.data import clean_ohlcv, download_raw, validate_ohlcv
from src.evaluation import (
    bootstrap_ci,
    classification_metrics,
    permutation_importance_auc,
    sharpe_se_lo,
)
from src.features import FEATURE_GROUPS, FEATURE_NAMES, compute_features
from src.models import PROBABILISTIC, build_model, param_configs, predict_reference, predict_splits, tune
from src.splits import build_dataset, test_blocks, walk_forward_folds
from src.target import make_target

ALL_NAMES = config.MODEL_NAMES + config.REFERENCE_NAMES


def _metrics_table(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = {n: classification_metrics(p["target"], p["pred"], p["score"], n in PROBABILISTIC)
            for n, p in preds.items()}
    return pd.DataFrame(rows).T


def _sharpe(r):
    sd = r.std(ddof=1)
    return r.mean() / sd * np.sqrt(config.TRADING_DAYS) if sd > 0 else np.nan


def _log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def main(refresh_data: bool = False) -> None:
    config.TABLES.mkdir(parents=True, exist_ok=True)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    tables = config.TABLES

    # 1. Data --------------------------------------------------------------------------
    _log("Loading data")
    raw = download_raw(refresh=refresh_data)
    validation_report = validate_ohlcv(raw)
    prices, cleaning_log = clean_ohlcv(raw)
    prices.to_csv(config.DATA_PROCESSED / "prices_clean.csv")

    # 2. Labels and features -----------------------------------------------------------
    features = compute_features(prices)
    labels = make_target(prices["Close"])
    df = build_dataset(features, labels)
    df.to_csv(config.DATA_PROCESSED / "dataset.csv")
    dev = df[df.index < pd.Timestamp(config.TEST_START)]
    _log(f"Dataset: {len(df)} rows, {df.index[0].date()} to {df.index[-1].date()}; "
         f"ties in labels: {int(df['is_tie'].sum())}")

    # 3. Walk-forward tuning on the development period ------------------------------------
    folds = walk_forward_folds(df)
    best_params, tuning_logs, val_preds = {}, [], {}
    for name in config.MODEL_NAMES:
        _log(f"Tuning {name} ({len(param_configs(name))} configurations x {len(folds)} folds)")
        best_params[name], log = tune(name, df, folds)
        tuning_logs.append(log)
        val_preds[name] = predict_splits(name, best_params[name], df, folds)
        _log(f"  selected {best_params[name]}  mean AUC {log.loc[log.selected, 'mean_auc'].iloc[0]:.4f}")
    for name in config.REFERENCE_NAMES:
        val_preds[name] = predict_reference(name, df, folds)

    tuning_log = pd.concat(tuning_logs, ignore_index=True)
    tuning_log["params"] = tuning_log["params"].apply(json.dumps)
    tuning_log.to_csv(tables / "tuning_log.csv", index=False)
    n_trials = len(tuning_log)
    (tables / "selected_params.json").write_text(json.dumps(best_params, indent=2))

    val_metrics = _metrics_table(val_preds)
    val_metrics.to_csv(tables / "validation_metrics.csv")
    fold_auc = pd.DataFrame({n: {f: roc_auc_score(g["target"], g["score"]) if n != "always_up" else 0.5
                                 for f, g in p.groupby("split")} for n, p in val_preds.items()})
    fold_auc.to_csv(tables / "validation_auc_by_fold.csv")

    # 4. Feature importance (validation folds only) ------------------------------------
    _log("Permutation importance on validation folds")
    X, y = df[FEATURE_NAMES].to_numpy(), df["target"].to_numpy()
    importance = {}
    for name in config.MODEL_NAMES:
        per_fold = []
        for sp in folds:
            m = build_model(name, best_params[name]).fit(X[sp.train], y[sp.train])
            per_fold.append(permutation_importance_auc(m, X[sp.test], y[sp.test], FEATURE_NAMES))
        importance[name] = pd.concat(per_fold, axis=1).mean(axis=1)
    importance = pd.DataFrame(importance)
    importance.to_csv(tables / "permutation_importance.csv")
    group_of = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
    importance.groupby(group_of).sum().to_csv(tables / "permutation_importance_by_group.csv")

    lr = build_model("logistic_regression", best_params["logistic_regression"])
    lr.fit(dev[FEATURE_NAMES], dev["target"])
    pd.Series(lr.named_steps["model"].coef_[0], index=FEATURE_NAMES, name="std_coef") \
        .to_csv(tables / "logistic_coefficients_dev.csv")

    # 5. One-time test evaluation -------------------------------------------------------
    _log("Test period: quarterly refits with frozen hyperparameters")
    blocks = test_blocks(df)
    test_preds = {n: predict_splits(n, best_params[n], df, blocks) for n in config.MODEL_NAMES}
    for name in config.REFERENCE_NAMES:
        test_preds[name] = predict_reference(name, df, blocks)
    for name, p in test_preds.items():
        p.to_csv(tables / f"test_predictions_{name}.csv")
        val_preds[name].to_csv(tables / f"validation_predictions_{name}.csv")

    test_metrics = _metrics_table(test_preds)
    for name in config.MODEL_NAMES + ["persistence"]:
        p = test_preds[name]
        yt, st, pt = p["target"].to_numpy(), p["score"].to_numpy(), p["pred"].to_numpy()
        test_metrics.loc[name, ["auc_ci_low", "auc_ci_high"]] = bootstrap_ci(roc_auc_score, [yt, st])
        test_metrics.loc[name, ["acc_ci_low", "acc_ci_high"]] = bootstrap_ci(
            lambda a, b: float((a == b).mean()), [yt, pt])
    test_metrics.to_csv(tables / "test_metrics.csv")

    # 6. Backtests ------------------------------------------------------------------------
    _log("Backtests")
    cost = config.COST_BPS / 1e4
    strategies = {n: test_preds[n]["pred"].astype(float) for n in config.MODEL_NAMES}
    strategies["buy_and_hold"] = bt.buy_and_hold_positions(test_preds["always_up"].index)

    rows, curves = [], {}
    for execution in bt.EXECUTIONS:
        for name, pos in strategies.items():
            res = bt.run_backtest(pos, prices, cost, execution)
            perf = bt.performance_summary(res)
            r = res["net"].to_numpy()
            lo, hi = bootstrap_ci(_sharpe, [r])
            perf.update(strategy=name, execution=execution, sharpe_ci_low=lo, sharpe_ci_high=hi,
                        sharpe_se_lo=sharpe_se_lo(r))
            if name != "buy_and_hold":
                perf["break_even_cost_bps"] = bt.break_even_cost(pos, prices, execution) * 1e4
            rows.append(perf)
            if execution == "next_open":
                curves[name] = res["wealth"]
    backtest_table = pd.DataFrame(rows).set_index(["execution", "strategy"])
    backtest_table.to_csv(tables / "backtest_summary.csv")

    sens = {}
    for c_bps in config.COST_GRID_BPS:
        sens[c_bps] = {n: bt.performance_summary(bt.run_backtest(pos, prices, c_bps / 1e4))["annualized_return"]
                       for n, pos in strategies.items()}
    cost_table = pd.DataFrame(sens).T
    cost_table.index.name = "cost_bps"
    cost_table.to_csv(tables / "cost_sensitivity_annualized_return.csv")

    # Validation-period backtest (diagnostic only; never used for selection)
    val_rows = []
    for name in config.MODEL_NAMES:
        res = bt.run_backtest(val_preds[name]["pred"].astype(float), prices, cost)
        val_rows.append({"strategy": name, **bt.performance_summary(res)})
    res = bt.run_backtest(bt.buy_and_hold_positions(val_preds["always_up"].index), prices, cost)
    val_rows.append({"strategy": "buy_and_hold", **bt.performance_summary(res)})
    pd.DataFrame(val_rows).set_index("strategy").to_csv(tables / "validation_backtest_diagnostic.csv")

    # 7. Robustness: by year and by volatility regime -----------------------------------
    vol_median = float(dev["vol_20"].median())
    regime_rows = []
    for name in config.MODEL_NAMES + ["always_up"]:
        for period, preds in (("validation", val_preds[name]), ("test", test_preds[name])):
            p = preds.join(df[["vol_20"]])
            groups = {**{str(y): g for y, g in p.groupby(p.index.year)},
                      "low_vol": p[p["vol_20"] <= vol_median], "high_vol": p[p["vol_20"] > vol_median]}
            for label, g in groups.items():
                auc = roc_auc_score(g["target"], g["score"]) if name != "always_up" else 0.5
                regime_rows.append({"model": name, "period": period, "subset": label, "n": len(g),
                                    "base_rate": g["target"].mean(),
                                    "accuracy": (g["pred"] == g["target"]).mean(), "roc_auc": auc})
    pd.DataFrame(regime_rows).to_csv(tables / "robustness_by_year_and_regime.csv", index=False)

    # 8. Figures --------------------------------------------------------------------------
    _log("Figures")
    models_only = {n: test_preds[n] for n in config.MODEL_NAMES}
    plots.plot_roc(models_only, "ROC curves, test period 2023-2024", "roc_test.png")
    plots.plot_roc({n: val_preds[n] for n in config.MODEL_NAMES},
                   "ROC curves, validation folds 2019-2022", "roc_validation.png")
    plots.plot_confusion(models_only, "Confusion matrices, test period", "confusion_test.png")
    plots.plot_equity(curves, f"Test period, next-open execution, {config.COST_BPS} bps one-way",
                      "equity_test.png")
    plots.plot_rolling_accuracy(models_only, 63, "rolling_accuracy_test.png")
    plots.plot_feature_importance(importance, "feature_importance.png")
    plots.plot_cost_sensitivity(cost_table, "cost_sensitivity.png")

    # 9. Run metadata ---------------------------------------------------------------------
    import sklearn
    import xgboost
    meta = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "packages": {"numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
        "raw_data": json.loads(config.RAW_METADATA.read_text()),
        "data_validation": validation_report,
        "cleaning": cleaning_log,
        "dataset_rows": len(df),
        "label_ties": int(df["is_tie"].sum()),
        "development_rows": len(dev),
        "test_rows": int(sum(len(b.test) for b in blocks)),
        "configurations_tried": n_trials,
        "selected_params": best_params,
        "vol_20_regime_threshold": vol_median,
        "cost_bps": config.COST_BPS,
    }
    (tables / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    # 10. Console summary -------------------------------------------------------------------
    pd.set_option("display.width", 160)
    cols = ["n", "base_rate", "accuracy", "acc_ci_low", "acc_ci_high", "roc_auc", "auc_ci_low",
            "auc_ci_high", "binomial_p_vs_base_rate"]
    print("\nTEST classification metrics (2023-2024)")
    print(test_metrics[cols].astype(float).round(4).to_string())
    print("\nTEST backtest (5 bps one-way)")
    print(backtest_table[["annualized_return", "sharpe", "sharpe_ci_low", "sharpe_ci_high", "max_drawdown",
                          "exposure", "trades", "break_even_cost_bps"]].astype(float).round(4).to_string())
    _log("Done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-data", action="store_true", help="re-download from Yahoo Finance")
    main(refresh_data=parser.parse_args().refresh_data)
