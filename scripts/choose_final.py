"""Pick the final LightGBM variant on validation WAPE (days 1-30) and record the decision.

Usage: python scripts/choose_final.py
Reads the model cards models/<variant>.json written by scripts/train_lgbm.py and
writes models/final_choice.json. Only validation numbers are used: run this before
scripts/evaluate_test.py, and do not change the choice after seeing test results.
"""
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
CANDIDATES = ["lgbm_raw", "lgbm_raw_lr0.1", "lgbm_ratio"]
RULE = "lowest validation WAPE over days 1-30 (9 weekly origins, 2017-06-30 .. 2017-08-25)"


def main() -> None:
    cards = {name: json.loads((MODELS / f"{name}.json").read_text(encoding="utf-8")) for name in CANDIDATES}

    rows = []
    for name, card in cards.items():
        es = card["early_stopping"]
        # Early stopping triggered iff best + patience fits under the cap (same rule as train_lgbm.py).
        triggered = card["best_iteration"] + es["rounds"] <= es["max_rounds"]
        rows.append({
            "variant": name,
            "target_mode": card["target_mode"],
            "learning_rate": card["params"]["learning_rate"],
            "best_iteration": card["best_iteration"],
            "max_rounds": es["max_rounds"],
            "early_stopping_triggered": triggered,
            **{f"WAPE_days_1_{h}": card["metrics"][f"days_1_{h}"]["WAPE"] for h in (7, 14, 30)},
        })
    rows.sort(key=lambda r: r["WAPE_days_1_30"])
    best, runner_up = rows[0], rows[1]
    card = cards[best["variant"]]

    gap = (runner_up["WAPE_days_1_30"] - best["WAPE_days_1_30"]) * 100
    reason = (
        f"{best['variant']} has the lowest validation WAPE over days 1-30 ({best['WAPE_days_1_30']:.2%}); "
        f"runner-up {runner_up['variant']} at {runner_up['WAPE_days_1_30']:.2%} ({gap:.2f} points behind)."
    )
    if not best["early_stopping_triggered"]:
        reason += " Note: early stopping did not trigger for this variant (it hit its round cap)."

    choice = {
        "chosen": best["variant"],
        "model_card": f"models/{best['variant']}.json",
        "target_mode": card["target_mode"],
        "params": card["params"],
        "num_boost_round": card["best_iteration"],
        "selection_rule": RULE,
        "reason": reason,
        "validation_metrics": card["metrics"],
        "candidates": rows,
        "decided_on": str(date.today()),
        "decided_before_test_evaluation": True,
    }
    out = MODELS / "final_choice.json"
    out.write_text(json.dumps(choice, indent=2) + "\n", encoding="utf-8", newline="\n")
    for r in rows:
        print(f"{r['variant']:<16} WAPE 1-30 {r['WAPE_days_1_30']:.3%}  best_iteration {r['best_iteration']:>5}  "
              f"early stop {'yes' if r['early_stopping_triggered'] else 'NO (cap)'}")
    print(f"\nChosen: {best['variant']}\n{reason}\nWrote {out}")


if __name__ == "__main__":
    main()
