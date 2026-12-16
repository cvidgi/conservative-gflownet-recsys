#!/usr/bin/env python3
"""Compare Flower and CFlower by target path structure using two saved test folders."""

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.h4_features import catalog_features
from analysis.h4_stats import FEATURES, analyze_groups
from scripts.check_penalties import check_model


def parse_args(argv=None):
    base = ROOT / "outputs/h1_h2/seed_42"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--flower", "--subtb", type=Path, default=base / "flower/test")
    parser.add_argument("--cflower", "--csubtb", type=Path, default=base / "cflower/test")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/h4/seed_42")
    parser.add_argument("--bins", type=int, default=4, help="Target quantile groups per feature.")
    parser.add_argument("--samples", type=int, default=1000, help="Paired user bootstrap draws.")
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap RNG seed.")
    parser.add_argument("--k", type=int, default=10, help="Primary cutoff for the report and figures.")
    parser.add_argument("--no-plots", action="store_true", help="Only write Markdown, JSON and CSV files.")
    args = parser.parse_args(argv)
    if args.bins < 2 or args.samples < 1 or args.seed < 0 or args.k < 1:
        parser.error("Use --bins >= 2, --samples >= 1, --k >= 1 and --seed >= 0")
    return args


def _load(directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if summary["arguments"]["split"] != "test":
        raise ValueError(f"{directory} must contain a test evaluation")
    for field in ("catalog_sha256", "prompts_sha256"):
        if not summary.get(field):
            raise ValueError(f"{directory} is missing {field}")
    frame = pd.read_csv(directory / "examples.csv").set_index("example_index", verify_integrity=True).sort_index()
    if frame.empty or frame.index.hasnans or len(frame) != summary["examples"]:
        raise ValueError(f"Incomplete examples.csv in {directory}")
    if frame[["user_id", "target_item_id", "target_group"]].isna().any().any():
        raise ValueError(f"Missing example identifiers or groups in {directory}")
    if "users" in summary and frame["user_id"].nunique() != summary["users"]:
        raise ValueError(f"User count differs from summary.json in {directory}")
    catalog = pd.read_csv(directory / "catalog_tokens.csv.gz").sort_values("item_id").reset_index(drop=True)
    return summary, frame, catalog


def load_pair(flower, cflower, k):
    if flower.resolve() == cflower.resolve():
        raise ValueError("Provide two different test directories for Flower and CFlower")
    first, a, catalog = _load(flower)
    second, b, other = _load(cflower)
    check_model(flower, first, "Flower")
    check_model(cflower, second, "CFlower")
    for field in ("catalog_sha256", "prompts_sha256"):
        if first[field] != second[field]:
            raise ValueError(f"Different {field} in the two evaluations")
    settings = ("ks", "num_beams", "max_length", "max_item_tokens", "reserve_item_tokens", "precision")
    for key in settings:
        if first["arguments"].get(key) != second["arguments"].get(key):
            raise ValueError(f"Different decoding setting: {key}")
    if not catalog.equals(other):
        raise ValueError("Different token paths or metadata in catalog_tokens.csv.gz")
    ids = ["user_id", "target_item_id", "target_group", "cold_source"]
    if not a[ids].equals(b[ids]):
        raise ValueError("Unpaired examples, users, target items or cold groups")
    features = catalog_features(catalog)
    examples = a[ids].join(features.set_index("item_id"), on="target_item_id", validate="many_to_one")
    if not examples["target_group"].equals(examples.pop("item_group")):
        raise ValueError("Unknown target item or target group inconsistent with the catalog")

    pattern = re.compile(r"(free|constrained)_(ndcg|hr|arp|arp_valid)@\d+")
    columns = [name for name in a if pattern.fullmatch(name)]
    if set(columns) != {name for name in b if pattern.fullmatch(name)}:
        raise ValueError("Both runs must provide the same free and constrained metrics")
    required = {f"{mode}_{metric}@{k}" for mode in ("free", "constrained") for metric in ("ndcg", "hr")}
    if not required.issubset(columns):
        raise ValueError(f"Missing HR or NDCG at K={k}. Select an evaluated cutoff with --k.")
    cutoff = max(int(col.split("@")[1]) for col in columns)
    for frame in (a, b):
        for col in columns:
            values = frame[col].to_numpy(dtype=float)
            if "_arp_valid@" in col:
                values = values[~np.isnan(values)]
            if (not np.isfinite(values).all() or (values < 0).any()
                    or ("_arp" not in col and (values > 1).any())):
                raise ValueError(f"Invalid or missing values in {col}")
    for mode in ("free", "constrained"):
        invalid = f"{mode}_invalid"
        if invalid in a and invalid in b:
            name = f"{mode}_invalid_rate@{cutoff}"
            for frame in (a, b):
                if not frame[invalid].between(0, cutoff).all():
                    raise ValueError(f"Invalid counts in {invalid}")
                frame[name] = frame[invalid] / cutoff
            columns.append(name)
    return examples, features, a[columns].astype(float), b[columns].astype(float), first


def _report(contrasts, args, examples):
    metric = f"ndcg@{args.k}"
    primary = contrasts[(contrasts["metric"] == metric) & (contrasts["mode"] == "constrained")]
    adjusted = primary[primary["adjustment"] == "popularity_status"].set_index("feature")
    core = adjusted.loc[list(FEATURES[:2])]
    if core["low"].isna().any():
        status = "insufficient_data"
        conclusion = "Данных недостаточно для оценки обоих основных интервалов."
    elif core["low"].gt(0).all():
        status = "supported"
        conclusion = "В этой паре запусков выигрыш CFlower выше и для длинных названий, и для путей с большим ветвлением."
    else:
        status = "not_established"
        conclusion = "Для этой пары запусков интервалы не подтверждают оба ожидаемых различия одновременно."

    def estimate(row):
        if pd.isna(row.delta):
            return "нет оценки"
        if pd.isna(row.low):
            return f"{row.delta:+.6f} (нет ДИ)"
        return f"{row.delta:+.6f} [{row.low:+.6f}, {row.high:+.6f}]"

    lines = [
        "# H4. Структура названия и выигрыш CFlower", "",
        f"Тестовая выборка содержит {len(examples)} примеров от {examples.user_id.nunique()} пользователей. "
        f"Основная метрика — NDCG@{args.k} при генерации с ограничением каталогом.", "",
        conclusion, "",
        "В каждой группе выигрыш равен среднему значению CFlower − Flower на парных примерах. "
        "В таблице из выигрыша верхней группы вычтен выигрыш нижней. "
        f"В скобках приведены 95%-е интервалы парного бутстрэпа по пользователям ({args.samples} повторов).", "",
        "| Признак | Групп | Без поправки | С поправкой | Охват крайних групп |",
        "|---|---:|---:|---:|---:|",
    ]
    raw = primary[primary["adjustment"] == "none"].set_index("feature")
    for name, label in zip(FEATURES, ("Длина с EOS", "Ветвление", "Ветви вне train")):
        row = adjusted.loc[name]
        coverage = f"{row.examples}/{row.extreme_examples}" if row.extreme_examples else "—"
        lines.append(f"| {label} | {row.groups} | {estimate(raw.loc[name])} | {estimate(row)} | {coverage} |")
    lines += [
        "", "Поправка учитывает популярность в train и группу целевого товара. В расчёт входят только "
        "страты с примерами в обеих крайних группах. Для поддержки H4 интервалы после поправки "
        "должны лежать выше нуля и для длины, и для ветвления. Третий признак служит дополнительной диагностикой.",
        "", "Интервалы относятся к одной паре моделей. Сравнение крайних групп показывает ассоциации. "
        "По нему нельзя установить причинность или монотонность. При редких попаданиях проверьте "
        "число изменившихся пар в колонке `changed_pairs` файла `groups.csv`.",
    ]
    if not args.no_plots:
        lines += ["", "## Выигрыш по группам до поправки", "", "![Разности NDCG и HR](quality.png)"]
        if contrasts.metric.eq(f"arp@{args.k}").any():
            lines += ["", "![Разности популярности](popularity.png)"]
    return status, primary, "\n".join(lines) + "\n"


def run(args):
    out = args.output_dir
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"{out} is not empty. Choose another --output-dir.")
    if not args.no_plots:
        from analysis.h4_plots import save_plots

    examples, catalog, a, b, metadata = load_pair(args.flower, args.cflower, args.k)
    groups, contrasts = analyze_groups(examples, a, b, bins=args.bins, samples=args.samples, seed=args.seed)
    status, primary, report = _report(contrasts, args, examples)
    summary = {
        "split": "test", "flower": str(args.flower), "cflower": str(args.cflower),
        "catalog_sha256": metadata["catalog_sha256"], "prompts_sha256": metadata["prompts_sha256"],
        "examples": len(examples), "users": examples.user_id.nunique(), "catalog_items": len(catalog),
        "bins": args.bins, "bootstrap_samples": args.samples, "bootstrap_seed": args.seed,
        "primary_metric": f"constrained_ndcg@{args.k}", "status": status,
        "primary_contrasts": json.loads(primary.to_json(orient="records", double_precision=15)),
    }
    out.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(out / "catalog_features.csv.gz", index=False)
    paired = pd.concat([examples, a.add_prefix("flower_"), b.add_prefix("cflower_"),
                        (b - a).add_prefix("delta_")], axis=1)
    paired.to_csv(out / "examples.csv")
    groups.to_csv(out / "groups.csv", index=False)
    contrasts.to_csv(out / "contrasts.csv", index=False)
    if not args.no_plots:
        save_plots(groups, out, args.k)
    (out / "report.md").write_text(report, encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report)
    print(f"Results: {out}")


if __name__ == "__main__":
    try:
        run(parse_args())
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        sys.exit("Install matplotlib for figures or pass --no-plots.")
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"H4: {exc}")
