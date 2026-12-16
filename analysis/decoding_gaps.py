"""Descriptive comparisons on the same examples, with no model inference."""

import json

import numpy as np
import pandas as pd

from metrics import list_rank, rank_metrics


def evaluation_columns(frame):
    """Add a fixed-list counterfactual. Never backfill from beyond the cutoff."""
    values = frame.filter(like="@").astype(float).copy()
    ranking = values.filter(regex=r"^(free|constrained|catalog)_(ndcg|hr)@\d+$")
    beam = ranking.filter(regex="^(free|constrained)_")
    if (beam.empty or beam.isna().any().any() or
            ((ranking < 0) | (ranking > 1)).any().any()):
        raise ValueError("Invalid or missing ranking scores")
    ks = sorted({int(name.split("@")[1]) for name in beam})
    if ks[0] < 1:
        raise ValueError("Cutoffs must be positive")
    for mode in ("free", "constrained"):
        count = f"{mode}_invalid"
        if count in frame:
            if not frame[count].isin(range(ks[-1] + 1)).all():
                raise ValueError(f"Bad {count} counts")
            values[f"{mode}_invalid_rate"] = frame[count] / ks[-1]
    if "free_item_ids" in frame:
        if frame.free_item_ids.isna().any():
            raise ValueError("Missing free_item_ids")
        lists = frame.free_item_ids.map(json.loads)
        if not lists.map(lambda items: isinstance(items, list) and len(items) == ks[-1]).all():
            raise ValueError("free_item_ids length differs from max K")
        invalid = lists.map(lambda items: items.count(None))
        if "free_invalid" in frame and not invalid.eq(frame.free_invalid).all():
            raise ValueError("free_invalid differs from free_item_ids")
        values["free_invalid_rate"] = invalid / ks[-1]
        for k in ks:
            original, compacted = [], []
            for items, target in zip(lists, frame.target_item_id):
                top = items[:k]
                compact = [item for item in top if item is not None]
                original.append(rank_metrics(list_rank(top, target), [k]))
                compacted.append(rank_metrics(list_rank(compact, target), [k]))
            saved = pd.DataFrame(original, index=frame.index)
            for metric, series in pd.DataFrame(compacted, index=frame.index).items():
                if f"free_{metric}" in values:
                    if not np.allclose(values[f"free_{metric}"], saved[metric]):
                        raise ValueError(f"free_{metric} differs from free_item_ids")
                    values[f"compact_{metric}"] = series
    return values


def contrasts(delta, keep, interval):
    """Each contrast is paired before bootstrap. The terms telescope to delta_free."""
    free, constrained = delta["free"], delta["constrained"]
    result = {
        "delta_free": interval(free, keep),
        "delta_constrained": interval(constrained, keep),
        "D": interval(free - constrained, keep),
    }
    compact = delta.get("compact")
    if compact is not None and compact[keep].notna().all():
        result["delta_compact"] = interval(compact, keep)
        result["free_minus_compact"] = interval(free - compact, keep)
        result["compact_minus_constrained"] = interval(compact - constrained, keep)
    if "catalog" in delta and delta["catalog"][keep].notna().all():
        result["delta_catalog"] = interval(delta["catalog"], keep)
        result["constrained_minus_catalog"] = interval(constrained - delta["catalog"], keep)
    return result


def markdown(report):
    def estimate(row, scale=1):
        if not row:
            return "—"
        mean = f"{scale * row['mean']:+.6f}"
        if row["low"] is None:
            return mean + " (нет ДИ)"
        return mean + f" [{scale * row['low']:+.6f}, {scale * row['high']:+.6f}]"

    def table(metrics, include_exact):
        lines = ["| Показатель | " + " | ".join(name.upper() for name in metrics) + " |",
                 "|---|" + "---:|" * len(metrics)]
        for key, label in [
            ("delta_free", "Δ свободного поиска"),
            ("delta_constrained", "Δ поиска с ограничением"),
            ("D", "Δ свободного − Δ с ограничением"),
            ("delta_compact", "Δ после удаления ошибок"),
            ("free_minus_compact", "Δ свободного − Δ после удаления ошибок"),
            ("compact_minus_constrained", "Δ после удаления ошибок − Δ с ограничением"),
            ("constrained_minus_catalog", "Δ с ограничением − Δ точного ранжирования"),
            ("delta_catalog", "Δ точного ранжирования"),
        ]:
            if "catalog" in key and not include_exact:
                continue
            if any(key in result for result in metrics.values()):
                lines.append(f"| {label} | " + " | ".join(estimate(r.get(key)) for r in metrics.values()) + " |")
        return lines

    names = [name for name, row in report["metrics"].items() if "D" in row]
    scores = {name: report["metrics"][name] for name in sorted(names, key=lambda x: (int(x.split("@")[1]), x))}
    exact = {name: result["matched_catalog"] for name, result in scores.items() if "matched_catalog" in result}
    lines = ["# Flower и CFlower", "",
             "Δ = CFlower − Flower. В скобках указаны 95%-е интервалы парного бутстрэпа по пользователям.",
             "Разности описывают чувствительность к процедуре поиска. Они не устанавливают причины выигрыша.", ""]
    if not report["penalties_verified"]:
        lines += ["**Проверьте штрафы вручную.** Часть метаданных обучения недоступна.", ""]
    if report["pairs"] < 3:
        lines += ["Для H2 получена предварительная оценка. В протоколе предусмотрено три seed обучения.", ""]
    same = report["catalog_subset"]["examples"] == report["examples"]
    sections = [("Все примеры", scores, report, same)]
    if not same:
        sections.append(("Общая выборка для точного ранга", exact, report["catalog_subset"], True))
    for caption, group, scope, include_exact in sections:
        if not group:
            lines += ["Точный ранг отсутствует на общих примерах. Вклад различий поиска оценить нельзя.", ""]
            break
        lines += [f"## {caption}", "", f"Число примеров — {scope['examples']}, пользователей — {scope['users']}.", ""]
        for mode, label in [("free", "Свободный поиск"), ("constrained", "Поиск с ограничением")]:
            rates = scope["invalid_rate_change"].get(mode)
            if rates:
                lines += [f"{label}. Доля невалидных позиций в топ-{report['invalid_k']} у Flower "
                          f"{100 * rates['flower']:.3f}%, у CFlower {100 * rates['cflower']:.3f}%. "
                          f"Разница в п. п. {estimate(rates['delta'], 100)}.", ""]
        lines += table(group, include_exact) + [""]
    if any("delta_compact" in s for s in scores.values()):
        lines += ["Из первых K позиций убраны невалидные названия без пополнения списка. "
                  "Это измеряет сдвиг уже найденной цели. HR@K при таком удалении не меняется. "
                  "Остальная разница с ограниченным поиском включает изменение набора кандидатов.", ""]
    if exact:
        lines += ["На общей выборке Δ свободного поиска равна сумме трёх величин.", "",
                  "1. Изменение разрыва при ограничении поиска (Δ свободного − Δ с ограничением).",
                  "2. Разница между Δ с ограничением и Δ точного ранжирования.",
                  "3. Разница в качестве точного ранжирования.", "",
                  "Разница между ограниченным поиском и точным "
                  "ранжированием показывает, как лучевой поиск меняет разрыв между моделями.", ""]
    return "\n".join(lines)
