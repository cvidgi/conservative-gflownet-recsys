"""Seeded item holdout against measured validation and test cold-target quotas."""

import math
import random
from fractions import Fraction
from itertools import islice, zip_longest

from .amazon2018 import EmptyTrainCoreError


def _candidate_order(candidates, avoid, rng):
    preferred = sorted(candidates - avoid)
    fallback = sorted(candidates & avoid)
    rng.shuffle(preferred)
    rng.shuffle(fallback)
    return preferred + fallback


def _missing(stats, fraction):
    if not fraction:
        return 0
    target = max(1, math.ceil(fraction * stats["target_items"]))
    return max(0, target - stats["cold_items"])


def _propose(validation_order, test_order, validation_available, test_available,
             missing_validation, missing_test):
    # Reserve common candidates for test whenever it still needs them. Both
    # candidate orders put their own preferred, split-specific items first.
    shared_left = max(0, len(test_available) - missing_test)
    validation = []
    for item in validation_order:
        if len(validation) == missing_validation:
            break
        if item not in validation_available:
            continue
        if item in test_available:
            if shared_left == 0:
                continue
            shared_left -= 1
        validation.append(item)

    test_available = test_available.difference(validation)
    test = islice((item for item in test_order if item in test_available), missing_test)

    # Interleave the splits so backing off a batch keeps some of both when possible.
    return [
        (split, item)
        for pair in zip_longest(validation, test)
        for split, item in enumerate(pair)
        if item is not None
    ]


def select_item_holdout(
    validation_candidates, test_candidates, validation_seen, *,
    validation_fraction, test_fraction, seed, measure,
):
    """Return disjoint item sets meeting the measured cold proportions.

    Candidates are warm target items in the original validation/test splits.
    `measure(validation_items, test_items)` recomputes train eligibility and
    returns each split's final distinct `target_items` and `cold_items` counts,
    with natural cold items included. The test cold count includes only new
    test items. Test candidates unseen in validation are preferred.
    """
    if not (0 <= validation_fraction <= 1 and 0 <= test_fraction <= 1):
        raise ValueError("Cold-target fractions must be between 0 and 1")
    # Decimal input such as 0.07 should require 7 targets out of 100, not 8.
    val_fraction = Fraction(str(validation_fraction))
    test_fraction_exact = Fraction(str(test_fraction))

    validation_candidates = set(validation_candidates)
    test_candidates = set(test_candidates)
    rng = random.Random(seed)
    validation_order = _candidate_order(validation_candidates, test_candidates, rng)
    test_order = _candidate_order(test_candidates, set(validation_seen), rng)
    validation_items, test_items, rejected = set(), set(), set()
    stats = measure(validation_items, test_items)

    while True:
        missing_validation = _missing(stats["validation"], val_fraction)
        missing_test = _missing(stats["test"], test_fraction_exact)
        if not (missing_validation or missing_test):
            return validation_items, test_items

        used = validation_items | test_items | rejected
        proposal = _propose(
            validation_order, test_order, validation_candidates - used, test_candidates - used,
            missing_validation, missing_test,
        )
        if not proposal:
            messages = []
            for split, fraction in (("validation", validation_fraction), ("test", test_fraction)):
                cold = stats[split]["cold_items"]
                total = stats[split]["target_items"]
                achieved = f"{cold / total:.1%}" if total else "undefined"
                messages.append(f"{split} achieved {achieved} ({cold}/{total}), requested {float(fraction):.1%}")
            raise ValueError("Could not reach the requested cold-target fractions. " + ". ".join(messages))

        while proposal:
            validation = validation_items | {item for split, item in proposal if split == 0}
            test = test_items | {item for split, item in proposal if split == 1}
            try:
                stats = measure(validation, test)
            except EmptyTrainCoreError:
                if len(proposal) == 1:
                    # More exclusions cannot make this item's removal feasible.
                    rejected.add(proposal[0][1])
                proposal = proposal[:len(proposal) // 2]
            else:
                validation_items, test_items = validation, test
                break
