"""Build matched random, easy-to-hard, and RCW-weaved pilot corpora.

All three corpora contain the exact same demonstration blocks with the same
multiplicity. Only block ordering differs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


def _block(identifier: str, capability: str, problem: str, solution: str, answer: str) -> dict:
    text = (
        f"Demonstration ID: {identifier}\n"
        f"Capability: {capability}\n"
        f"Problem: {problem}\n"
        f"Worked solution: {solution}\n"
        f"Answer: {answer}"
    )
    return {"id": identifier, "capability": capability, "text": text}


def build_blocks(training_count: int = 24) -> tuple[list[dict], list[dict]]:
    if type(training_count) is not int or training_count < 6:
        raise ValueError("training_count must be an integer >= 6")

    blocks: list[dict] = []
    target_links: list[dict] = []
    for i in range(training_count):
        # Prerequisite demonstrations use different values from the target,
        # so they teach the operation without revealing the target answer.
        p = i + 2
        q = (i % 7) + 3
        total = p * q + (i % 5) + 1
        arithmetic_id = f"arith-{i:03d}"
        blocks.append(_block(
            arithmetic_id, "arithmetic",
            f"Calculate {p} * {q} + {(i % 5) + 1}.",
            f"{p} * {q} = {p * q}; {p * q} + {(i % 5) + 1} = {total}.",
            str(total),
        ))

        denominator = (i % 4) + 2
        quotient = (i % 9) + 3
        numerator = denominator * quotient
        fraction_id = f"fraction-{i:03d}"
        blocks.append(_block(
            fraction_id, "fraction-operations",
            f"Solve y / {denominator} = {quotient}.",
            f"Multiply both sides by {denominator}: y = {quotient} * {denominator} = {numerator}.",
            f"y = {numerator}",
        ))

        coefficient = (i % 4) + 2
        divisor = (i % 3) + 2
        x_value = divisor * ((i % 8) + 2)
        constant = divisor * ((i % 6) + 1)
        right_side = (coefficient * x_value + constant) // divisor
        algebra_id = f"algebra-{i:03d}"
        blocks.append(_block(
            algebra_id, "fractional-linear-equations",
            f"Solve ({coefficient} * x + {constant}) / {divisor} = {right_side}. Show the steps.",
            (
                f"Multiply both sides by {divisor}: {coefficient} * x + {constant} = "
                f"{right_side * divisor}. Subtract {constant}: {coefficient} * x = "
                f"{coefficient * x_value}. Divide by {coefficient}: x = {x_value}."
            ),
            f"x = {x_value}",
        ))
        target_links.append({
            "target": algebra_id,
            "prerequisites": [arithmetic_id, fraction_id],
        })

    return blocks, target_links


def build_heldout(count: int = 18) -> list[dict]:
    """Generate disjoint deterministic arithmetic, fraction and algebra probes.

    The count is per capability, so the default suite contains 54 prompts.
    """
    prompts = []
    for i in range(count):
        left = 40 + i
        multiplier = (i % 6) + 2
        addend = (i % 5) + 3
        total = left * multiplier + addend
        prompts.append({
            "id": f"heldout-arithmetic-{i:03d}",
            "capability": "arithmetic",
            "prompt": f"Calculate {left} * {multiplier} + {addend}.\\nAnswer:",
            "expected_answer": f"answer = {total}",
        })

        denominator = (i % 4) + 2
        quotient = 30 + i
        numerator = denominator * quotient
        prompts.append({
            "id": f"heldout-fraction-{i:03d}",
            "capability": "fraction-operations",
            "prompt": f"Solve y / {denominator} = {quotient}.\\nAnswer:",
            "expected_answer": f"y = {numerator}",
        })

        coefficient = (i % 5) + 2
        divisor = (i % 4) + 2
        x_value = divisor * (20 + i)
        constant = divisor * ((i % 7) + 2)
        right_side = (coefficient * x_value + constant) // divisor
        prompts.append({
            "id": f"heldout-algebra-{i:03d}",
            "capability": "fractional-linear-equations",
            "prompt": f"Solve ({coefficient} * x + {constant}) / {divisor} = {right_side}. Show the steps.\\nSolution:",
            "expected_answer": f"x = {x_value}",
            "parameters": {
                "coefficient": coefficient,
                "constant": constant,
                "divisor": divisor,
                "right_side": right_side,
            },
        })
    return prompts

def compile_corpora(training_count: int = 24, ordering_seed: int = 7301) -> tuple[dict[str, str], dict]:
    blocks, links = build_blocks(training_count)
    by_id = {item["id"]: item for item in blocks}
    random_order = list(blocks)
    random.Random(ordering_seed).shuffle(random_order)

    easy_to_hard = sorted(
        blocks,
        key=lambda item: (
            {"arithmetic": 0, "fraction-operations": 1, "fractional-linear-equations": 2}[item["capability"]],
            item["id"],
        ),
    )

    woven = []
    for link in links:
        woven.extend(by_id[item_id] for item_id in link["prerequisites"])
        woven.append(by_id[link["target"]])

    def render(items: list[dict]) -> str:
        return "\n\n---\n\n".join(item["text"] for item in items) + "\n"

    corpora = {
        "random": render(random_order),
        "easy_to_hard": render(easy_to_hard),
        "rcw_weave": render(woven),
    }
    block_multisets = {
        name: Counter(item["text"] for item in items)
        for name, items in {
            "random": random_order,
            "easy_to_hard": easy_to_hard,
            "rcw_weave": woven,
        }.items()
    }
    if not (block_multisets["random"] == block_multisets["easy_to_hard"] == block_multisets["rcw_weave"]):
        raise AssertionError("experimental corpora do not contain identical block multisets")
    byte_counts = {name: len(text.encode("utf-8")) for name, text in corpora.items()}
    if len(set(byte_counts.values())) != 1:
        raise AssertionError("experimental corpora do not have identical byte counts")

    manifest = {
        "format": "rid-gpt-rcw-pilot-manifest-v1",
        "training_count": training_count,
        "ordering_seed": ordering_seed,
        "block_count": len(blocks),
        "byte_counts": byte_counts,
        "corpus_sha256": {
            name: hashlib.sha256(text.encode("utf-8")).hexdigest()
            for name, text in corpora.items()
        },
        "block_multiset_sha256": hashlib.sha256(
            json.dumps(sorted((key, value) for key, value in block_multisets["rcw_weave"].items()),
                       ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "ordering": {
            "random": "seeded permutation of the shared block multiset",
            "easy_to_hard": "all arithmetic, then all fraction, then all algebra blocks",
            "rcw_weave": "for each algebra target: its assigned arithmetic prerequisite, fraction prerequisite, then target",
        },
        "target_links": links,
    }
    return corpora, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="artifacts/rcw-pilot-data")
    parser.add_argument("--training-count", type=int, default=24)
    parser.add_argument("--ordering-seed", type=int, default=7301)
    parser.add_argument("--heldout-count", type=int, default=18)
    args = parser.parse_args()

    corpora, manifest = compile_corpora(args.training_count, args.ordering_seed)
    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, text in corpora.items():
        (destination / f"{name}.txt").write_text(text, encoding="utf-8")
    heldout = build_heldout(args.heldout_count)
    (destination / "heldout.json").write_text(
        json.dumps({"format": "rid-gpt-rcw-heldout-v1", "prompts": heldout},
                   indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    manifest["heldout_count"] = len(heldout)
    manifest["heldout_count_per_capability"] = args.heldout_count
    manifest["heldout_sha256"] = hashlib.sha256(
        json.dumps(heldout, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Built three matched corpora in {destination}")
    print(f"Shared blocks: {manifest['block_count']}; bytes per corpus: {next(iter(manifest['byte_counts'].values()))}")
    print(f"Held-out prompts: {len(heldout)} (across arithmetic, fractions, and algebra)")


if __name__ == "__main__":
    main()
