"""Emit reproducible Halo SFT chat examples to stdout as JSONL."""

import json
import random


def examples(seed=41):
    rng = random.Random(seed)
    for grams in rng.sample(range(200, 2200), 128):
        capacity = rng.choice([385, 500, 900])
        delta = rng.choice([-45, -25, -15, 15, 25, 45])
        end = 50 + delta
        energy = grams * capacity * delta / 1e6
        question = (
            f"A {grams} g block goes from 50 to {end} °C. Its specific heat is "
            f"{capacity} J/(kg K). Find the signed heat added in kJ."
        )
        answer = (
            f"Assuming constant specific heat, Q = m c ΔT = "
            f"({grams / 1000:g} kg)({capacity} J/(kg K))({delta} K). "
            f"The block {'absorbs' if delta > 0 else 'releases'} heat.\nFinal: {energy:.6f} kJ"
        )
        yield {"messages": [{"role": "user", "content": question},
                            {"role": "assistant", "content": answer}]}


if __name__ == "__main__":
    for row in examples():
        print(json.dumps(row, ensure_ascii=False))
