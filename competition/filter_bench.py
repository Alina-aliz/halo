"""Time only the raw-text rejection filter on a deterministic in-memory dataset."""
from statistics import median
from time import perf_counter

from datasets import Dataset, disable_progress_bars
from halo.data.pipeline.rejected_rows import is_valid_example, valid_text_masks


def main():
    disable_progress_bars()
    rows = []
    for i in range(3072):
        n = (0, 1, 32, 256, 1024, 2048)[i % 6]
        ids = [(i + j) % 32000 for j in range(n)]
        mask = [1] * n
        if i % 11 == 0:
            ids, mask = [0], [0]
        rows.append({"row": i, "input_ids": ids, "attention_mask": mask})
    ds = Dataset.from_list(rows)
    times = {"base": [], "changed": []}
    expected = [r["row"] for r in rows if any(r["attention_mask"])]
    for repeat in range(3):
        for name in (("base", "changed") if repeat % 2 == 0 else ("changed", "base")):
            start = perf_counter()
            result = (ds.filter(is_valid_example, load_from_cache_file=False) if name == "base"
                      else ds.filter(valid_text_masks, batched=True, input_columns=["attention_mask"],
                                     load_from_cache_file=False))
            times[name].append(perf_counter() - start)
            assert list(result["row"]) == expected
    print(times)
    print(f"{len(expected)} identical rows; median filter speedup {median(times['base']) / median(times['changed']):.2f}x")


if __name__ == "__main__":
    main()
