# Did a faster filter make training data preparation faster?

Halo checks each tokenized document before packing it for training. We changed the raw-text filter to read a batch of attention masks together. A zero mask flags a rejected row, so copying all the token IDs into Python for this check is unnecessary.

On a small Mac test the filter alone ran 5.45× faster. On Halo’s full Qwen benchmark the original prepared 1,855 rows/s and the changed version prepared 1,747.7. Output checks passed on all repeats. The official noise-adjusted score was a 0% gain. A faster component did not produce a measurable gain across the whole job.

## Platforms used

The local test used Hugging Face Datasets. Hugging Face Jobs ran the official FineWeb-Edu preparation benchmark on 16 pinned CPUs with three interleaved repeats per version. Team lead: @Alina-aliz.

## Reproduce

In the Halo image run `python scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 --base d18283633f241412d888c2d9a3c3858698be38bd`. See competition/result.json for the measured outputs. Public branch: opt-qwen. Track: opt-hf. Model: Qwen/Qwen3-4B-Instruct-2507.

## Acknowledgment

Rules read and accepted by: @Alina-aliz, 2026-12-07
