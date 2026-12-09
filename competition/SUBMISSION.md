# Can a small model learn to finish a heat balance?

A cooling block receives negative heat. To answer correctly, Qwen had to give the signed number in kJ on a final line. We trained a small LoRA adapter on 128 worked examples using Halo, then asked the original and adapted models the same 72 questions.

With 320 output tokens both scored 0/72. One original answer actually reached the correct number before cutting off. At 1,024 tokens the original passed 52/72 and the adapter passed 60/72. Training fixed 11 answers and lost 3. The clearest change was finishing in the requested format: 53 usable final lines became 61. Each model missed only one numerical answer among its usable lines. This single problem family cannot establish a general improvement in arithmetic.

## Platforms used

Hugging Face Jobs ran two epochs of Qwen3-4B LoRA and the paired evaluation on one RTX PRO 6000. The Mac was used to prototype the grader. Team lead: @Alina-aliz.

## Reproduce

In the Halo image run `python competition/labmate/score.py` for the original and append `Alinaliz/labmate-qwen3-4b-lora` for the adapter. Both use greedy decoding, batches of eight and question seeds 101, 202 and 303. The original weights are [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507). Public branch: work. Track: ft-hf.

## Acknowledgment

Rules read and accepted by: @Alina-aliz, 2026-12-07
