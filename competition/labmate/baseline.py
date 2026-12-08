"""Score final answers from a Transformers causal LM on signed heat transfer."""

import argparse
import json
import math
import random
import re


def questions(seed):
    rng = random.Random(seed)
    for mass in rng.sample(range(2300, 4800), 24):
        start = rng.randint(20, 65)
        delta = rng.choice([-19, -11, 11, 19])
        capacity = rng.choice([460, 720, 880])
        prompt = (
            f"A calorimeter contains a solid of mass {mass / 1000:g} kg. Its "
            f"temperature changes from {start} to {start + delta} °C. Take its "
            f"specific heat as {capacity} J/(kg K). Calculate the signed energy "
            "received by the solid. End with a line 'Final: <signed value> kJ'."
        )
        yield prompt, mass * delta * capacity / 1e6


def final_value(reply):
    lines = reply.strip().splitlines()
    if not lines:
        return None
    match = re.fullmatch(r"Final:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*kJ", lines[-1])
    return float(match[1]) if match else None


def correct(reply, expected):
    value = final_value(reply)
    return value is not None and math.isclose(value, expected, rel_tol=0.01)


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--adapter", help="LoRA checkpoint trained on --model")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto", device_map="auto").eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).eval()
    scores = []
    formatted = 0
    for prompt, expected in questions(args.seed):
        chat = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(chat, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=320, do_sample=False)
        reply = tokenizer.decode(ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        scores.append(correct(reply, expected))
        formatted += final_value(reply) is not None
        print(json.dumps(dict(prompt=prompt, expected_kJ=expected, response=reply, correct=scores[-1])), flush=True)
    print(json.dumps(dict(model=args.model, adapter=args.adapter, seed=args.seed, formatted=formatted,
                          correct=sum(scores), total=len(scores))))


if __name__ == "__main__":
    main()
