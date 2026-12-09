"""Compare greedy generation under the same prompts, padding and output budget."""
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM

from baseline import questions, correct, final_value

adapter = sys.argv[1] if len(sys.argv) > 1 else None
model_id = "Qwen/Qwen3-4B-Instruct-2507"
tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto").eval()
if adapter:
    model = PeftModel.from_pretrained(model, adapter).eval()
stream = sys.stdout
total = passed = formatted = 0
for seed in [101, 202, 303]:
        cases = list(questions(seed))
        for start in range(0, len(cases), 8):
            chunk = cases[start:start+8]
            chats = [tokenizer.apply_chat_template([dict(role="user", content=p)], tokenize=False,
                     add_generation_prompt=True) for p, _ in chunk]
            batch = tokenizer(chats, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.inference_mode():
                ids = model.generate(**batch, max_new_tokens=1024, do_sample=False)
            replies = tokenizer.batch_decode(ids[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
            for (prompt, expected), reply in zip(chunk, replies, strict=True):
                total += 1
                passed += correct(reply, expected)
                formatted += final_value(reply) is not None
                print(json.dumps(dict(seed=seed, prompt=prompt, expected=expected, response=reply,
                      formatted=final_value(reply) is not None, correct=correct(reply, expected))), file=stream, flush=True)
print(json.dumps(dict(total=total, correct=passed, formatted=formatted)))
