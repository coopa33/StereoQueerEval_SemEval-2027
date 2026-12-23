"""LLM Enhance (Brook & Markov, 2025): an instruction LLM rewrites each comment and its context
(yt_title or yt_description) into one text, for the ctx_* models with context_mode=enhance.

    python src/enhance_context.py --language EN --context yt_title

Writes outputs/contexts/<language>_<context>_enhanced.tsv with the columns text, context and
enhanced; pass it with --set enhanced_file=<that file>. A comment without context is kept as is.
Needs a GPU (the default model is 4-bit).
"""

import argparse

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from globals import CONTEXTS
from load_data import DataSelector
from paths import P_OUT, RAW_DATA_DICT

# The paper's full-text system prompt and enhancement request, for YouTube comments; "Respond with
# just the combined text" keeps the answer free of preambles, so it can be used as the input as is
SYSTEM = (
    "You are a system that finds and adds background context to YouTube comments, "
    "in order to detect whether they are likely to contain hate speech."
)
CONTEXT_NAMES = {"yt_title": "the title of the video", "yt_description": "the description of the video"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--language", choices=list(RAW_DATA_DICT), default="EN")
    p.add_argument("--context", choices=CONTEXTS, default="yt_title")
    p.add_argument("--model", default="unsloth/Qwen2.5-7B-Instruct-bnb-4bit")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=256)
    args = p.parse_args()

    # The same texts as DataSelector.select(..., context_col=args.context) gives the model
    df = DataSelector().load_frame(args.language).dropna(subset=["yt_comment"])
    pairs = pd.DataFrame({"text": df["yt_comment"].astype(str), "context": df[args.context].fillna("").astype(str)})
    pairs = pairs.drop_duplicates().reset_index(drop=True)
    todo = pairs.loc[pairs["context"] != ""]
    todo = todo.iloc[todo["text"].str.len().add(todo["context"].str.len()).argsort()[::-1]]  # longest first

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    config = AutoConfig.from_pretrained(args.model)
    config.quantization_config["bnb_4bit_compute_dtype"] = str(dtype).removeprefix("torch.")  # fp16 on a T4
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, config=config, device_map={"": 0}, dtype=dtype).eval()

    request = (
        f"Given the following YouTube comment and its context ({CONTEXT_NAMES[args.context]} it was posted under), "
        "incorporate this context back into the original comment. Respond with just the combined text."
    )

    def prompt(text: str, context: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{request}\n\nComment: {text}\nContext: {context}"},
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    enhanced = []
    rows = list(zip(todo["text"], todo["context"]))
    for s in tqdm(range(0, len(rows), args.batch_size)):
        batch = tokenizer([prompt(t, c) for t, c in rows[s : s + args.batch_size]], padding=True, add_special_tokens=False, return_tensors="pt").to(0)
        with torch.no_grad():
            out = model.generate(**batch, max_new_tokens=args.max_new_tokens, do_sample=False)
        enhanced += [e.strip() for e in tokenizer.batch_decode(out[:, batch["input_ids"].shape[1] :], skip_special_tokens=True)]

    pairs["enhanced"] = pairs["text"]
    pairs.loc[todo.index, "enhanced"] = enhanced
    out_dir = P_OUT / "contexts"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.language}_{args.context}_enhanced.tsv"
    pairs.to_csv(path, sep="\t", index=False)
    print(f"[save] {len(todo)} rewritten, {len(pairs) - len(todo)} without context -> {path}")


if __name__ == "__main__":
    main()
