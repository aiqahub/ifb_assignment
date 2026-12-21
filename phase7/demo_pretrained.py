"""Lesson 7.7: inspect tokenizer and compare one pretrained forward pass."""
import argparse
import torch
from .text2sql_data import load_cases
from .pretrained import (MODEL_ID,BACKEND_NAME,ADAPTER_REVISION,require_transformers,tokenize_question,
                         load_pretrained,register_backend,last_logits)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenize-only",action="store_true")
    p.add_argument("--compare",action="store_true",help="Run our custom backend as well as SDPA")
    p.add_argument("--local-files-only",action="store_true")
    args=p.parse_args()
    if args.tokenize_only and args.compare:
        p.error("--compare requires model weights")
    hf=require_transformers()
    question=load_cases()[0]["question"]
    if args.tokenize_only:
        tokenizer=hf.AutoTokenizer.from_pretrained(MODEL_ID,trust_remote_code=False,local_files_only=args.local_files_only)
        model=None
    else:
        if not torch.cuda.is_available():
            p.error("CUDA required for model demo")
        tokenizer,model=load_pretrained(args.local_files_only)
    rendered,ids=tokenize_question(tokenizer,question)
    print("Model:",MODEL_ID)
    print("Adapter revision:",ADAPTER_REVISION)
    print("Rendered chat prompt:\n",rendered)
    print("Input IDs shape:",tuple(ids.shape))
    print("First 20 IDs:",ids[0,:20].tolist())
    print("First 20 tokens:",tokenizer.convert_ids_to_tokens(ids[0,:20].tolist()))
    if model is None:
        return
    c=model.config
    print(f"Architecture: hidden={c.hidden_size}, layers={c.num_hidden_layers}, heads={c.num_attention_heads}, kv_heads={c.num_key_value_heads}")
    print("Parameters:",sum(x.numel() for x in model.parameters()))
    ref=last_logits(model,ids).float()
    assert torch.isfinite(ref).all()
    print("SDPA next-token logits shape:",tuple(ref.shape))
    print("SDPA top token:",repr(tokenizer.decode([ref.argmax(-1).item()])))
    if args.compare:
        calls=register_backend()
        model.set_attn_implementation(BACKEND_NAME)
        out=last_logits(model,ids).float()
        assert torch.isfinite(out).all()
        assert calls["count"]==c.num_hidden_layers, "Custom backend did not run at every layer"
        print("Custom kernel calls:",calls["count"])
        print("Triton next-token logits shape:",tuple(out.shape))
        print("Max abs logit difference:",(out-ref).abs().max().item())
        print("Mean abs logit difference:",(out-ref).abs().mean().item())
        print("Top token match:",bool((out.argmax(-1)==ref.argmax(-1)).all().item()))
        print("Triton top token:",repr(tokenizer.decode([out.argmax(-1).item()])))
        print("These are diagnostic differences, not a SQL accuracy result.")


if __name__=="__main__":
    main()
