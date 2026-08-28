"""
Sample & Generation CLI for Conditioned NanoGPT
Generate conditioned rap lyrics using pre-trained and fine-tuned GPT transformer models.
"""

import os
import sys
import argparse
import torch
import tiktoken

import model as model_module
from model.model import GPT, GPTConfig
# Register for unpickling compatibility
model_module.GPTConfig = GPTConfig

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def parse_args():
    parser = argparse.ArgumentParser(
        description="LyricGPT: Conditioned NanoGPT Rap Generation CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--checkpoint", type=str, default="training/nanogpt_checkpoint_12.pt", help="Path to model checkpoint (.pt)")
    parser.add_argument("--prompt", type=str, default="Yeah, look, it's 3 AM in Toronto", help="Initial lyrical seed/prompt")
    parser.add_argument("--genre", type=str, default="melodic_rap", help="Conditioning Genre (e.g. trap, boom_bap, conscious_rap, melodic_rap, drill, underground)")
    parser.add_argument("--mood", type=str, default="vulnerable", help="Conditioning Mood (e.g. aggressive, confident, introspective, hype, dark, vulnerable)")
    parser.add_argument("--rhyme", type=str, default="internal_rhyme", help="Conditioning Rhyme Scheme (e.g. monorhyme, couplet, internal_rhyme, multisyllabic, dense_internal)")
    parser.add_argument("--cadence", type=str, default="midtempo", help="Conditioning Cadence (e.g. slow, midtempo, fast, switching, staccato, bouncy)")
    parser.add_argument("--unconditioned", action="store_true", help="Generate without prepending structured conditioning metadata")
    parser.add_argument("--max_tokens", type=int, default=150, help="Maximum number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (lower = more deterministic, higher = more creative)")
    parser.add_argument("--top_k", type=int, default=20, help="Top-k sampling threshold (set 0 to disable)")
    parser.add_argument("--top_p", type=float, default=0.85, help="Nucleus (top-p) sampling threshold (set 1.0 to disable)")
    parser.add_argument("--repetition_penalty", type=float, default=1.2, help="Penalty factor for repeated tokens (1.0 = no penalty)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, default="", help="Execution device ('cuda', 'mps', 'cpu', or auto-detect)")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive terminal prompt loop")
    return parser.parse_args()

def load_model(checkpoint_path, device):
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict) and 'config' in checkpoint and 'model' in checkpoint:
            config = checkpoint['config']
            state_dict = checkpoint['model']
        elif isinstance(checkpoint, dict) and 'model' in checkpoint:
            state_dict = checkpoint['model']
            config = GPTConfig(block_size=256, vocab_size=50257, n_layer=8, n_head=12, n_embd=384, dropout=0.0)
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint
            config = GPTConfig(block_size=256, vocab_size=50257, n_layer=8, n_head=12, n_embd=384, dropout=0.0)
        else:
            raise ValueError(f"Unrecognized checkpoint format at {checkpoint_path}")

        # Ensure dropout is disabled during inference
        config.dropout = 0.0
        model = GPT(config)
        model.load_state_dict(state_dict)
        print(f"✓ Loaded weights from: {checkpoint_path}")
    else:
        print(f"! Warning: Checkpoint '{checkpoint_path}' not found on disk. Initializing default architecture.")
        config = GPTConfig(block_size=256, vocab_size=50257, n_layer=8, n_head=12, n_embd=384, dropout=0.0)
        model = GPT(config)
    
    model.to(device)
    model.eval()
    return model, config

def generate_lyrics(model, prompt_text, args, device, enc):
    idx = torch.tensor(enc.encode(prompt_text), dtype=torch.long, device=device).unsqueeze(0)
    
    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
            
    top_k = args.top_k if args.top_k and args.top_k > 0 else None
    top_p = args.top_p if args.top_p and args.top_p < 1.0 else None

    out_idx = model.generate(
        idx=idx,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=args.repetition_penalty,
        eos_id=enc.eot_token
    )
    return enc.decode(out_idx[0].tolist())

def main():
    args = parse_args()
    device = torch.device(args.device) if args.device else get_device()
    print(f"\n==================================================")
    print(f" 🔥 Conditioned NanoGPT — Rap Lyric Generator")
    print(f" Hardware Acceleration: {device}")
    print(f"==================================================")
    
    enc = tiktoken.get_encoding("gpt2")
    model, config = load_model(args.checkpoint, device)
    print(f" Model Parameters: {model.get_num_params()/1e6:.2f}M | Layer Count: {config.n_layer} | Heads: {config.n_head} | Embedding Dim: {config.n_embd}\n")

    if args.interactive:
        print("Entering interactive mode. Type 'quit' or 'exit' to stop.\n")
        while True:
            try:
                genre = input("Genre [default: melodic_rap]: ").strip() or "melodic_rap"
                mood = input("Mood [default: vulnerable]: ").strip() or "vulnerable"
                rhyme = input("Rhyme Scheme [default: internal_rhyme]: ").strip() or "internal_rhyme"
                cadence = input("Cadence [default: midtempo]: ").strip() or "midtempo"
                user_prompt = input("Lyrical Seed Prompt: ").strip()
                if user_prompt.lower() in ["quit", "exit"]:
                    break
                
                full_prompt = f"[Genre: {genre}] [Mood: {mood}] [Rhyme: {rhyme}] [Cadence: {cadence}]\n{user_prompt}"
                print("\n--- Generating ---")
                output = generate_lyrics(model, full_prompt, args, device, enc)
                print("\n" + output + "\n" + "-"*50 + "\n")
            except KeyboardInterrupt:
                print("\nExiting.")
                break
    else:
        if args.unconditioned:
            full_prompt = args.prompt
        else:
            full_prompt = f"[Genre: {args.genre}] [Mood: {args.mood}] [Rhyme: {args.rhyme}] [Cadence: {args.cadence}]\n{args.prompt}"
            
        print(f"Prompt Formulation:\n{full_prompt}\n")
        print(f"Sampling Configuration: T={args.temperature} | top_k={args.top_k} | top_p={args.top_p} | rep_penalty={args.repetition_penalty}")
        print("=" * 50)
        output = generate_lyrics(model, full_prompt, args, device, enc)
        print("\n" + output)
        print("=" * 50)

if __name__ == "__main__":
    main()
