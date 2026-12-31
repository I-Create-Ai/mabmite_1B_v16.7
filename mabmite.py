import argparse
import ast
import operator
import re
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

BOLD = "\033[1m"
CYAN = "\033[96m"
RESET = "\033[0m"

BLOCK_SIZE = 512
EMBED_DIM = 1536
N_HEADS = 12
N_LAYERS = 36
FFN_DIM = EMBED_DIM * 4
DEFAULT_VOCAB = 74

weights_path = Path("mabmite_1b.pt")
web_path = Path("web_data.txt")

HIGHLIGHT_WORDS = (
    "mabmite_1B",
    "mabmite",
    "pytorch",
    "python",
    "нейросеть",
    "нейронная сеть",
    "алгоритм",
    "верно",
    "неверно",
)

def make_bold(text):
    text = re.sub(r"\*\*(.+?)\*\*", rf"{BOLD}\1{RESET}", text)
    pattern = "(" + "|".join(re.escape(w) for w in HIGHLIGHT_WORDS) + ")"
    return re.sub(pattern, rf"{BOLD}\1{RESET}", text, flags=re.IGNORECASE)

OPS = {
    ast.Add: ("+", operator.add),
    ast.Sub: ("-", operator.sub),
    ast.Mult: ("*", operator.mul),
    ast.Div: ("/", operator.truediv),
    ast.Pow: ("**", operator.pow),
}
CMPS = {
    ast.Gt: operator.gt,
    ast.Lt: operator.lt,
    ast.GtE: operator.ge,
    ast.LtE: operator.le,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}

def eval_node(node, steps):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -eval_node(node.operand, steps)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return +eval_node(node.operand, steps)
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        left = eval_node(node.left, steps)
        right = eval_node(node.right, steps)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("слишком большая степень")
        sym, fn = OPS[type(node.op)]
        res = fn(left, right)
        steps.append(f"{left} {sym} {right} = {res}")
        return res
    raise ValueError("не математическое выражение")

def solve_logic(prompt):
    try:
        expr = prompt.replace(",", ".").strip()
        tree = ast.parse(expr, mode="eval").body
        steps = []
        if isinstance(tree, ast.Compare) and len(tree.ops) == 1 and type(tree.ops[0]) in CMPS:
            left = eval_node(tree.left, steps)
            right = eval_node(tree.comparators[0], steps)
            verdict = "верно" if CMPS[type(tree.ops[0])](left, right) else "неверно"
            steps.append(f"сравниваю {left} и {right} -> {verdict}")
            return steps, verdict
        if isinstance(tree, (ast.BinOp, ast.UnaryOp)):
            res = eval_node(tree, steps)
            return steps, str(res)
        return None
    except Exception:
        return None

class Mabmite1B(nn.Module):
    def __init__(self, vocab_size=DEFAULT_VOCAB):
        super().__init__()
        self.block_size = BLOCK_SIZE
        self.token_emb = nn.Embedding(vocab_size, EMBED_DIM)
        self.pos_emb = nn.Embedding(BLOCK_SIZE, EMBED_DIM)
        layer = nn.TransformerEncoderLayer(
            d_model=EMBED_DIM,
            nhead=N_HEADS,
            dim_feedforward=FFN_DIM,
            dropout=0.1,
            batch_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.ln = nn.LayerNorm(EMBED_DIM)
        self.head = nn.Linear(EMBED_DIM, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(pos)
        x = self.blocks(x, mask=mask, is_causal=True)
        return self.head(self.ln(x))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true", help="Сохранить веса в mabmite_1b.pt (~3.80 ГБ)")
    parser.add_argument("--train-steps", type=int, default=0, help="Сколько шагов обучения выполнить")
    parser.add_argument("--chat", action="store_true", help="Открыть интерактивный чат после проверки")
    args = parser.parse_args()

    text = web_path.read_text(encoding="utf-8") if web_path.exists() else ""
    chars = sorted(set(text)) if len(set(text)) >= 2 else [chr(i) for i in range(DEFAULT_VOCAB)]
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    print("Собираю архитектуру mabmite_1B...")
    model = Mabmite1B(vocab_size=len(chars))
    total_params = sum(p.numel() for p in model.parameters())
    weights_gb = total_params * 4 / (1024 ** 3)
    print(f"Параметров: {total_params:,} ({total_params / 1e9:.3f}B)")
    print(f"Размер одних весов (float32): {weights_gb:.2f} ГБ")

    if weights_path.exists():
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        stoi = ckpt["stoi"]
        itos = ckpt["itos"]
        print(f"Загружены веса из {weights_path}")

    sample = torch.zeros((1, 16), dtype=torch.long)
    with torch.no_grad():
        out = model(sample)
    print(f"Пробный прогон прошёл успешно, форма выхода: {tuple(out.shape)}")

    if args.train_steps > 0 and len(text) > BLOCK_SIZE + 1:
        data = torch.tensor([stoi[c] for c in text if c in stoi], dtype=torch.long)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        for step in range(1, args.train_steps + 1):
            start = torch.randint(0, len(data) - BLOCK_SIZE - 1, (1,)).item()
            x = data[start : start + BLOCK_SIZE].unsqueeze(0)
            y = data[start + 1 : start + BLOCK_SIZE + 1].unsqueeze(0)
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, len(stoi)), y.view(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            print(f"шаг {step}/{args.train_steps}, ошибка: {loss.item():.3f}")

    if args.save:
        torch.save(
            {
                "model": model.state_dict(),
                "stoi": stoi,
                "itos": itos,
                "block_size": BLOCK_SIZE,
                "embed_dim": EMBED_DIM,
                "n_heads": N_HEADS,
                "n_layers": N_LAYERS,
            },
            weights_path,
        )
        print(f"Сохранено в {weights_path}")

    if args.chat:
        model.eval()
        bold_all = False
        stop_id = stoi.get("\n")
        fallback = stoi.get("и", next(iter(stoi.values())))
        with torch.no_grad():
            while True:
                try:
                    prompt = input(f"\n{BOLD}Ты:{RESET} ").strip().lower()
                except KeyboardInterrupt:
                    print()
                    continue
                if not prompt:
                    continue
                if prompt == "exit":
                    break
                if prompt == "bold":
                    bold_all = not bold_all
                    continue
                logic = solve_logic(prompt)
                if logic is not None:
                    steps, verdict = logic
                    for s in steps:
                        print(f"  {BOLD}[Логика]:{RESET} {s}")
                    print(f"{BOLD}{CYAN}mabmite_1B:{RESET} {BOLD}{verdict}{RESET}")
                    continue
                ids = [stoi[c] for c in prompt if c in stoi] or [fallback]
                window = torch.tensor([ids[-BLOCK_SIZE:]], dtype=torch.long)
                buffer = []
                try:
                    for _ in range(120):
                        logits = model(window)[:, -1, :] / 0.85
                        top_v, top_i = torch.topk(logits, k=min(25, logits.size(-1)))
                        probs = F.softmax(top_v, dim=-1)
                        pick = torch.multinomial(probs, num_samples=1)
                        next_id = top_i.gather(-1, pick)
                        tok = next_id.item()
                        if tok == stop_id:
                            break
                        buffer.append(itos[tok])
                        window = torch.cat([window, next_id], dim=1)[:, -BLOCK_SIZE:]
                except KeyboardInterrupt:
                    pass
                line = "".join(buffer)
                styled = f"{BOLD}{line}{RESET}" if bold_all else make_bold(line)
                print(f"{BOLD}{CYAN}mabmite_1B:{RESET} {styled}")

if __name__ == "__main__":
    main()