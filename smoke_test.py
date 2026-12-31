import ast
import operator
from pathlib import Path
import torch
from mabmite import Mabmite1B

def main():
    web_path = Path("web_data.txt")
    assert web_path.exists(), "Не найден файл web_data.txt"
    text = web_path.read_text(encoding="utf-8")
    vocab = sorted(set(text))
    print(f"OK: web_data.txt ({len(text)} симв., словарь {len(vocab)})")

    model = Mabmite1B(vocab_size=len(vocab))
    total = sum(p.numel() for p in model.parameters())
    x = torch.zeros((1, 16), dtype=torch.long)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 16, len(vocab)), f"Неожиданная форма: {y.shape}"
    print(f"OK: Mabmite1B ({total:,} параметров), выход {tuple(y.shape)}")

    node = ast.parse("(12 + 8) * 3", mode="eval").body
    assert operator.mul(operator.add(12, 8), 3) == 60 and isinstance(node, ast.BinOp)
    print("OK: проверка синтаксиса выражений пройдена")

if __name__ == "__main__":
    main()
