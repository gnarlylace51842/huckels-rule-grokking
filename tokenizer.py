"""
Character-level SMILES tokenizer.
Handles multi-character tokens like Br, Cl, [nH], [NH], etc.
"""

import re
import json
from pathlib import Path


# Regex to split SMILES into tokens, longest-match first
SMILES_TOKEN_RE = re.compile(
    r"(\[.*?\]"           # bracket atoms: [nH], [NH4+], etc.
    r"|Br|Cl|Si|Se|@@"    # two-char tokens
    r"|[BCNOPSFIbcnops]"  # single-char atoms
    r"|[=#@+\-\\/\.\(\)\d%])"  # bonds, rings, charges
)

SPECIAL_TOKENS = {
    "<PAD>": 0,
    "<CLS>": 1,
    "<UNK>": 2,
}


class SMILESTokenizer:
    def __init__(self):
        self.token2id: dict[str, int] = dict(SPECIAL_TOKENS)
        self.id2token: dict[int, str] = {v: k for k, v in SPECIAL_TOKENS.items()}
        self._next_id = len(SPECIAL_TOKENS)

    def _tokenize(self, smiles: str) -> list[str]:
        tokens = SMILES_TOKEN_RE.findall(smiles)
        return tokens

    def fit(self, smiles_list: list[str]) -> "SMILESTokenizer":
        vocab = set()
        for s in smiles_list:
            vocab.update(self._tokenize(s))
        for tok in sorted(vocab):
            if tok not in self.token2id:
                self.token2id[tok] = self._next_id
                self.id2token[self._next_id] = tok
                self._next_id += 1
        return self

    def encode(self, smiles: str, max_len: int, add_cls: bool = True) -> list[int]:
        tokens = self._tokenize(smiles)
        ids = [self.token2id.get(t, SPECIAL_TOKENS["<UNK>"]) for t in tokens]
        if add_cls:
            ids = [SPECIAL_TOKENS["<CLS>"]] + ids
        # Truncate or pad
        ids = ids[:max_len]
        ids += [SPECIAL_TOKENS["<PAD>"]] * (max_len - len(ids))
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(
            self.id2token.get(i, "?")
            for i in ids
            if i not in (SPECIAL_TOKENS["<PAD>"], SPECIAL_TOKENS["<CLS>"])
        )

    @property
    def vocab_size(self) -> int:
        return len(self.token2id)

    def save(self, path: str = "data/tokenizer.json"):
        with open(path, "w") as f:
            json.dump({"token2id": self.token2id}, f, indent=2)

    @classmethod
    def load(cls, path: str = "data/tokenizer.json") -> "SMILESTokenizer":
        tok = cls()
        with open(path) as f:
            data = json.load(f)
        tok.token2id = data["token2id"]
        tok.id2token = {int(v): k for k, v in tok.token2id.items()}
        tok._next_id = max(tok.id2token.keys()) + 1
        return tok


if __name__ == "__main__":
    examples = ["c1ccccc1", "C1=CC=CC=C1", "c1ccc2ccccc2c1", "[nH]1cccc1"]
    tok = SMILESTokenizer().fit(examples)
    print(f"Vocab size: {tok.vocab_size}")
    for s in examples:
        enc = tok.encode(s, max_len=32)
        dec = tok.decode(enc)
        print(f"  {s:25s} -> {enc[:10]}... -> {dec}")
