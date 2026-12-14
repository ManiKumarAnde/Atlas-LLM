"""
Deterministic Tokenizer for ATLAS-PF Response Evaluation.

Provides byte-level / character tokenization with special tokens.
"""

from typing import Dict, List, Optional, Union


class SimpleTokenizer:
    """
    Deterministic byte/character-level tokenizer for small language models.
    Maps Unicode characters and ASCII bytes to discrete token IDs.
    """

    PAD_TOKEN = "<pad>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"
    UNK_TOKEN = "<unk>"

    def __init__(self, vocab_size: int = 2000) -> None:
        self.vocab_size = vocab_size

        self.special_tokens = [
            self.PAD_TOKEN,
            self.BOS_TOKEN,
            self.EOS_TOKEN,
            self.UNK_TOKEN,
        ]

        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self.unk_id = 3

        self.token_to_id: Dict[str, int] = {
            self.PAD_TOKEN: self.pad_id,
            self.BOS_TOKEN: self.bos_id,
            self.EOS_TOKEN: self.eos_id,
            self.UNK_TOKEN: self.unk_id,
        }
        self.id_to_token: Dict[int, str] = {
            self.pad_id: self.PAD_TOKEN,
            self.bos_id: self.BOS_TOKEN,
            self.eos_id: self.EOS_TOKEN,
            self.unk_id: self.UNK_TOKEN,
        }

        # Pre-populate common ASCII and printable characters (0 to 127 + extra)
        curr_id = 4
        for i in range(256):
            char = chr(i)
            if char not in self.token_to_id and curr_id < vocab_size:
                self.token_to_id[char] = curr_id
                self.id_to_token[curr_id] = char
                curr_id += 1

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> List[int]:
        """Encode text to token IDs."""
        tokens: List[int] = []
        if add_bos:
            tokens.append(self.bos_id)

        for char in text:
            if char in self.token_to_id:
                tokens.append(self.token_to_id[char])
            else:
                # Fallback to byte encoding or unk
                b = char.encode("utf-8", errors="replace")
                for byte_val in b:
                    c = chr(byte_val)
                    tokens.append(self.token_to_id.get(c, self.unk_id))

        if add_eos:
            tokens.append(self.eos_id)

        return tokens

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs to string."""
        chars: List[str] = []
        for tid in token_ids:
            if tid in (self.pad_id, self.bos_id, self.eos_id, self.unk_id):
                if not skip_special_tokens:
                    chars.append(self.id_to_token.get(tid, ""))
            else:
                chars.append(self.id_to_token.get(tid, ""))
        return "".join(chars)
