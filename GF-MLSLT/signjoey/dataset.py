# coding: utf-8
"""
SP-10 dataset loader for SignJoey-style training/eval.

Supports:
- many2en / one2one: no target-language prompt token by default
- many2many: optionally prepend a target-language prompt token (e.g. "<2de>") to txt

Data format expected:
- pkl.gz that loads to list[dict] (or dict->dict, will be converted)
Each sample dict at least contains:
    name: str (path ending with ".../<lang>.mp4" is recommended)
    sign: np.ndarray [T, D] float32 (e.g. S3D features)
    text: str (target spoken language sentence)
Optional:
    lang: str (spoken language code, e.g. "de")
    sign_lang: str (sign language/system code, e.g. "BFI", "GSG")
    signer, gloss, src_lang ...

Mapping to torchtext fields:
(sequence, signer, sgn, gls, txt)

We keep using `gls` as the target for the CTC recognition branch:
- In gloss-free settings, `gls` is used to carry LIDtok targets (e.g., "<BFI> <BFI> ...")
- This is controlled by `make_lidtok` below.
"""

from __future__ import annotations

import gzip
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import torch
from torchtext.legacy import data
from torchtext.legacy.data import Field, RawField


def _load_pkl_gz(path: str) -> List[Dict[str, Any]]:
    with gzip.open(path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict):
        obj = list(obj.values())
    if not isinstance(obj, list) or (len(obj) > 0 and not isinstance(obj[0], dict)):
        raise TypeError(f"Expected list[dict] (or dict->dict) in {path}, got {type(obj)}")
    return obj


def _word_token_count(text: str) -> int:
    return len(text.split()) if text else 0


def _lang_from_sequence(seq: str) -> str:
    # SP-10: .../21696/de.mp4 -> de
    # PHOENIX: name is id without ".mp4" -> fallback to sample["lang"]
    try:
        stem = Path(seq).stem.lower()
        if stem:
            return stem
    except Exception:
        pass
    return "unk"


class SignTranslationDataset(data.Dataset):
    @staticmethod
    def sort_key(ex):
        return data.interleave_keys(len(ex.sgn), len(ex.txt))

    def __init__(
        self,
        path: Union[str, List[str]],
        fields: Tuple[RawField, RawField, Field, Field, Field],
        dataset_name: str = "sp10",          # "sp10" or "phoenix14t"
        task: str = "many2en",               # "many2en" / "many2many" / "one2one"
        gls_mode: str = "lid",               # "none" / "lid" / "gloss"
        lid_source_key: str = "sign_lang",   # use sign_lang for LIDtok
        add_tgt_lang_token: bool = False,    # for many2many
        tgt_lang_token_style: str = "2xx",   # "<2de>"
        **kwargs,
    ):
        """
        Map each sample dict to torchtext Example:
          sequence, signer, sgn, gls, txt

        gls_mode:
          - none  : gls empty (or a dummy token)
          - lid   : gls = LIDtok repeated to match txt token count
          - gloss : gls = sample["gloss"] (for non-gloss-free ablation)
        add_tgt_lang_token:
          - if True: prepend "<2{lang}>" to txt (lang from sample["lang"] or sequence stem)
        """
        if not isinstance(fields[0], (tuple, list)):
            fields = [
                ("sequence", fields[0]),
                ("signer", fields[1]),
                ("sgn", fields[2]),
                ("gls", fields[3]),
                ("txt", fields[4]),
            ]

        paths = [path] if isinstance(path, str) else list(path)
        samples: List[Dict[str, Any]] = []
        for p in paths:
            samples.extend(_load_pkl_gz(p))

        examples: List[data.Example] = []
        for s in samples:
            seq = s.get("name", "")
            signer = s.get("signer", "") or ""

            sign_np = s.get("sign", None)
            if sign_np is None:
                raise KeyError("Sample missing required key: 'sign'")
            if isinstance(sign_np, np.ndarray):
                sgn = torch.from_numpy(sign_np).float()
            else:
                sgn = torch.tensor(sign_np, dtype=torch.float32)

            txt = s.get("text", "") or ""

            # target spoken language (for many2many prompt)
            spoken_lang = (s.get("lang", "") or _lang_from_sequence(seq) or "unk").lower()

            if add_tgt_lang_token:
                if tgt_lang_token_style == "2xx":
                    txt = f"<2{spoken_lang}> " + txt
                else:
                    txt = f"<{spoken_lang}> " + txt

            # gls field (recognition/CTC branch)
            mode = (gls_mode or "none").lower()
            if mode == "gloss":
                gls = s.get("gloss", "") or ""
                if gls.strip() == "":
                    # keep at least 1 token to avoid empty-field edge cases
                    gls = "<gloss_empty>"
            elif mode == "lid":
                lid = s.get(lid_source_key, "") or s.get("sign_lang", "") or "UNK"
                # LIDtok length should match txt token count (word-level)
                L = _word_token_count(txt)
                gls = " ".join([f"<{lid}>"] * L) if L > 0 else f"<{lid}>"
            else:
                gls = "<none>"

            ex = data.Example.fromlist([seq, signer, sgn, gls, txt], fields)
            examples.append(ex)

        super().__init__(examples, fields, **kwargs)