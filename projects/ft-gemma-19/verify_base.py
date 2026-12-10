#!/usr/bin/env python3
"""Verify the fetched Gemma checkpoint on the box against the Hub tree API
(at pinned revision 093f9f388b31de276ce2de164bdc2081324b9767).

Checks per file: byte size (all files) + sha256 for LFS files + git blob
SHA1 (sha1 of b"blob <size>\\0" + content) for non-LFS files.
Prints one line per file: OK / MISMATCH. Exit 0 only if all pass.
Usage: python3 verify_base.py /home/ubuntu/recon19-logsqueezer/base/gemma-3-4b-it
"""
import hashlib
import json
import sys
from pathlib import Path

# Grounded in GET /api/models/google/gemma-3-4b-it/tree/<rev> (2026-12-08).
EXPECTED = {
    ".gitattributes": {"size": 1760, "blob": "e6d43da7f2cc0124e691f2c7a2092990d8c69838"},
    "README.md": {"size": 25122, "blob": "e953c1168aa2b47d8d48b2eb5417730f1dc114ee"},
    "added_tokens.json": {"size": 35, "blob": "e17bde03d42feda32d1abfca6d3b598b9a020df7"},
    "chat_template.json": {"size": 1615, "blob": "719b0cd0d7a373a400b0c119ee0e051f41ea88d9"},
    "config.json": {"size": 855, "blob": "fcdc8a6cd637c7ae460065204e7fd0d8c00a38fc"},
    "generation_config.json": {"size": 215, "blob": "37a4c871d263a349f50e4a313db3e72164950702"},
    "model-00001-of-00002.safetensors": {"size": 4961251752, "sha256": "eb5fd5e97ddd07b56778733e9653c07312529cb00980a318fc3e1c4e3b5a8f1f"},
    "model-00002-of-00002.safetensors": {"size": 3639026128, "sha256": "fdde0e5aa5ced0fa203b3d50f4ab78168b7e3a3e08c6349f5cc9326666e1bb13"},
    "model.safetensors.index.json": {"size": 90558, "blob": "4b95241f208f06d324d17c9675568ec58dafd9fb"},
    "preprocessor_config.json": {"size": 570, "blob": "b1e00fc184f61b698181821169c6374cd5813e5c"},
    "processor_config.json": {"size": 70, "blob": "453c7966d4b5d0b4a317c585989f64c58c2a6bf0"},
    "special_tokens_map.json": {"size": 662, "blob": "1a6193244714d3d78be48666cb02cdbfac62ad86"},
    "tokenizer.json": {"size": 33384568, "sha256": "4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795"},
    "tokenizer.model": {"size": 4689074, "sha256": "1299c11d7cf632ef3b4e11937501358ada021bbdf7c47638d13c0ee982f2e79c"},
    "tokenizer_config.json": {"size": 1156999, "blob": "7bdd14f0eaec30c8d2c56bc9d543587676e19c0f"},
}


def main():
    base = Path(sys.argv[1])
    ok = True
    results = {}
    for name, exp in sorted(EXPECTED.items()):
        p = base / name
        if not p.exists():
            print(f"MISSING {name}")
            results[name] = "MISSING"
            ok = False
            continue
        size = p.stat().st_size
        h256 = hashlib.sha256()
        hblob = hashlib.sha1()
        hblob.update(b"blob %d\0" % size)
        with open(p, "rb") as f:
            while True:
                chunk = f.read(1 << 22)
                if not chunk:
                    break
                h256.update(chunk)
                hblob.update(chunk)
        size_ok = size == exp["size"]
        hash_ok = True
        detail = ""
        if "sha256" in exp:
            hash_ok = h256.hexdigest() == exp["sha256"]
            detail = f"sha256={h256.hexdigest()[:12]}..."
        else:
            hash_ok = hblob.hexdigest() == exp["blob"]
            detail = f"blob={hblob.hexdigest()[:12]}..."
        status = "OK" if (size_ok and hash_ok) else "MISMATCH"
        if status != "OK":
            ok = False
        print(f"{status} {name} size={size} (exp {exp['size']}) {detail}")
        results[name] = {"status": status, "size": size,
                         "sha256": h256.hexdigest(), "blob": hblob.hexdigest()}
    Path(base / "verify.json").write_text(json.dumps(results, indent=2))
    print("VERIFY-" + ("ALL-OK" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
