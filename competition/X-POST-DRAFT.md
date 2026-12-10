# X post draft — alt6 Harden (ft-mistral) — NOT POSTED

Status: DRAFT ONLY. Do not post from this lane. Posting is the parent's step on the
Chairman's word, after the filing push. The writeup URL below is the public-fork blob
URL on branch ft-mistral-alt6 — it goes live only when the push lands; do not post
before the push.

## Draft

We fine-tuned Ministral-3-8B with Halo to audit code for production readiness — and the base model couldn't even emit a parseable answer 44% of the time.

Base exact-match: 0.25. Tuned: 1.0000 on all 3 seeds. +75 pp.

The honest limit: 16 templates, zero held-out samples — this certifies the frozen bar, not generalization. Full writeup: https://github.com/IAMGODIAM/halo/blob/ft-mistral-alt6/competition/WRITEUP.md

Adapter: https://huggingface.co/IAmGodIAm/alt6-harden-mistral-3-8b-lora
Dataset: https://huggingface.co/datasets/IAmGodIAm/alt6-harden-sft

## Notes for the poster

- Keep the memorization limitation in the post — it is part of the entry, not a footnote to drop.
- Character count of the draft body (excluding the link block): ~330 — fits in one post with the writeup link; the HF links can ride as a reply if needed.
- Account: @WEAREGODWEARE (same account as the #20 post).
