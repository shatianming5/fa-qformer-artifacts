"""Does the gradient through the block selection teach the scorer to pick useful blocks?

Toy task: the last token names one of 8 earlier blocks and must return that block's label (10 classes). Only the fine
pathway is open and each of 4 heads picks one block, so random picks reach an accuracy of about 0.47: one of the four
is right in 41 % of the cases, and the rest is guessed.

usage: python3 repro/toy_block_selection.py <none|mul|add> <seed> <steps>
  none  no gradient for the scorer (use_diff_topk=False), which is what the training scripts ran before the fix
  mul   the gates multiply q·k, the only gradient that the Triton kernel offers
  add   the gates scale exp(q·k), which is what my_nsa.py does
"""

import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/gpu-67/lavis/models/blip2_models"))
import my_nsa

BLOCKS, BLOCK_SIZE, CODES, LABELS, DIM, HEADS = 8, 8, 16, 10, 64, 4


class FineOnly(nn.Module):
    """The other two pathways could solve the task without a selection."""

    def forward(self, q):
        return q.new_tensor([0.0, 1.0, 0.0]).expand(*q.shape[:-1], 3)


def multiply(q, k, v, mask, gates=None):
    sim = q @ k.mT * q.shape[-1] ** -0.5
    if gates is not None:
        sim = sim * gates
    return sim.masked_fill(~mask, my_nsa.max_neg_value(sim)).softmax(dim=-1) @ v


def main(variant, seed, steps):
    torch.manual_seed(seed)
    if variant == "mul":
        my_nsa.attend = multiply
    attention = my_nsa.SparseAttention(
        dim=DIM, dim_head=DIM // HEADS, heads=HEADS, sliding_window_size=4, compress_block_size=4,
        compress_block_sliding_stride=4, selection_block_size=BLOCK_SIZE, num_selected_blocks=1, causal=True,
        use_diff_topk=variant != "none",
    )
    attention.gate_mlps = nn.ModuleList(FineOnly() for _ in range(HEADS))
    code, label, question = nn.Embedding(CODES, DIM), nn.Embedding(LABELS, DIM), nn.Embedding(CODES, DIM)
    model = nn.ModuleList([attention, code, label, question, nn.Linear(DIM, LABELS)])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def answer(size):
        codes = torch.rand(size, CODES).argsort(dim=-1)[:, :BLOCKS]
        labels, target = torch.randint(LABELS, (size, BLOCKS)), torch.randint(BLOCKS, (size, 1))
        blocks = (code(codes) + label(labels)).repeat_interleave(BLOCK_SIZE, dim=1)
        tokens = torch.cat((blocks, question(codes.gather(1, target))), dim=1)
        return model[-1](attention(tokens)[:, -1]), labels.gather(1, target)[:, 0], target

    picks = []
    select_blocks = attention.select_blocks

    def recorded(*args):
        picks[:] = select_blocks(*args)
        return tuple(picks)

    attention.select_blocks = recorded
    for step in range(steps + 1):
        if step % 1000 == 0:
            with torch.no_grad():
                model.eval()
                logits, labels, target = answer(2000)
                model.train()
            accuracy = (logits.argmax(dim=-1) == labels).float().mean()
            right = (picks[0][:, :, -1, 0] == target).float().mean()
            print(f"{variant} seed {seed} step {step}: accuracy {accuracy:.3f}, heads on the right block {right:.3f}", flush=True)
        logits, labels, _ = answer(64)
        optimizer.zero_grad()
        nn.functional.cross_entropy(logits, labels).backward()
        optimizer.step()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
