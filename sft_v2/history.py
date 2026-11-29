"""Read the actual prefix, optionally stopping only the interaction memory gradient."""
import torch


def prefix_history(chunks, row, before, attention_mask, detach=False):
    pieces = []
    covered = 0
    for start, hidden in chunks:
        if start >= before:
            break
        end = min(start + hidden.shape[1], before)
        if start != covered:
            raise ValueError("Decoder history must be contiguous from position zero")
        valid = attention_mask[row, start:end].bool()
        # Leave the original decoder chunks and their other gradient paths intact.
        memory = hidden.detach() if detach else hidden
        pieces.append(memory[row, :end - start][valid])
        covered = end
    if not pieces or covered != before:
        raise ValueError("Interaction requires its complete computed causal prefix")
    return torch.cat(pieces, dim=0)
