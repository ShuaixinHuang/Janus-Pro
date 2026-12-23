"""Sampling helpers shared by the 1B and 7B image generators."""

import torch


def prompt_batch(input_ids, parallel_size, pad_id):
    """Interleave each prompt with a masked copy for classifier-free guidance."""
    tokens = input_ids.to(dtype=torch.int).repeat(2 * parallel_size, 1)
    tokens[1::2, 1:-1] = pad_id
    return tokens


def image_generator(device, seed):
    if seed is None:
        return None
    return torch.Generator(device=device).manual_seed(int(seed))


def sample_image_token(logits, temperature, generator):
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    # Scale in float32 so small temperatures do not overflow half-precision logits.
    scores = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    probabilities = torch.softmax(scores / temperature, dim=-1)
    return torch.multinomial(probabilities, num_samples=1, generator=generator)
