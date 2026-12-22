"""Sampling helpers shared by the 1B and 7B image generators."""

import torch


def image_generator(device, seed):
    if seed is None:
        return None
    return torch.Generator(device=device).manual_seed(int(seed))


def sample_image_token(logits, temperature, generator):
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    probabilities = torch.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probabilities, num_samples=1, generator=generator)
