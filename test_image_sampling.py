import unittest

import torch

from image_sampling import image_generator, prompt_batch, sample_image_token


class ImageSamplingTests(unittest.TestCase):
    def test_batched_prompts_preserve_endpoints_and_do_not_alias_inputs(self):
        for ids in ([1], [1, 2], [1, 3, 5, 2]):
            original = torch.tensor(ids)
            for count in (1, 5, 10):
                batch = prompt_batch(original, count, 9)
                masked = list(ids)
                masked[1:-1] = [9] * max(0, len(ids) - 2)
                self.assertEqual(batch.tolist(), [list(ids), masked] * count)
                self.assertEqual(batch.dtype, torch.int)
                self.assertEqual(batch.device, original.device)
                self.assertEqual(original.tolist(), list(ids))

    def test_low_temperature_remains_finite_for_half_precision(self):
        logits = torch.tensor([[20., 15.], [12., 21.]], dtype=torch.float16)
        result = sample_image_token(logits, 0.0001, image_generator("cpu", 42))
        self.assertEqual(result.tolist(), [[0], [1]])

    def test_zero_temperature_selects_one_best_token_per_image(self):
        logits = torch.tensor([[0.0, 5.0, 1.0], [4.0, 1.0, 0.0]])
        tokens = sample_image_token(logits, 0, None)
        self.assertEqual(tokens.tolist(), [[1], [0]])

    def test_seeded_requests_are_independent_of_other_requests(self):
        logits = torch.zeros((4, 32))
        left = image_generator(logits.device, 1234)
        right = image_generator(logits.device, 1234)
        other = image_generator(logits.device, 55)
        before = torch.get_rng_state()
        for _ in range(4):
            token = sample_image_token(logits, 0.7, left)
            sample_image_token(logits, 0.7, other)
            self.assertTrue(torch.equal(token, sample_image_token(logits, 0.7, right)))
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_blank_seed_uses_default_generator(self):
        self.assertIsNone(image_generator("cpu", None))
