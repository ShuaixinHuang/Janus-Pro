import unittest

import torch

from image_sampling import image_generator, sample_image_token


class ImageSamplingTests(unittest.TestCase):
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
