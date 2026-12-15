"""Run python test_arch.py for the architecture table and shape checks."""

import unittest

import torch

from vit_cls.vit_arch import ViTClassifier


CONFIG = dict(l=2, d=256, num_heads=4, cls=10)
CASES = [(2, 32, 32), (1, 8, 8), (3, 16, 64), (2, 64, 48), (1, 96, 96), (1, 224, 224)]


@torch.inference_mode()
def overview(model):
    layers = [model.encoder.embedding, *model.encoder.encoder, model.head]
    print(f"ViTClassifier {CONFIG}  patch size={model.encoder.embedding.patch_size}")
    print(f"{'#':>2}  {'Module':16} {'Parameters':>12}  {'Input':18} Output")

    def report(module, inputs, output):
        count = sum(p.numel() for p in module.parameters())
        print(f"{layers.index(module):2}  {type(module).__name__:16} {count:12,}  "
              f"{str(tuple(inputs[0].shape)):18} {tuple(output.shape)}")

    hooks = [layer.register_forward_hook(report) for layer in layers]
    try:
        model(torch.zeros(1, 3, 32, 32))
    finally:
        for hook in hooks:
            hook.remove()
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model summary: {total:,} parameters, {trainable:,} trainable\n")


class TestArchitecture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ViTClassifier(**CONFIG).eval()
        if __name__ == "__main__":
            overview(cls.model)

    @torch.inference_mode()
    def test_resolutions(self):
        for batch, height, width in CASES:
            with self.subTest(batch=batch, height=height, width=width):
                x = torch.randn(batch, 3, height, width)
                shapes = []
                hook = self.model.encoder.register_forward_hook(
                    lambda module, inputs, output: shapes.append(tuple(output.shape))
                )
                try:
                    logits = self.model(x)
                finally:
                    hook.remove()
                tokens = 1 + (height // 8) * (width // 8)
                self.assertEqual(shapes, [(batch, tokens, CONFIG["d"])])
                self.assertEqual(tuple(logits.shape), (batch, CONFIG["cls"]))
                self.assertTrue(torch.isfinite(logits).all().item())
                if __name__ == "__main__":
                    print(f"PASS  {tuple(x.shape)} -> {shapes[0]} -> {tuple(logits.shape)}")

    def test_invalid_inputs(self):
        for shape in [(3, 32, 32), (1, 1, 32, 32), (1, 3, 33, 32), (1, 3, 32, 31), (1, 3, 0, 8)]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self.model(torch.zeros(shape))


if __name__ == "__main__":
    unittest.main()
