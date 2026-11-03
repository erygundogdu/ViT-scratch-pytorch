"""Focused offline checks: python -m unittest hybrid.test_pipeline -v."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

from . import Hybrid
from .data import (YoloDataset, collate_fn, letterbox, random_geometry, read_data_yaml,
                   read_labels, seed_worker)
from .engine import (ModelEMA, build_optimizer, build_scheduler, restore_checkpoint,
                     save_checkpoint, seed_everything)
from .evaluate import coco_metrics, invert_letterbox
from .evaluate import preprocess
from .losses import FCOSLoss, assign_targets, distances_to_boxes, reference_points
from .train_hybrid import parse_args, resume_arguments, train_one_epoch
from .model import WindowAttention


HYP = yaml.safe_load((Path(__file__).parent / "hyp.hybrid.yaml").read_text())


def toy_outputs(batch=1):
    return {"cls_logits": [torch.zeros(batch, 3, 1, 1, requires_grad=True) for _ in range(4)],
            "box_raw": [torch.zeros(batch, 4, 1, 1, requires_grad=True) for _ in range(4)],
            "centerness_logits": [torch.zeros(batch, 1, 1, 1, requires_grad=True) for _ in range(4)],
            "strides": (4, 8, 16, 32)}


class PipelineChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_resume_precision_override(self):
        saved = vars(parse_args(["--amp", "--epochs", "200", "--device", "0"]))
        self.assertFalse(resume_arguments(saved, parse_args(["--no-amp"])).amp)
        self.assertTrue(resume_arguments(saved, parse_args([])).amp)
        restored = resume_arguments({**saved, "amp": False}, parse_args(["--amp", "--device", "cpu"]))
        self.assertTrue(restored.amp)
        self.assertEqual(restored.device, "cpu")
        self.assertEqual(restored.epochs, 200)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA autocast regression check")
    def test_attention_fp16_score_overflow(self):
        attention = WindowAttention(8, (2,2), 2).cuda()
        with torch.no_grad():
            attention.qkv.weight.zero_()
            attention.qkv.bias.fill_(60000.)
            attention.proj.weight.copy_(torch.eye(8, device="cuda"))
            attention.proj.bias.zero_()
        inputs = torch.ones(1,4,8, device="cuda", requires_grad=True)
        mask = torch.zeros(1,4,4, device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            outputs = attention(inputs, mask)
        self.assertTrue(torch.isfinite(outputs).all())
        outputs.float().mean().backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())

    def test_assignment_decode_round_trip_and_ranges(self):
        out = toy_outputs()
        points, strides, levels = reference_points(out)
        gt = torch.tensor([[0., 0., 4., 4.]])
        ranges = FCOSLoss(HYP).ranges
        labels, distances, indices, missed = assign_targets(points, strides, levels, gt,
                                                            torch.tensor([2]), ranges)
        self.assertEqual(labels.tolist(), [2, -1, -1, -1])
        self.assertEqual(missed, 0)
        self.assertTrue(torch.equal(distances_to_boxes(points[:1], distances[:1]), gt))
        out["box_raw"][0] = torch.log(torch.expm1(distances[0] / 4)).reshape(1, 4, 1, 1)
        boxes, scores = Hybrid.decode(out, (64, 64))
        torch.testing.assert_close(boxes[:, 0], gt)
        self.assertEqual(scores.shape, (1, 4, 3))
        # max-distance=32 is excluded from P2 and included at P3.
        p = torch.tensor([[32., 32.], [32., 32.]])
        labels, _, _, _ = assign_targets(p, torch.tensor([4., 8.]), torch.tensor([0, 1]),
                                         torch.tensor([[0., 0., 64., 64.]]), torch.tensor([0]), ranges)
        self.assertEqual(labels.tolist(), [-1, 0])
        # Overlapping eligible GT chooses smallest area; off-grid tiny GT stays unmatched.
        labels, _, indices, missed = assign_targets(torch.tensor([[10., 10.]]), torch.tensor([4.]),
            torch.tensor([0]), torch.tensor([[0.,0.,20.,20.], [8.,8.,12.,12.], [1.,1.,1.1,1.1]]),
            torch.tensor([0,1,2]), ranges)
        self.assertEqual(indices.item(), 1)
        self.assertEqual(missed, 2)

    def test_empty_loss_and_backward(self):
        out = toy_outputs(2)
        target = {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)}
        loss, metrics = FCOSLoss(HYP)(out, [target, target])
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(metrics["positives"], 0)
        self.assertEqual(metrics["box_loss"], 0)
        loss.backward()
        self.assertTrue(all(t.grad is not None and torch.isfinite(t.grad).all()
                            for key in ("box_raw", "cls_logits", "centerness_logits") for t in out[key]))

    def test_missing_and_empty_labels_are_background(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "labels").mkdir()
            for name in ("missing", "empty", "whitespace"):
                cv2.imwrite(str(root / "images" / f"{name}.png"), np.zeros((64,64,3), np.uint8))
            (root / "labels" / "empty.txt").write_text("")
            (root / "labels" / "whitespace.txt").write_text(" \n\t\n")
            for augment in (False, True):
                dataset = YoloDataset([root / "images"], 3, 64, HYP, augment=augment)
                images, targets = next(iter(DataLoader(dataset, batch_size=3, collate_fn=collate_fn)))
                self.assertTrue(all(t["boxes"].shape == (0,4) and t["labels"].shape == (0,) for t in targets))
                out = toy_outputs(3)
                loss, metrics = FCOSLoss(HYP)(out, targets)
                self.assertTrue(torch.isfinite(loss))
                self.assertEqual(metrics["positives"], 0)
                loss.backward()
            self.assertFalse((root / "labels" / "missing.txt").exists())
            (root / "labels" / "invalid.txt").write_text("1 .4975 .53125 1.0025 .2925")
            with self.assertWarns(UserWarning):
                repaired = read_labels(root / "labels" / "invalid.txt", 3)
            expected = torch.tensor([[0., .385, .99875, .6775]])
            from .data import absolute_labels
            torch.testing.assert_close(torch.from_numpy(absolute_labels(repaired, 1, 1)[:, 1:]), expected)
            self.assertEqual((root / "labels" / "invalid.txt").read_text(), "1 .4975 .53125 1.0025 .2925")
            (root / "labels" / "degenerate.txt").write_text("0 .5 .5 0 .2\n1 2 2 .2 .2\n")
            with self.assertWarns(UserWarning):
                self.assertEqual(read_labels(root / "labels" / "degenerate.txt", 3).shape, (0,5))

    def test_freeze_gradients_optimizer(self):
        model = Hybrid(backbone_weights=None, neck_channels=16, freeze_stages=(2,3)).train()
        frozen = {name: tensor.clone() for name, tensor in model.backbone.named_buffers()
                  if name.startswith(("bn1.", "layer1.", "layer2."))}
        out = model(torch.randn(1, 3, 64, 96))
        target = {"boxes": torch.tensor([[10., 10., 35., 35.]]), "labels": torch.tensor([1])}
        loss, _ = FCOSLoss(HYP)(out, [target])
        loss.backward()
        for module in (model.backbone.layer3, model.backbone.layer4, model.adapters, model.swin_stages, model.heads):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()))
        for name, value in model.backbone.named_buffers():
            if name in frozen:
                self.assertTrue(torch.equal(value, frozen[name]))
        self.assertTrue(all(p.grad is None for p in model.backbone.layer1.parameters()))
        self.assertTrue(model.backbone.layer3[0].bn1.training)
        optimizer = build_optimizer(model, HYP)
        ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in model.parameters() if p.requires_grad})
        for group in optimizer.param_groups:
            if "no_decay" in group["name"]:
                self.assertEqual(group["weight_decay"], 0)

    def test_geometry_and_letterbox(self):
        image = np.zeros((40, 80, 3), dtype=np.uint8)
        image[10:30, 20:60] = 255
        labels = np.array([[0,20,10,60,30]], dtype=np.float32)
        boxed, transformed, meta = letterbox(image, labels, 96)
        target = {**meta, "original_shape": (40,80)}
        torch.testing.assert_close(invert_letterbox(torch.from_numpy(transformed[:,1:]), target),
                                   torch.from_numpy(labels[:,1:]))
        hyp = {**HYP, **{k: 0. for k in ("degrees", "translate", "scale", "shear", "perspective")}}
        actual, boxes = random_geometry(boxed, transformed, hyp, 96)
        np.testing.assert_array_equal(actual, boxed)
        np.testing.assert_allclose(boxes, transformed)
        # Translation must shift image content and labels by the same pixels.
        values = [0., 0., 1., 0., 0., 0., .6, .5]
        with patch("hybrid.data.random.uniform", side_effect=values):
            moved, boxes = random_geometry(boxed, transformed, {**hyp, "translate": .2}, 96)
        np.testing.assert_allclose(boxes[:,[1,3]], transformed[:,[1,3]]+9.6, atol=1e-5)
        self.assertGreater(moved[48, 80, 0], boxed[48, 80, 0])

    def test_dataset_workers_and_mosaic_close(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "labels").mkdir()
            for index in range(2):
                image = np.full((64,64,3), 114, dtype=np.uint8)
                image[20:44,20:44] = 255
                cv2.imwrite(str(root / "images" / f"{index}.png"), image)
                (root / "labels" / f"{index}.txt").write_text("0 .5 .5 .375 .375\n")
            (root / "list.txt").write_text("images/0.png\nimages/1.png\n")
            (root / "data.yaml").write_text("path: .\ntrain: [list.txt]\nval: images\nnc: 1\nnames: [object]\n")
            data = read_data_yaml(root / "data.yaml")
            hyp = {**HYP, **{key: 0. for key in ("degrees", "translate", "scale", "shear", "perspective", "hsv_h", "hsv_s", "hsv_v", "fliplr", "flipud")}}
            dataset = YoloDataset(data["train"], 1, 64, hyp, augment=True)
            for _ in range(5):
                image, target = dataset[0]
                self.assertEqual(image.shape, (3,64,64))
                self.assertTrue((target["boxes"] >= 0).all() and (target["boxes"] <= 64).all())
                self.assertTrue((target["boxes"][:,2:] > target["boxes"][:,:2]).all())
            dataset.mosaic_enabled = False
            loader = DataLoader(dataset, batch_size=2, num_workers=1, collate_fn=collate_fn,
                                worker_init_fn=seed_worker, persistent_workers=False)
            _, targets = next(iter(loader))
            for target in targets:
                torch.testing.assert_close(target["boxes"], torch.tensor([[20.,20.,44.,44.]]))
            (root / "labels" / "0.txt").write_text("")
            self.assertEqual(read_labels(root / "labels" / "0.txt", 1).shape, (0,5))
            (root / "labels" / "0.txt").write_text("4 .5 .5 .2 .2")
            with self.assertRaisesRegex(ValueError, "class ID"):
                read_labels(root / "labels" / "0.txt", 1)

    def test_coco_perfect_and_empty_predictions(self):
        images = [{"id":0,"height":64,"width":64}]
        annotations = [{"id":1,"image_id":0,"category_id":0,"bbox":[10,10,20,20],"area":400,"iscrowd":0}]
        predictions = [{"image_id":0,"category_id":0,"bbox":[10,10,20,20],"score":.99}]
        result = coco_metrics(images, annotations, predictions, ["object", "absent"], 1000, .25)
        self.assertAlmostEqual(result["map"], 1.)
        self.assertEqual(result["precision"], 1.)
        self.assertEqual(result["recall"], 1.)
        self.assertIsNone(result["per_class_ap"]["absent"])
        result = coco_metrics(images, annotations, [], ["object"], 1000, .25)
        self.assertEqual(result["map"], 0.)

    def test_checkpoint_resume_next_step(self):
        seed_everything(42)
        model = nn.Linear(2,2)
        optimizer = build_optimizer(model, HYP)
        scheduler = build_scheduler(optimizer, HYP, 4, 2)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        ema = ModelEMA(model)
        generator = torch.Generator().manual_seed(42)
        def step():
            optimizer.zero_grad()
            model(torch.randn(2,2)).square().mean().backward()
            optimizer.step()
            ema.update(model)
            scheduler.step()
        step()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            save_checkpoint(path, model, optimizer, scheduler, scaler, ema, 0, .3, 2, {"check":True}, generator)
            checkpoint = torch.load(path, weights_only=True)
            step()
            expected = deepcopy(model.state_dict())
            expected_ema = deepcopy(ema.model.state_dict())
            start, best, bad = restore_checkpoint(checkpoint, model, optimizer, scheduler, scaler, ema, generator)
            self.assertEqual((start,best,bad), (1,.3,2))
            step()
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
            for name, value in ema.model.state_dict().items():
                torch.testing.assert_close(value, expected_ema[name], rtol=0, atol=0)

    def test_final_partial_accumulation(self):
        model = nn.Conv2d(3, 1, 1, bias=False)
        reference = deepcopy(model)
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=.01)
        loader = [(torch.full((1,3,2,2), value), [{"path":"synthetic"}]) for value in (.2,.4,.6)]
        def criterion(output, targets):
            loss = output.square().mean()
            return loss, {"total_loss":loss.item(),"cls_loss":loss.item(),"box_loss":0.,
                          "centerness_loss":0.,"positives":1,"unmatched_gt":0}
        for group in (loader[:2], loader[2:]):
            reference_optimizer.zero_grad()
            for images, targets in group:
                loss, _ = criterion(reference(preprocess(images, torch.device('cpu'))), targets)
                (loss / len(group)).backward()
            reference_optimizer.step()
        args = parse_args(["--epochs","1","--accumulate","2","--workers","0"])
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step:1.)
        progress = MagicMock()
        progress.__iter__.return_value = iter(enumerate(loader))
        with patch("hybrid.train_hybrid.save_batch_preview"), patch("hybrid.train_hybrid.tqdm", return_value=progress):
            metrics = train_one_epoch(model, loader, optimizer, scheduler, scaler, ModelEMA(model), criterion,
                            torch.device('cpu'), False, args, {**HYP,"grad_clip_norm":1000.},
                            0, Path('.'), ["object"])
        torch.testing.assert_close(model.weight, reference.weight, rtol=0, atol=0)
        self.assertEqual(progress.set_postfix.call_count, len(loader))
        final_display = progress.set_postfix.call_args.kwargs
        self.assertAlmostEqual(float(final_display["loss"]), metrics["train_total_loss"], places=3)
        self.assertIn("batch_loss", final_display)


if __name__ == "__main__":
    unittest.main()
