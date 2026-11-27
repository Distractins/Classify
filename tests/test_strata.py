import unittest
import torch
from network.strata import ScaleFusion
from src.stage1_train_8cls.train_wsi_baseline import build_model, PROJECT


class STRATATests(unittest.TestCase):
    def test_mean_fusion_and_equal_descriptors(self):
        a = torch.randn(2, 16, 7, 7)
        torch.testing.assert_close(ScaleFusion(16, False)([a, a, a]), a)
        torch.testing.assert_close(ScaleFusion(16, True)([a, a, a]), a)

    def test_real_224_features_gradients_restore_and_baseline_path(self):
        torch.set_num_threads(1)
        for variant in ("strata", "strata_mean"):
            model = build_model("efficientnet_b0", PROJECT, pretrained=False, enhancer=variant)
            shapes = []
            handles = [stage.register_forward_hook(lambda m, a, b: shapes.append(tuple(b.shape[1:])))
                       for stage in model.laterals]
            images = torch.randn(2, 3, 224, 224)
            output = model(images)
            for handle in handles:
                handle.remove()
            self.assertEqual(shapes, [(128, 28, 28), (128, 14, 14), (128, 7, 7)])
            self.assertEqual(output.shape, (2, 8))
            torch.nn.functional.cross_entropy(output, torch.tensor([4, 6])).backward()
            for component in (model.features, model.laterals, model.refine, model.project, model.classifier):
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in component.parameters()))
            if variant == "strata":
                self.assertGreater(model.fusion.selector[-1].weight.grad.abs().sum().item(), 0)
            restored = build_model("efficientnet_b0", PROJECT, pretrained=False, enhancer=variant)
            restored.load_state_dict(model.state_dict(), strict=True)
            model.eval()
            restored.eval()
            with torch.no_grad():
                torch.testing.assert_close(model(images), restored(images))
                model.scale.zero_()
                torch.testing.assert_close(model(images), model.classifier(model.features(images).mean((-2, -1))))
