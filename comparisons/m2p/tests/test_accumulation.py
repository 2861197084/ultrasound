"""用固定的教师和可微小模型检查式 (7) 与不等长分批的等价性。"""

from contextlib import nullcontext
import unittest
from unittest.mock import patch

import torch

from m2p_lab.model import objective, teacher_targets
from m2p_lab.training import accumulated_step


class PointModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.shift = torch.nn.Parameter(torch.tensor(0.25))
        self.config = dict(top_matches=3, huber_delta=1.0, mlc_threshold=0.5, epsilon=1e-6,
                           loss_weights=[0.02, 0.5, 10.0])

    def predict_pair(self, image0, image1, queries):
        scale = 1 + image0[:, :1, :1, :1].reshape(-1, 1, 1)
        xy = queries + self.shift * scale * queries.new_tensor([1., 0.3])
        logits = self.shift * queries.new_tensor([1., 0., -0.5, 0.3])
        probabilities = logits.softmax(-1).reshape(1, 1, 2, 2).expand(len(queries), queries.shape[1], 2, 2)
        return xy, probabilities, None


class GridTeacher:
    def features(self, images):
        # 四个正交特征让正常组各自匹配到所在网格。全零图像的相关图最大值都在第一格。
        grid = torch.eye(4).reshape(1, 4, 2, 2)
        return grid * images


def example_batch():
    queries = torch.tensor([[[7., 7.], [21., 7.], [7., 21.], [21., 21.]],
                            [[7., 9.], [8., 9.], [9., 9.], [8., 10.]]]).repeat(5, 1, 1, 1)
    yy, xx = torch.meshgrid(torch.arange(28), torch.arange(28), indexing="ij")
    mask = torch.zeros(5, 28, 28)
    mask[:, :14, :14] = 1
    return dict(image0=torch.arange(5.).reshape(5, 1, 1, 1), image1=torch.ones(5, 1, 1, 1),
                queries=queries, mask1=mask, distance0=(2 + 0.05 * xx + 0.08 * yy).repeat(5, 1, 1),
                distance1=(3 + 0.07 * xx + 0.01 * yy).repeat(5, 1, 1))


class AccumulationTests(unittest.TestCase):
    def test_objective_uses_every_match_including_collapsed_groups(self):
        model, teacher, batch = PointModel(), GridTeacher(), example_batch()
        with patch("torch.autocast", lambda *args, **kwargs: nullcontext()):
            pseudo = teacher_targets(teacher, batch, model.config)
            loss, metrics = objective(model, teacher, batch)
        expected = torch.full_like(batch["queries"], 7.)
        expected[1:, 0] = batch["queries"][1:, 0]
        torch.testing.assert_close(pseudo, expected)
        # 独立写出逐坐标 Huber 公式，分母是 5 个样本 × 2 组 × 4 点。
        predicted, _, _ = model.predict_pair(batch["image0"], batch["image1"], batch["queries"].flatten(1, 2))
        error = (predicted.reshape_as(expected) - expected).abs()
        huber = torch.where(error <= 1, error.square() / 2, error - 0.5)
        torch.testing.assert_close(metrics["lsc"], huber.sum() / 40)
        self.assertGreater(float(metrics["lsc"]), 0)
        torch.testing.assert_close(loss.detach(), 0.02 * metrics["lsc"] + 0.5 * metrics["mlc"] + 10 * metrics["mbc"])

    def test_partial_micro_batches_match_all_losses_gradients_and_update(self):
        full, teacher, batch = PointModel(), GridTeacher(), example_batch()
        optimizer = torch.optim.SGD(full.parameters(), lr=0.01)
        with patch("torch.autocast", lambda *args, **kwargs: nullcontext()):
            loss, expected = objective(full, teacher, batch)
            loss.backward()
            expected_gradient = full.shift.grad.clone()
            optimizer.step()
            for micro in (1, 2, 3, 5):
                with self.subTest(micro=micro):
                    model = PointModel()
                    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                    with patch("m2p_lab.training.gpu_batch", lambda value: value):
                        metrics, used = accumulated_step(model, teacher, optimizer, batch, micro)
                    self.assertEqual(used, micro)
                    torch.testing.assert_close(model.shift.grad, expected_gradient, atol=1e-6, rtol=1e-5)
                    torch.testing.assert_close(model.shift, full.shift, atol=1e-6, rtol=1e-5)
                    for name, value in expected.items():
                        self.assertAlmostEqual(metrics[name], float(value), places=5)


if __name__ == "__main__":
    unittest.main()
