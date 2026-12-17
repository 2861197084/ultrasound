"""只覆盖本次实验的坐标、监督、累积和恢复风险。"""
import json
import math
from pathlib import Path
import tempfile
import types
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from echoxflow import align_timestamps, EchoXFlowDataset, save_npz
from models.net import ECHOTRACKER2
from utils.evaluate import compute_reference_metrics
from utils.saverloader import load_echo_checkpoint
from utils.utils_ import fetch_optimizer


class Refiner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.offsets = torch.nn.Parameter(torch.arange(1., 5.))

    def forward(self, video, query, return_iterations=False):
        self.last_query = query.detach()
        base = query[..., [2, 1]][:, :, None].expand(-1, -1, video.shape[1], -1)
        iterations = base[None] + self.offsets[:, None, None, None, None]
        return {"tracks": iterations[-1], "iterations": iterations}


def wrapper(model):
    result = ECHOTRACKER2.__new__(ECHOTRACKER2)
    result.model, result.device, result.device_ids = model, "cpu", [0]
    return result


class ProtocolTests(unittest.TestCase):
    def test_timestamp_collision_gap_and_failure(self):
        fi, ci, tolerance, errors = align_timestamps(
            np.array([.01, .04, .2, .4]), np.array([0., .1, .2, .3, .4]))
        np.testing.assert_array_equal(fi, np.arange(5))
        np.testing.assert_array_equal(ci, [0, -1, 2, -1, 3])
        self.assertAlmostEqual(tolerance, .050001)
        with self.assertRaises(ValueError):
            align_timestamps(np.array([0., .7]), np.array([0., .1, .2]))
        with self.assertRaises(ValueError):
            align_timestamps(np.array([0., 0.]), np.array([0., .1]))

    def test_metrics_norms_boundaries_query_and_masks(self):
        reference = np.zeros((3, 2, 2))
        prediction = reference.copy()
        prediction[0] = 999  # 查询帧不能进入误差统计。
        prediction[1:, 0] = (1, 1)
        prediction[1:, 1] = 999
        valid = np.ones((3, 2), dtype=bool)
        valid[1:, 1] = False
        metrics = compute_reference_metrics(reference, prediction, valid)
        self.assertEqual(metrics["l1_delta_2"], 0)
        self.assertEqual(metrics["l2_delta_2"], 100)
        self.assertEqual(metrics["l1_delta_4"], 100)
        self.assertEqual(metrics["l1_mte"], 2)
        self.assertAlmostEqual(metrics["l2_mte"], math.sqrt(2))
        exact = compute_reference_metrics(reference, reference, valid)
        self.assertEqual(exact["l1_davg_1_2_4"], 100)
        self.assertEqual(exact["l1_mte"], 0)

    def test_cycle_metrics_common_physical_scale_and_both_norms(self):
        from utils.evaluate import cycle_point_metrics
        ref = np.zeros((3,2,2),np.float64)
        pred = ref.copy()
        pred[0] = 99
        pred[1:,0] = [.003,.004]
        pred[1:,1] = [0,.002]
        result = cycle_point_metrics(pred,ref,np.ones((3,2),bool),[2,2],1,[0,1,2],.256)
        self.assertAlmostEqual(result["epe_mm"],3.5)
        self.assertAlmostEqual(result["l1_mte"],4.5)
        self.assertEqual(result["l1_delta_2"],0)
        self.assertEqual(result["l2_delta_2"],0)
        self.assertEqual(result["l1_delta_4"],.5)
        self.assertEqual(result["l2_delta_4"],.5)
        self.assertEqual(result["l2_delta_8"],1)

    def test_hmc_border_hole_and_directional_assd(self):
        from evaluate_external import contour_queries, rasterize, region_scores
        reference = np.zeros((224, 224), bool)
        reference[:82, :82] = True
        reference[10:40, 10:40] = False
        points, lengths = contour_queries(reference)
        np.testing.assert_array_equal(lengths, [128, 16])
        np.testing.assert_array_equal(rasterize(points, lengths), reference)
        sparse = np.zeros_like(reference)
        sparse[0, 0] = True
        pair = sparse.copy()
        pair[3, 4] = True
        # 两方向均值分别为 0 和 2.5，不能合并边界点后加权。
        self.assertEqual(region_scores(sparse, pair), (2/3, 1.25, 0))
        self.assertEqual(region_scores(np.zeros_like(pair), pair), (0., 223 * math.sqrt(2), 1))

    def test_external_query_transform_and_reference_validity(self):
        from evaluate_external import point_scores, track
        model = Refiner()
        images = np.zeros((3, 256, 256), dtype=np.uint8)
        points = np.array([[55.75, 111.5]])
        tracks = track(wrapper(model), images, points, 0., 223)
        torch.testing.assert_close(model.last_query[0, 0], torch.tensor([0., 127.5, 63.75]))
        np.testing.assert_array_equal(tracks[0], points)
        np.testing.assert_allclose(tracks[1], points + 4 * (223/255), atol=1e-5)
        reference = np.zeros((3, 3, 2))
        prediction = np.full_like(reference, 100.)
        prediction[1, 0], prediction[2, 1] = (2, 0), (0, 4)
        valid = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]], bool)
        self.assertEqual(point_scores(prediction, reference, valid),
                         dict(epe_mm=3., sdr_2_mm=.5, sdr_3_mm=.5, sdr_4_mm=1.))

    def test_simulation_padding_and_missing_points_in_other_layers(self):
        from io import BytesIO
        from scipy.io import savemat
        from evaluate_external import alessandrini_clip
        mesh = np.zeros((180, 3, 3))
        mesh[1:3, :, 1] = np.nan
        mesh[73, 0, 1] = 1.5
        data = BytesIO()
        savemat(data, dict(im_sim=np.full((5, 3, 3), 85, np.uint8), X_gt=mesh,
                           info=dict(x=[-1., 0., 1.], y=np.arange(5.))))
        archive = types.SimpleNamespace(read=lambda name: data.getvalue())
        frames, ref, valid, ids, origin, side = alessandrini_clip(archive, ["clip.mat"], 5)
        np.testing.assert_array_equal(ids, np.arange(72, 108))
        np.testing.assert_array_equal(origin, [-2., 0.])
        np.testing.assert_array_equal(frames[0, 0], [0, 85, 85, 85, 0])
        self.assertEqual(side, 4.)
        self.assertTrue(np.isfinite(ref).all())
        self.assertFalse(valid[1, 1])
        self.assertEqual(valid[1:].sum(), 71)

    def test_augmentation_keeps_frames_coordinates_and_masks_aligned(self):
        with tempfile.TemporaryDirectory() as folder:
            frames = np.zeros((3, 256, 256), dtype=np.uint8)
            frames[:, 1, 2] = [1, 2, 3]
            xy = np.tile(np.array([[[2., 1.]]], dtype=np.float32), (3, 1, 1))
            valid = np.array([[True], [False], [True]])
            save_npz(Path(folder) / "prepared/a.npz", frames=frames, trajs=xy, valid=valid)
            cfg = dict(output=folder, seed=12, clip_frames=36,
                       time_reverse_probability=1., horizontal_flip_probability=1.)
            ds = EchoXFlowDataset([dict(path="a.npz")], cfg, training=True)
            images, coords, mask = ds[0]
            np.testing.assert_array_equal(images[:, 1, 253, 0], [3, 2, 1])
            np.testing.assert_allclose(coords[..., 0] * 255, 253)
            np.testing.assert_allclose(coords[..., 1] * 255, 1)
            np.testing.assert_array_equal(mask, valid[::-1])

    def test_query_axes_four_iteration_gradients_and_invalid_targets(self):
        model = Refiner()
        w = wrapper(model)
        video = torch.zeros(1, 5, 16, 32, 3)
        reference = torch.tensor([.1, .2]).expand(1, 5, 3, 2).clone()
        valid = torch.ones(1, 5, 3, dtype=torch.bool)
        valid[0, 1, 1] = False
        valid[0, 3, 0] = False
        reference[0, 3, 0] = float('nan')
        loss = w.supervised_loss(video, reference, valid, q_frame=1, max_points=40)
        loss.backward()
        self.assertEqual(tuple(model.last_query.shape), (1, 2, 3))
        torch.testing.assert_close(model.last_query[0, 0], torch.tensor([1., 3., 3.1]))
        expected_gradient = torch.tensor([.8**3, .8**2, .8, 1.]) / 4
        torch.testing.assert_close(model.offsets.grad, expected_gradient)
        self.assertTrue(torch.isfinite(loss))
        points = torch.tensor([[[1., .1, .2]]])
        original = points.clone()
        w.infer(video, points)
        torch.testing.assert_close(points, original)

    def test_cycle_selects_physical_epe_with_native_loss_unchanged(self):
        model = torch.nn.Linear(1,1,bias=False)
        w=wrapper(model)
        w.supervised_loss=types.MethodType(lambda self,frames,*args:self.model.weight.square().sum(),w)
        data=torch.ones((2,1))
        loader=DataLoader(TensorDataset(data,data,data),batch_size=1,generator=torch.Generator().manual_seed(0))
        values=iter([dict(epe_mm=3.,l1_davg_1_2_4=.9,l1_mte=1.),dict(epe_mm=2.,l1_davg_1_2_4=.1,l1_mte=4.)])
        with tempfile.TemporaryDirectory() as folder:
            w.train({'train':loader},dataset_size={'train':2},log_dir=folder+'/log',ckpt_path=folder+'/ckpt',epochs=2,
                    validation_fn=lambda:next(values),metadata={'model_selection':'validation_middle_wall_epe_mm'})
            checkpoint=load_echo_checkpoint(folder+'/ckpt/best.pth',w.model)
            self.assertEqual(checkpoint['epoch'],2)
            self.assertEqual(checkpoint['best_score'],[-2.,0.])

    def test_accumulation_tail_scheduler_and_epoch_resume(self):
        def build():
            model = torch.nn.Linear(1, 1, bias=False)
            torch.nn.init.ones_(model.weight)
            w = wrapper(model)
            w.supervised_loss = types.MethodType(
                lambda self, frames, *unused: self.model.weight.sum() * frames.float().mean(), w)
            samples = torch.arange(1., 7.).reshape(6, 1)
            loader = DataLoader(TensorDataset(samples, samples, samples), batch_size=1,
                                generator=torch.Generator().manual_seed(17))
            return w, loader

        metrics = {"l1_davg_1_2_4": 50., "l1_mte": 2.}
        with tempfile.TemporaryDirectory() as folder:
            args = dict(dataset_size={"train": 6}, epochs=2, lr=.01, weight_decay=0.,
                        accumulation_steps=4, grad_clip=100.)
            full, loader = build()
            full.train({"train": loader}, log_dir=folder + "/full/log",
                       ckpt_path=folder + "/full/ckpt", validation_fn=lambda: metrics, **args)
            # 独立验证每组平均梯度，尾组有两个样本，不能仍除以四。
            manual = torch.nn.Parameter(torch.ones(1))
            opt, sch = fetch_optimizer(.01, 0., 1e-8, 2, 2, [manual])
            for gradient in (2.5, 5.5, 2.5, 5.5):
                manual.grad = torch.tensor([gradient])
                opt.step()
                sch.step()
            torch.testing.assert_close(full.model.weight.flatten(), manual)
            interrupted, loader = build()
            calls = []
            def validation():
                calls.append(1)
                if len(calls) == 2:
                    raise RuntimeError("simulated interruption")
                return metrics
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                interrupted.train({"train": loader}, log_dir=folder + "/resume/log",
                                  ckpt_path=folder + "/resume/ckpt", validation_fn=validation, **args)
            resumed, loader = build()
            resumed.train({"train": loader}, log_dir=folder + "/resume/log",
                          ckpt_path=folder + "/resume/ckpt", validation_fn=lambda: metrics,
                          resume=folder + "/resume/ckpt/latest.pth", **args)
            checkpoint = load_echo_checkpoint(folder + "/resume/ckpt/latest.pth", resumed.model)
            self.assertEqual(checkpoint["global_step"], 4)
            self.assertEqual(checkpoint["scheduler_state_dict"]["last_epoch"], 4)
            torch.testing.assert_close(resumed.model.weight, full.model.weight)
            history = [json.loads(x) for x in Path(folder + "/resume/log/history.jsonl").read_text().splitlines()]
            self.assertEqual([x["epoch"] for x in history], [1, 2])


if __name__ == "__main__":
    unittest.main()
