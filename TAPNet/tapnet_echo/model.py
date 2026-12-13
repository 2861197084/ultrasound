"""官方 TAP-Net/Haiku 的训练适配；模型结构和参数命名保持不变。"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
from .data import ROOT

sys.path.insert(0, str(ROOT/"vendor/tapnet"))
import haiku as hk
import jax
import jax.numpy as jnp
import optax
from tapnet.models import tapnet_model
from tapnet.utils import model_utils
from tapnet.utils import optimizers as official_optimizers

jax.config.update("jax_compilation_cache_dir", str(ROOT/".jax_cache"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 1)


def transformed_model(query_chunk_size=32, rematerialize=False):
    def forward(video, query_points, is_training):
        model = tapnet_model.TAPNet(cross_replica_axis=None)
        if rematerialize:
            original = model.tracks_from_cost_volume
            def rematerialized(interp, grid, query, im_shp=None):
                return hk.remat(lambda a, b, c: original(a, b, c, im_shp=im_shp))(interp, grid, query)
            model.tracks_from_cost_volume = rematerialized
        output = model(video, is_training=is_training, query_points=query_points,
                       query_chunk_size=query_chunk_size)
        return dict(tracks=output["tracks"], occlusion=output["occlusion"])
    return hk.transform_with_state(forward)


def load_initial(path):
    # 官方2022 checkpoint pickle含旧路径的优化器状态，源码现迁至utils。
    sys.modules.setdefault("tapnet.optimizers", official_optimizers)
    checkpoint = np.load(path, allow_pickle=True).item()
    if not {"params", "state"} <= checkpoint.keys():
        raise ValueError("Expected official TAP-Net params/state checkpoint")
    return jax.tree.map(jnp.asarray, checkpoint["params"]), jax.tree.map(jnp.asarray, checkpoint["state"])


def save_checkpoint(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".part")
    cpu_value = jax.tree.map(lambda v: np.asarray(v) if isinstance(v, jax.Array) else v, value)
    with temporary.open("wb") as stream:
        pickle.dump(cpu_value, stream, protocol=5)
    temporary.replace(path)


def load_checkpoint(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def frozen(module):
    return any(name in module for name in ("cost_volume_occlusion_1", "cost_volume_occlusion_2", "occlusion_out"))


def make_optimizer(params, config, steps):
    schedule = optax.warmup_cosine_decay_schedule(0, config["learning_rate"], config["warmup_epochs"]*steps,
                                                config["epochs"]*steps, end_value=config["end_learning_rate"])
    labels = hk.data_structures.map(lambda module, name, value: "frozen" if frozen(module) else "train", params)
    # 官方 Adam 先归一化、再加 weight decay；偏置及归一化参数不衰减。
    decay = hk.data_structures.map(official_optimizers._weight_decay_exclude(["b"]), params)
    train = optax.chain(optax.scale_by_adam(b1=.9, b2=.95, eps=1e-8),
                        optax.add_decayed_weights(config["weight_decay"], mask=decay),
                        optax.scale_by_schedule(schedule), optax.scale(-1))
    return optax.multi_transform(dict(train=train, frozen=optax.set_to_zero()), labels), schedule


def make_train_step(model, optimizer):
    def loss(params, state, key, batch):
        output, new_state = model.apply(params, state, key, batch["video"], batch["queries"], True)
        # EchoXFlow 无真实遮挡标签：只优化官方 Huber 位置项，冻结遮挡头。
        position, _, _ = model_utils.tapnet_loss(output["tracks"], output["occlusion"], batch["target"],
            jnp.zeros_like(batch["valid"]), batch["video"].shape, mask=batch["valid"],
            position_loss_weight=.05, occlusion_loss_mask=jnp.zeros_like(batch["valid"]))
        return position, new_state

    @jax.jit
    def step(params, state, opt_state, key, batch):
        (value, new_state), gradients = jax.value_and_grad(loss, has_aux=True)(params, state, key, batch)
        updates, new_opt = optimizer.update(gradients, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_state, new_opt, value, optax.global_norm(gradients)
    return step


def training_batch(sample, rng, config):
    length = len(sample["frames"])
    count = min(length, config["clip_frames"])
    start = int(rng.integers(length-count+1))
    indices = np.arange(start, start+count)
    if rng.random() < config["time_reverse_probability"]:
        indices = indices[::-1]
    frames = sample["frames"][indices].astype(np.float32)/127.5-1
    target = sample["tracks"][indices].copy()
    valid = sample["valid"][indices]
    if rng.random() < config["horizontal_flip_probability"]:
        frames = frames[:, :, ::-1].copy()
        target[..., 0] = 255-target[..., 0]
    if config.get("intensity_augmentation", False):
        frames = np.clip(frames*rng.uniform(.9, 1.1)+rng.uniform(-.1, .1), -1, 1)
    available = np.flatnonzero(valid.sum(0) > 1)
    if not len(available):
        raise ValueError(f"No supervised trajectories: {sample['id']}")
    # 官方 Kubric 原生 256 查询预算；有限真实轨迹可由不同查询时刻重复采样。
    selected = rng.choice(available, config["train_queries"], replace=len(available) < config["train_queries"])
    target, valid = target[:, selected], valid[:, selected]
    target = np.where(valid[..., None], target, 0)
    query_times = np.asarray([rng.choice(np.flatnonzero(valid[:, n])) for n in range(len(selected))])
    query_xy = target[query_times, np.arange(len(selected))]
    # TAP-Net raster 坐标以像素边角为原点，因此原生中心 0..255 加 0.5。
    queries = np.concatenate([query_times[:, None], query_xy[:, ::-1]+.5], axis=-1).astype(np.float32)
    return dict(video=np.repeat(frames[None, ..., None], 3, axis=-1), queries=queries[None],
                target=(target.transpose(1, 0, 2)[None]+.5), valid=valid.T[None].astype(np.float32)), dict(
                    frames=count, queried_trajectories=len(selected), unique_points=len(np.unique(selected)),
                    supervised_positions=int(valid.sum()), start_frame=start)


class Predictor:
    def __init__(self, params, state, query_chunk_size=16):
        self.params, self.state = jax.device_put((params, state))
        model = transformed_model(query_chunk_size)
        self.forward = jax.jit(lambda params, state, video, queries:
                              model.apply(params, state, None, video, queries, False)[0]["tracks"])

    def __call__(self, frames, query_xy):
        video = np.repeat((frames.astype(np.float32)/127.5-1)[None, ..., None], 3, axis=-1)
        queries = np.concatenate([np.zeros((len(query_xy), 1), np.float32), query_xy[:, ::-1]+.5], -1)[None]
        result = self.forward(self.params, self.state, video, queries)
        return np.asarray(result)[0].transpose(1, 0, 2)-.5


def memory_statistics():
    return {device.platform+":"+str(device.id): device.memory_stats() for device in jax.devices()}
