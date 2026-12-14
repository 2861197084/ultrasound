"""读取单层模型配置引用，保留检查点所需的扁平参数。"""

from __future__ import annotations

import json

from maskecho.utils.experiment import ROOT


def load_training_config(path):
    """相对配置文件定位模型参数。相同参数只能在一处声明。"""
    path = ROOT / path
    cfg = json.loads(path.read_text())
    reference = cfg.pop("model_config", None)
    if reference is None:
        return cfg
    model = json.loads((path.parent / reference).read_text())
    conflicts = model.keys() & cfg.keys()
    if conflicts or "model_config" in model:
        raise ValueError(f"Conflicting or nested model configuration: {sorted(conflicts)}")
    return {**cfg, **model}
