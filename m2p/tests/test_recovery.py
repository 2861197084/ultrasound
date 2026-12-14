import csv
import json
from pathlib import Path

import m2p_lab
import pytest
import torch
from torch.utils.data import Dataset

from m2p_lab import recovery, training, runtime


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Module()
        self.layer.b = torch.nn.Parameter(torch.tensor([0.2]))


class IndexedPairs(Dataset):
    def __len__(self):
        return 16

    def __getitem__(self, index):
        return {"image0": torch.tensor([index], dtype=torch.float32)}


def test_best_recovery_preserves_original_logs_and_checkpoint(tmp_path, monkeypatch):
    cfg = {"reserve_gib": 35, "artifact_budget_gib": 2}
    fields = ["step", "seconds", "total"]
    with (tmp_path / "training.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        writer.writerows(dict(step=i, seconds=i*.4, total=.5) for i in range(1, 7))
        f.write("7,2.8,")  # 中断时只写了一部分的末行，归档保留，不能计入完成步数。
    original = (tmp_path / "training.csv").read_bytes()
    (tmp_path / "validation.jsonl").write_text(''.join(json.dumps(dict(step=i, total=1.0 if i == 3 else 2.0))+'\n' for i in [3, 6]))
    torch.save(dict(step=3, adapter={"layer.b": torch.tensor([.2])}, config=cfg,
                    provenance={"test": True}, validation={"total": 1.0}), tmp_path / "best.pt")
    checkpoint = (tmp_path / "best.pt").read_bytes()
    monkeypatch.setattr(recovery, "event", lambda *a, **k: None)
    monkeypatch.setattr(recovery, "guard_disk", lambda *a: None)
    _, result = recovery.prepare_best_resume(tmp_path, cfg, 8)
    assert (Path(result["archive"]) / "training.csv").read_bytes() == original
    assert (tmp_path / "best.pt").read_bytes() == checkpoint
    assert list(tmp_path.rglob("*.pt")) == [tmp_path / "best.pt"]
    with (tmp_path / "training.csv").open() as f:
        assert [int(r["step"]) for r in csv.DictReader(f)] == [1, 2, 3]
    assert [json.loads(line)["step"] for line in (tmp_path / "validation.jsonl").read_text().splitlines()] == [3]
    assert result["discarded_updates"] == 3
    assert result["discarded_compute_seconds"] == pytest.approx(1.2)
    assert not result["exact_resume"]


@pytest.mark.parametrize("damaged", ["2,0.8", "2,0.8,0.3,extra"])
def test_recovery_rejects_corrupt_interior_rows_before_changing_files(tmp_path, damaged):
    cfg = {"reserve_gib": 35, "artifact_budget_gib": 2}
    path = tmp_path / "training.csv"
    original = f"step,seconds,total\n1,0.4,0.5\n{damaged}\n3,1.2,0.2\n"
    path.write_text(original)
    torch.save(dict(step=1, adapter={"layer.b": torch.tensor([.2])}, config=cfg), tmp_path / "best.pt")
    with pytest.raises(RuntimeError, match="Malformed training history"):
        recovery.prepare_best_resume(tmp_path, cfg, 8)
    assert path.read_text() == original
    assert not (tmp_path / "segments").exists()


@pytest.mark.parametrize("start, expected_rates", [(3, [.01, .01, .001, .001, .001]), (6, [.001, .001])])
def test_recovery_uses_correct_data_cursor_lr_and_keeps_better_checkpoint(tmp_path, monkeypatch, start, expected_rates):
    cfg = dict(learning_rate=.01, weight_decay=0, decay_step=5, decay_factor=.1,
               effective_batch=2, micro_batch=2, loader_workers=0, log_every=1)
    run = tmp_path / "natural"; run.mkdir()
    fields = ['step','seconds','step_seconds','lr','micro_batch','total','lsc','mlc','mbc','foreground_mass']
    with (run / "training.csv").open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for i in range(1, start+1):
            row = dict.fromkeys(fields, 1); row.update(step=i, seconds=i*.4); writer.writerow(row)
    checkpoint = run / "best.pt"; checkpoint.write_bytes(b'prior best must stay unchanged')
    info = dict(restored_step=start, lineage_seconds_before_resume=start*.4, previous_compute_seconds=4,
                checkpoint_validation={"total": 1.0}, discarded_updates=10-start)
    model, teacher = TinyModel(), TinyModel()
    seen, rates = [], []
    def step(model, teacher, optimizer, batch, micro):
        seen.extend(batch['image0'][:,0].tolist()); rates.append(optimizer.param_groups[0]['lr'])
        optimizer.zero_grad(); model.layer.b.square().sum().backward(); optimizer.step()
        return dict(total=2.,lsc=1.,mlc=1.,mbc=1.,foreground_mass=.5), micro
    monkeypatch.setattr(runtime, 'RUN', tmp_path)
    monkeypatch.setattr(training, 'accumulated_step', step)
    monkeypatch.setattr(training, 'validate', lambda *a: {'total': 2.0})
    monkeypatch.setattr(training, 'guard_disk', lambda *a: None)
    monkeypatch.setattr(training, 'event', lambda *a, **k: None)
    monkeypatch.setattr(training, 'status', lambda *a, **k: None)
    monkeypatch.setattr(training, 'save_best', lambda *a, **k: pytest.fail('Worse validation must not overwrite best'))
    result = training.train(model, teacher, IndexedPairs(), IndexedPairs(), cfg, 'natural', 8, 2, {}, recovery=info)
    assert seen == list(range(start*2, 16))
    assert rates == pytest.approx(expected_rates)
    with (run / "training.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r['step']) for r in rows] == list(range(1, 9))
    assert all(float(r['seconds']) >= start*.4 for r in rows[start:])
    assert result['steps'] == 8 and result['updates_this_segment'] == 8-start
    assert result['actual_compute_updates'] == 18-start
    assert not result['exact_uninterrupted_run']
    assert checkpoint.read_bytes() == b'prior best must stay unchanged'


def test_cycle_checkpoint_selection_uses_isolated_point_validation(tmp_path,monkeypatch):
    cfg=dict(learning_rate=.01,weight_decay=0,decay_step=5,decay_factor=.1,
             effective_batch=2,micro_batch=2,loader_workers=0,log_every=1)
    model,teacher=TinyModel(),TinyModel()
    weak=iter([1.,2.]);point=iter([3.,2.]);saved=[]
    def step(model,teacher,optimizer,batch,micro):
        optimizer.zero_grad();model.layer.b.square().sum().backward();optimizer.step()
        return dict(total=1.),micro
    monkeypatch.setattr(runtime,'RUN',tmp_path)
    monkeypatch.setattr(training,'accumulated_step',step)
    monkeypatch.setattr(training,'validate',lambda *a:{'total':next(weak)})
    monkeypatch.setattr(training,'guard_disk',lambda *a:None)
    monkeypatch.setattr(training,'event',lambda *a,**k:None)
    monkeypatch.setattr(training,'status',lambda *a,**k:None)
    monkeypatch.setattr(training,'save_best',lambda model,path,cfg,step,metrics,provenance:saved.append((step,dict(metrics))))
    result=training.train(model,teacher,IndexedPairs(),IndexedPairs(),cfg,'echoxflow',2,1,{},point_validation=lambda:next(point))
    assert [step for step,_ in saved]==[1,2]
    assert saved[-1][1]=={'total':2.,'point_epe_mm':2.}
    assert result['selection_metric']=='point_epe_mm' and result['best_validation']==2.


def test_plateau_requires_minimum_training_decay_and_post_decay_budget():
    cfg = dict(decay_step=110000, early_stopping=dict(min_delta_mm=.005, patience=8,
               min_steps=10000, min_steps_after_decay=5000))
    control = training.PlateauStopping(cfg)
    for step in range(500, 14000, 500):
        assert control.observe(step, 2.) is None
    assert control.observe(14000, 2.) == "reduce_lr"
    assert control.state["bad_validations"] == 0
    for step in range(14500, 19000, 500):
        assert control.observe(step, 2.) is None
    assert control.observe(19000, 2.) == "early_stopping"
    fresh = training.PlateauStopping(cfg)
    assert fresh.observe(109500, 2.) is None
    assert fresh.observe(110000, 1.) == "reduce_lr"  # forced latest decay even while improving
    improved = training.PlateauStopping(cfg)
    assert improved.observe(500, 2.) is None
    assert improved.observe(1000, 1.995) is None
    assert improved.state["bad_validations"] == 0


def test_full_resume_replays_samples_rng_optimizer_and_best(tmp_path, monkeypatch):
    import random
    import numpy as np
    cfg = dict(seed=7, learning_rate=.01, weight_decay=0, decay_step=100, decay_factor=.1,
               effective_batch=2, micro_batch=2, loader_workers=0, log_every=1,
               early_stopping=dict(min_delta_mm=.005, patience=8, min_steps=100, min_steps_after_decay=20))
    class Model(TinyModel):
        def adapter_state(self):
            return {k: v.detach().cpu().clone() for k, v in self.named_parameters()}
        def load_adapter(self, state):
            self.load_state_dict(state)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(runtime, "guard_disk", lambda *a: None)
    monkeypatch.setattr(recovery, "guard_disk", lambda *a: None)
    monkeypatch.setattr(training, "guard_disk", lambda *a: None)
    monkeypatch.setattr(training, "validate", lambda *a: {"total": 1.})
    interrupted, samples = [False], []
    def update(model, teacher, optimizer, batch, micro):
        indices = batch["image0"][:, 0].tolist()
        if interrupted[0] and indices[0] == 8:
            raise RuntimeError("simulated interruption")
        samples.extend(indices)
        optimizer.zero_grad()
        noise = torch.rand(()) + np.random.rand() + random.random()
        ((model.layer.b - noise)**2).sum().backward()
        optimizer.step()
        return dict(total=float(noise)), micro
    monkeypatch.setattr(training, "accumulated_step", update)
    def run(path, resumed=None, info=None):
        monkeypatch.setattr(runtime, "RUN", path)
        runtime.seed_everything(7)
        model, teacher = Model(), Model()
        result = training.train(model, teacher, IndexedPairs(), IndexedPairs(), cfg, "natural", 8, 2, {},
                                point_validation=lambda: float(model.layer.b.detach().square().sum()),
                                recovery=info, resume_state=resumed)
        return model, result
    expected, _ = run(tmp_path / "continuous")
    expected_samples = samples.copy()
    samples.clear(); interrupted[0] = True
    with pytest.raises(RuntimeError, match="simulated"):
        run(tmp_path / "resumed")
    saved, info = recovery.prepare_last_resume(tmp_path / "resumed/natural", cfg, 8)
    assert saved["step"] == 4 and info["exact_resume"]
    interrupted[0] = False
    actual, result = run(tmp_path / "resumed", saved, info)
    assert samples == expected_samples
    assert torch.equal(actual.layer.b, expected.layer.b)
    assert result["steps"] == 8 and result["stop_reason"] == "maximum_updates"
    continuous = torch.load(tmp_path / "continuous/natural/last.pt", weights_only=True)
    resumed = torch.load(tmp_path / "resumed/natural/last.pt", weights_only=True)
    assert continuous["controller"] == resumed["controller"]
    assert continuous["best_score"] == resumed["best_score"]
    assert continuous["best_step"] == resumed["best_step"]
    assert torch.equal(continuous["rng"]["torch"], resumed["rng"]["torch"])
    for key in ("exp_avg", "exp_avg_sq", "step"):
        assert torch.equal(continuous["optimizer"]["state"][0][key], resumed["optimizer"]["state"][0][key])
    cfg["early_stopping"] = dict(min_delta_mm=.005, patience=1, min_steps=2, min_steps_after_decay=2)
    monkeypatch.setattr(runtime, "RUN", tmp_path / "early")
    model, teacher = Model(), Model()
    stopped = training.train(model, teacher, IndexedPairs(), IndexedPairs(), cfg, "natural", 8, 2, {},
                             point_validation=lambda: 2.)
    assert stopped["steps"] == 6 and stopped["maximum_steps"] == 8
    assert stopped["stop_reason"] == "early_stopping"
    terminal = torch.load(tmp_path / "early/natural/last.pt", weights_only=True)
    assert terminal["step"] == 6 and terminal["controller"]["decay_step"] == 4
