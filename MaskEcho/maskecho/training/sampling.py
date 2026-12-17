"""整周期训练的检查抽样、预训练来源配额和可精确恢复的随机顺序。"""

from __future__ import annotations

import copy

import numpy as np


def training_exam_subset(records, count, seed):
    """各训练折独立打乱，按分位数交错排列。同一检查的所有视频一起保留或排除。"""
    exams = {}
    for row in records:
        if row["split"] != "train" or exams.setdefault(row["exam_id"], row["fold"]) != row["fold"]:
            raise ValueError("Expected training exams assigned to exactly one fold")
    if type(count) is not int or not 1 <= count <= len(exams):
        raise ValueError(f"Expected 1 to {len(exams)} training exams")
    rng = np.random.default_rng(seed)
    ranked = []
    for fold in sorted(set(exams.values())):
        group = sorted(exam for exam, value in exams.items() if value == fold)
        for i, index in enumerate(rng.permutation(len(group))):
            ranked.append(((i + 0.5) / len(group), fold, group[index]))
    chosen = {exam for _, _, exam in sorted(ranked)[:count]}
    return [row for row in records if row["exam_id"] in chosen]


def cycle_order(video_count, updates, rng):
    """每次遍历无放回；小队列按需再遍历，以对齐调度和验证时点。"""
    if not 1 <= video_count <= updates:
        raise ValueError("An epoch must cover every training video")
    order = []
    while len(order) < updates:
        order.extend(rng.permutation(video_count).tolist())
    return order[:updates]


def source_sampling(records):
    """按冻结的合格视频数平方根抽来源，来源内有放回均匀抽视频。"""
    groups = {}
    for index, record in enumerate(records):
        groups.setdefault(record["dataset_id"], []).append(index)
    if not groups:
        raise ValueError("Multisource pretraining has no eligible training samples")
    sources = sorted(groups)
    weights = np.sqrt([len(groups[source]) for source in sources])
    probabilities = weights / weights.sum()
    return sources, groups, probabilities


def next_pretraining_index(sources, groups, probabilities, rng):
    source = sources[int(rng.choice(len(sources), p=probabilities))]
    return source, int(rng.choice(groups[source]))


class SourceQuotaSampler:
    """固定来源配额，来源内无放回轮转；同病例的合成版本交替读取。"""

    def __init__(self, records, steps, rng):
        self.rng = rng
        self.groups = {}
        for index, record in enumerate(records):
            self.groups.setdefault(record["dataset_id"], {}).setdefault(
                record.get("sampling_group", record["id"]), []
            ).append(index)
        self.sources = sorted(self.groups)
        if not self.sources:
            raise ValueError("Quota sampling requires nonempty sources")
        for source in self.sources:
            for group, indices in self.groups[source].items():
                indices.sort(key=lambda i: (records[i].get("variant") != "clean", records[i]["id"]))
                if len(indices) > 1 and (
                    source != "synthetic_camus"
                    or sorted(records[i].get("variant", "") for i in indices) != ["artifact", "clean"]
                ):
                    raise ValueError(f"Unexpected repeated sampling group: {source}/{group}")
        counts = np.array([len(self.groups[source]) for source in self.sources])
        self.probabilities = np.sqrt(counts) / np.sqrt(counts).sum()
        ideal = steps * self.probabilities
        counts = np.floor(ideal).astype(np.int64)
        for index in np.argsort(-(ideal - counts), kind="stable")[: steps - int(counts.sum())]:
            counts[index] += 1
        self.quotas = dict(zip(self.sources, map(int, counts)))
        self.record_count = len(records)
        self.group_count = sum(len(groups) for groups in self.groups.values())
        source_order = np.repeat(np.arange(len(self.sources)), counts)
        rng.shuffle(source_order)
        self.state = dict(
            source_order=source_order.tolist(),
            position=0,
            orders={source: [] for source in self.sources},
            cursors={source: 0 for source in self.sources},
            visits={source: {group: 0 for group in self.groups[source]} for source in self.sources},
            unique_records=0,
            unique_groups=0,
            first_full_coverage_step=None,
        )

    def next(self):
        state = self.state
        if state["position"] >= len(state["source_order"]):
            raise StopIteration("Pretraining source quotas exhausted")
        source = self.sources[state["source_order"][state["position"]]]
        if state["cursors"][source] == len(state["orders"][source]):
            keys = sorted(self.groups[source])
            state["orders"][source] = [keys[i] for i in self.rng.permutation(len(keys))]
            state["cursors"][source] = 0
        group = state["orders"][source][state["cursors"][source]]
        variants = self.groups[source][group]
        index = variants[state["visits"][source][group] % len(variants)]
        state["unique_records"] += int(state["visits"][source][group] < len(variants))
        state["unique_groups"] += int(state["visits"][source][group] == 0)
        state["visits"][source][group] += 1
        state["cursors"][source] += 1
        state["position"] += 1
        if state["unique_records"] == self.record_count and state["first_full_coverage_step"] is None:
            state["first_full_coverage_step"] = state["position"]
        return source, index

    def coverage(self):
        return dict(
            eligible_records=self.record_count,
            eligible_groups=self.group_count,
            unique_records=self.state["unique_records"],
            unique_groups=self.state["unique_groups"],
            complete=self.state["unique_records"] == self.record_count,
            first_full_coverage_step=self.state["first_full_coverage_step"],
        )

    def state_dict(self):
        return copy.deepcopy(self.state)

    def load_state_dict(self, state):
        if (
            len(state["source_order"]) != sum(self.quotas.values())
            or {self.sources[i]: state["source_order"].count(i) for i in range(len(self.sources))}
            != self.quotas
            or set(state["orders"]) != set(self.sources)
        ):
            raise ValueError("Sampling state does not match frozen source quotas")
        records = sum(
            min(state["visits"][source][group], len(indices))
            for source, groups in self.groups.items()
            for group, indices in groups.items()
        )
        groups = sum(value > 0 for visits in state["visits"].values() for value in visits.values())
        if (
            state["unique_records"] != records
            or state["unique_groups"] != groups
            or (records == self.record_count) != (state["first_full_coverage_step"] is not None)
            or (
                state["first_full_coverage_step"] is not None
                and not 1 <= state["first_full_coverage_step"] <= state["position"]
            )
        ):
            raise ValueError("Sampling coverage does not match record visits")
        self.state = copy.deepcopy(state)
