""" 
Created on Wednesday Dec 06 2023
@author: Azad Md Abulkalam
@location: ISB, NTNU

Evaluation metrices for point-tracking.
"""
import numpy as np
from typing import Mapping


def compute_reference_metrics(reference, prediction, valid, query_frame=0):
    """单视频软件参考轨迹指标；输入为像素 xy、[T,N,2] 和 [T,N]。

    阈值严格使用 <，输出百分比；MTE 为每点时间中位数的点均值。
    valid 是参考有效性，不能用来声称模型预测了可见性。
    """
    reference = np.asarray(reference)
    prediction = np.asarray(prediction)
    valid = np.asarray(valid, dtype=bool).copy()
    if reference.shape != prediction.shape or reference.shape[:-1] != valid.shape:
        raise ValueError("Reference/prediction/mask shapes must be [T,N,2], [T,N]")
    if reference.ndim != 3 or reference.shape[-1] != 2:
        raise ValueError("Expected [T,N,2] xy trajectories")
    if not 0 <= query_frame < len(reference):
        raise ValueError("Query frame outside the sequence")
    valid[query_frame] = False
    if not valid.any():
        raise ValueError("No reference positions remain after excluding the query")
    if not np.isfinite(reference[valid]).all() or not np.isfinite(prediction).all():
        raise ValueError("Nonfinite reference or predicted trajectory")
    delta = np.where(valid[..., None], prediction - reference, 0.0)
    result = {"valid_positions": int(valid.sum()), "query_points": int(valid.shape[1])}
    for norm, distance in (("l1", np.abs(delta).sum(-1)),
                           ("l2", np.linalg.norm(delta, axis=-1))):
        thresholds = (1, 2, 4) if norm == "l1" else (1, 2, 4, 8, 16)
        for threshold in thresholds:
            result[f"{norm}_delta_{threshold}"] = float((distance[valid] < threshold).mean() * 100)
        result[f"{norm}_davg_1_2_4"] = float(np.mean([result[f"{norm}_delta_{x}"] for x in (1, 2, 4)]))
        per_point = [np.median(distance[valid[:, p], p]) for p in range(valid.shape[1]) if valid[:, p].any()]
        result[f"{norm}_mte"] = float(np.mean(per_point))
        result[f"{norm}_mean_error"] = float(distance[valid].mean())
    result["l2_davg_1_2_4_8_16"] = float(np.mean([result[f"l2_delta_{x}"] for x in (1, 2, 4, 8, 16)]))
    return result





def compute_metrics(query_points, trajs_g, visibs_g, trajs_e, visibs_e, first=True, framewise=False):
    """ Compute point tracking evaluation metrics for a given batch of samples

    Args:
        query_points (ndarray): (B, N, 2) -> (x, y) -> [0.0, 1.0], considering all query points are in the first frame
        trajs_g (ndarray): (B, N, S, 2) -> (x, y) -> [0.0, 1.0]
        visibs_g (ndarray): (B, N, S) -> True or False
        trajs_e (ndarray): same as trajs_g
        visibs_e (ndarray): same as visibs_g

    Returns:
        Dict with the following keys:
        
        occlusion_accuracy: Accuracy at predicting occlusion.
        pts_within_{x} for x in [1, 2, 4, 8, 16]: Fraction of points predicted to be within the given pixel threshold, ignoring occlusion
        prediction.
        jaccard_{x} for x in [1, 2, 4, 8, 16]: Jaccard metric for the given threshold 
        average_pts_within_thresh: average across pts_within_{x}
        average_jaccard: average across jaccard_{x}
        median_traj_error: Median Trajectory Error (same as in PIPs++)
        survival: Survival rate (same as in PIPs++)
    """   
    #scale factor to be compatible with TAP-Vid metrics computation
    s = 256.0 # both the height and width are 256.0
    

    #retrieving ground-truth occlusion from visibility and adding a batch dimension
    gt_occluded = np.logical_not(visibs_g)
    pd_occluded = np.logical_not(visibs_e)
    
    #scaling to conform with TAP-Vid 256x256
    gt_tracks = trajs_g * s
    pd_tracks = trajs_e * s

    if first:
      # from (x, y) to (y, x)
      query_points = query_points[:,:,[1, 0]] * s # (B, N, 2)
      # preparing the time dimension to be concatenated
      time_dim = np.zeros((query_points.shape[0], query_points.shape[1], 1))
      # prepending a column to be -> (B, N, 3)
      query_points = np.concatenate((time_dim, query_points), axis=-1)
      if framewise:
        outputs = compute_tapvid_metrics_frame(query_points, gt_occluded, gt_tracks, pd_occluded, pd_tracks, 'first')
      else:
        outputs = compute_tapvid_metrics(query_points, gt_occluded, gt_tracks, pd_occluded, pd_tracks, 'first')
    else:
      xys = query_points[...,1:][:,:,[1, 0]] * s
      time_dim = query_points[...,0].astype(int)[..., np.newaxis]
      # prepending a column to be -> (B, N, 3)
      query_points = np.concatenate((time_dim, xys), axis=-1)
      if framewise:
        outputs = compute_tapvid_metrics_frame(query_points, gt_occluded, gt_tracks, pd_occluded, pd_tracks, 'strided')
      else:
        outputs = compute_tapvid_metrics(query_points, gt_occluded, gt_tracks, pd_occluded, pd_tracks, 'strided')

    # taking the mean across videos
    metrics = {}
    for key, value in outputs.items():
      #print(value.shape)
      metrics[key] = np.mean(value, axis=0) if framewise else value.mean().item()

    return metrics
  



""" This method is completely adopted from TAP-Vid repo """
def compute_tapvid_metrics(
    query_points: np.ndarray,
    gt_occluded: np.ndarray,
    gt_tracks: np.ndarray,
    pred_occluded: np.ndarray,
    pred_tracks: np.ndarray,
    query_mode: str,
) -> Mapping[str, np.ndarray]:
  """Computes TAP-Vid metrics (Jaccard, Pts.

  Within Thresh, Occ.

  Acc.)

  See the TAP-Vid paper for details on the metric computation.  All inputs are
  given in raster coordinates.  The first three arguments should be the direct
  outputs of the reader: the 'query_points', 'occluded', and 'target_points'.
  The paper metrics assume these are scaled relative to 256x256 images.
  pred_occluded and pred_tracks are your algorithm's predictions.

  This function takes a batch of inputs, and computes metrics separately for
  each video.  The metrics for the full benchmark are a simple mean of the
  metrics across the full set of videos.  These numbers are between 0 and 1,
  but the paper multiplies them by 100 to ease reading.

  Args:
     query_points: The query points, an in the format [t, y, x].  Its size is
       [b, n, 3], where b is the batch size and n is the number of queries
     gt_occluded: A boolean array of shape [b, n, t], where t is the number of
       frames.  True indicates that the point is occluded.
     gt_tracks: The target points, of shape [b, n, t, 2].  Each point is in the
       format [x, y]
     pred_occluded: A boolean array of predicted occlusions, in the same format
       as gt_occluded.
     pred_tracks: An array of track predictions from your algorithm, in the same
       format as gt_tracks.
     query_mode: Either 'first' or 'strided', depending on how queries are
       sampled.  If 'first', we assume the prior knowledge that all points
       before the query point are occluded, and these are removed from the
       evaluation.

  Returns:
      A dict with the following keys:

      occlusion_accuracy: Accuracy at predicting occlusion.
      pts_within_{x} for x in [1, 2, 4, 8, 16]: Fraction of points
        predicted to be within the given pixel threshold, ignoring occlusion
        prediction.
      jaccard_{x} for x in [1, 2, 4, 8, 16]: Jaccard metric for the given
        threshold
      average_pts_within_thresh: average across pts_within_{x}
      average_jaccard: average across jaccard_{x}
  """

  metrics = {}

  eye = np.eye(gt_tracks.shape[2], dtype=np.int32)
  
  if query_mode == 'first':
    # evaluate frames after the query frame
    query_frame_to_eval_frames = np.cumsum(eye, axis=1) - eye
  elif query_mode == 'strided':
    # evaluate all frames except the query frame
    query_frame_to_eval_frames = 1 - eye
  else:
    raise ValueError('Unknown query mode ' + query_mode)

  query_frame = query_points[..., 0]
  query_frame = np.round(query_frame).astype(np.int32)
  evaluation_points = query_frame_to_eval_frames[query_frame] > 0


  # Occlusion accuracy is simply how often the predicted occlusion equals the
  # ground truth.
  occ_acc = np.sum(
      np.equal(pred_occluded, gt_occluded) & evaluation_points,
      axis=(1, 2),
  ) / np.sum(evaluation_points)
  metrics['occlusion_accuracy'] = occ_acc
  


  '''Computing MTE between estimated and ground truth trajectories and survival 
  rate of the estimated trajectory when the points are not queried and visible 
  in the ground truth'''
  valid_points = np.logical_and(evaluation_points, ~gt_occluded)
  l2_dists = np.linalg.norm(pred_tracks - gt_tracks, axis=-1)
  valid_dists = np.ma.masked_array(l2_dists, ~valid_points)
  thrs = 50 # threshold pixels for tracking failure
  dist_ok = 1 - (valid_dists > thrs) 
  survival = np.ma.cumprod(dist_ok, axis=2)
  survival = np.mean(np.mean(survival, axis=2), axis=1) * 100
  metrics['survival'] = survival
  # print(np.median(valid_dists, axis=2)[0][18], gt_tracks[0][18])
  # raise KeyboardInterrupt
  mte = np.ma.mean(np.ma.median(valid_dists, axis=2), axis=1)
  metrics['median_traj_error'] = mte

  # Next, convert the predictions and ground truth positions into pixel
  # coordinates.
  visible = np.logical_not(gt_occluded)
  pred_visible = np.logical_not(pred_occluded)
  all_frac_within = []
  all_jaccard = []
  for thresh in [1, 2, 4, 8, 16]:
    # True positives are points that are within the threshold and where both
    # the prediction and the ground truth are listed as visible.
    within_dist = np.sum(
        np.square(pred_tracks - gt_tracks),
        axis=-1,
    ) < np.square(thresh)
    is_correct = np.logical_and(within_dist, visible)

    # Compute the frac_within_threshold, which is the fraction of points
    # within the threshold among points that are visible in the ground truth,
    # ignoring whether they're predicted to be visible.
    count_correct = np.sum(
        is_correct & evaluation_points,
        axis=(1, 2),
    )
    count_visible_points = np.sum(visible & evaluation_points, axis=(1, 2))
    frac_correct = count_correct / count_visible_points
    metrics['pts_within_' + str(thresh)] = frac_correct
    all_frac_within.append(frac_correct)

    true_positives = np.sum(
        is_correct & pred_visible & evaluation_points, axis=(1, 2)
    )

    # The denominator of the jaccard metric is the true positives plus
    # false positives plus false negatives.  However, note that true positives
    # plus false negatives is simply the number of points in the ground truth
    # which is easier to compute than trying to compute all three quantities.
    # Thus we just add the number of points in the ground truth to the number
    # of false positives.
    #
    # False positives are simply points that are predicted to be visible,
    # but the ground truth is not visible or too far from the prediction.
    gt_positives = np.sum(visible & evaluation_points, axis=(1, 2))
    false_positives = (~visible) & pred_visible
    false_positives = false_positives | ((~within_dist) & pred_visible)
    false_positives = np.sum(false_positives & evaluation_points, axis=(1, 2))
    jaccard = true_positives / (gt_positives + false_positives)
    metrics['jaccard_' + str(thresh)] = jaccard
    all_jaccard.append(jaccard)
  metrics['average_jaccard'] = np.mean(
      np.stack(all_jaccard, axis=1),
      axis=1,
  )
  metrics['average_pts_within_thresh'] = np.mean(
      np.stack(all_frac_within, axis=1),
      axis=1,
  )
  return metrics


def compute_tapvid_metrics_frame(
    query_points: np.ndarray,
    gt_occluded: np.ndarray,
    gt_tracks: np.ndarray,
    pred_occluded: np.ndarray,
    pred_tracks: np.ndarray,
    query_mode: str,
) -> Mapping[str, np.ndarray]:
  """Computes TAP-Vid metrics (Jaccard, Pts.

  Within Thresh, Occ.

  Acc.)

  See the TAP-Vid paper for details on the metric computation.  All inputs are
  given in raster coordinates.  The first three arguments should be the direct
  outputs of the reader: the 'query_points', 'occluded', and 'target_points'.
  The paper metrics assume these are scaled relative to 256x256 images.
  pred_occluded and pred_tracks are your algorithm's predictions.

  This function takes a batch of inputs, and computes metrics separately for
  each video.  The metrics for the full benchmark are a simple mean of the
  metrics across the full set of videos.  These numbers are between 0 and 1,
  but the paper multiplies them by 100 to ease reading.

  Args:
     query_points: The query points, an in the format [t, y, x].  Its size is
       [b, n, 3], where b is the batch size and n is the number of queries
     gt_occluded: A boolean array of shape [b, n, t], where t is the number of
       frames.  True indicates that the point is occluded.
     gt_tracks: The target points, of shape [b, n, t, 2].  Each point is in the
       format [x, y]
     pred_occluded: A boolean array of predicted occlusions, in the same format
       as gt_occluded.
     pred_tracks: An array of track predictions from your algorithm, in the same
       format as gt_tracks.
     query_mode: Either 'first' or 'strided', depending on how queries are
       sampled.  If 'first', we assume the prior knowledge that all points
       before the query point are occluded, and these are removed from the
       evaluation.

  Returns:
      A dict with the following keys:

      occlusion_accuracy: Accuracy at predicting occlusion.
      pts_within_{x} for x in [1, 2, 4, 8, 16]: Fraction of points
        predicted to be within the given pixel threshold, ignoring occlusion
        prediction.
      jaccard_{x} for x in [1, 2, 4, 8, 16]: Jaccard metric for the given
        threshold
      average_pts_within_thresh: average across pts_within_{x}
      average_jaccard: average across jaccard_{x}
  """

  metrics = {}

  B, N, T = gt_occluded.shape
  # Occlusion accuracy is simply how often the predicted occlusion equals the
  # ground truth.
  occ_acc = np.sum(np.equal(pred_occluded, gt_occluded), axis=1) / N
  
  metrics['occlusion_accuracy'] = occ_acc
  


  '''Computing MTE between estimated and ground truth trajectories and survival 
  rate of the estimated trajectory when the points are not queried and visible 
  in the ground truth'''
  l2_dists = np.linalg.norm(pred_tracks - gt_tracks, axis=-1)
  thrs = 50 # threshold pixels for tracking failure
  dist_ok = 1 - (l2_dists > thrs)
  survival = np.ma.cumprod(dist_ok, axis=2)
  survival = np.mean(survival, axis=1) * 100
  #survival = np.mean(np.mean(survival, axis=2), axis=1) * 100
  metrics['survival'] = survival
  # mte = np.ma.mean(np.ma.median(l2_dists, axis=2), axis=1)
  mte = np.ma.median(l2_dists, axis=1)
  metrics['median_traj_error'] = mte

  # Next, convert the predictions and ground truth positions into pixel
  # coordinates.
  visible = np.logical_not(gt_occluded)
  pred_visible = np.logical_not(pred_occluded)
  all_frac_within = []
  all_jaccard = []
  for thresh in [1, 2, 4, 8, 16]:
    # True positives are points that are within the threshold and where both
    # the prediction and the ground truth are listed as visible.
    within_dist = np.sum(
        np.square(pred_tracks - gt_tracks),
        axis=-1,
    ) < np.square(thresh)
    is_correct = np.logical_and(within_dist, visible)

    # Compute the frac_within_threshold, which is the fraction of points
    # within the threshold among points that are visible in the ground truth,
    # ignoring whether they're predicted to be visible.
    count_correct = np.sum(is_correct,axis=1)
    count_visible_points = np.sum(visible, axis=1)
    frac_correct = count_correct / count_visible_points
    metrics['pts_within_' + str(thresh)] = frac_correct
    all_frac_within.append(frac_correct)
    true_positives = np.sum(is_correct & pred_visible, axis=1)
    
    # The denominator of the jaccard metric is the true positives plus
    # false positives plus false negatives.  However, note that true positives
    # plus false negatives is simply the number of points in the ground truth
    # which is easier to compute than trying to compute all three quantities.
    # Thus we just add the number of points in the ground truth to the number
    # of false positives.
    #
    # False positives are simply points that are predicted to be visible,
    # but the ground truth is not visible or too far from the prediction.
    gt_positives = np.sum(visible, axis=1)
    false_positives = (~visible)
    false_positives = false_positives | ((~within_dist) & pred_visible)
    false_positives = np.sum(false_positives, axis=1)
    jaccard = true_positives / (gt_positives + false_positives)
    metrics['jaccard_' + str(thresh)] = jaccard
    all_jaccard.append(jaccard)
  metrics['average_jaccard'] = np.mean(
      np.stack(all_jaccard, axis=1),
      axis=1,
  )
  metrics['average_pts_within_thresh'] = np.mean(
      np.stack(all_frac_within, axis=1),
      axis=1,
  )
  return metrics


def cycle_point_metrics(prediction_m, reference_m, reference_valid, wall_layer, es_index,
                        mask_indices, side_m):
    """三 mask 协议：毫米 EPE；共同物理视野映射到 256 单位；不裁剪预测。"""
    pred, ref = np.asarray(prediction_m), np.asarray(reference_m)
    valid = np.asarray(reference_valid, bool).copy()
    layers = np.asarray(wall_layer)
    if pred.shape != ref.shape or pred.shape[:-1] != valid.shape or pred.ndim != 3:
        raise ValueError("Expected matching [T,N,2] tracks and [T,N] validity")
    if pred.shape[-1] != 2 or layers.shape != (pred.shape[1],) or side_m <= 0:
        raise ValueError("Invalid coordinate scale or wall layers")
    if not np.isfinite(pred).all() or not np.isfinite(ref[valid]).all():
        raise ValueError("Nonfinite predicted or valid reference coordinates")
    if not 0 < es_index < len(pred) - 1:
        raise ValueError("ES must lie strictly inside the full cardiac cycle")
    valid &= valid[0:1]
    valid[0] = False
    delta = np.where(valid[..., None], pred - ref, 0)
    l2_mm = np.linalg.norm(delta, axis=-1) * 1000
    canonical = delta * (256 / side_m)
    distances = {"l1": np.abs(canonical).sum(-1), "l2": np.linalg.norm(canonical, axis=-1)}
    times = np.arange(len(pred))
    phases = {"whole": times > 0, "systole": (times > 0) & (times <= es_index),
              "diastole": times > es_index, "unlabelled": ~np.isin(times, mask_indices) & (times > 0)}
    groups = {"midwall": layers == 2, "all_layers": np.ones(len(layers), bool),
              "boundary": np.isin(layers, [0, 4]), "internal": np.isin(layers, [1, 2, 3])}
    strata = {}
    for phase, selected_times in phases.items():
        for group, selected_points in groups.items():
            eligible = valid & selected_times[:, None] & selected_points[None]
            if not eligible.any():
                continue
            scores = {"epe_mm": float(l2_mm[eligible].mean()),
                      "evaluated_positions": int(eligible.sum()),
                      "query_points": int((eligible.any(0)).sum())}
            for threshold in (2, 3, 4):
                scores[f"sdr_{threshold}_mm"] = float((l2_mm[eligible] <= threshold).mean())
            for norm, error in distances.items():
                thresholds = (1, 2, 4) if norm == "l1" else (1, 2, 4, 8, 16)
                for threshold in thresholds:
                    scores[f"{norm}_delta_{threshold}"] = float((error[eligible] < threshold).mean())
                scores[f"{norm}_delta_avg"] = float(np.mean([scores[f"{norm}_delta_{x}"] for x in thresholds]))
                scores[f"{norm}_mte"] = float(np.mean([np.median(error[eligible[:, p], p])
                    for p in range(len(layers)) if eligible[:, p].any()]))
                scores[f"{norm}_mean_error"] = float(error[eligible].mean())
            strata[f"{phase}/{group}"] = scores
    if "whole/midwall" not in strata:
        raise ValueError("No valid middle-wall positions after excluding the query")
    return {**strata["whole/midwall"], "strata": strata}


def aggregate_cycle_records(rows):
    """先视频均值，再检查等权；保存每个检查，供配对 bootstrap 使用。"""
    if not rows:
        raise ValueError("No cycle evaluation records")
    metric_keys = [k for k in rows[0]["strata"]["whole/midwall"]
                   if k not in ("evaluated_positions", "query_points")]
    strata_names = sorted(set.intersection(*(set(row["strata"]) for row in rows)))
    exams = []
    for exam_id in sorted({row["exam_id"] for row in rows}):
        selected = [row for row in rows if row["exam_id"] == exam_id]
        strata = {name: {key: float(np.mean([row["strata"][name][key] for row in selected]))
                         for key in metric_keys} for name in strata_names}
        exams.append({"exam_id": exam_id, "sequences": len(selected), "strata": strata})
    strata = {name: {key: float(np.mean([exam["strata"][name][key] for exam in exams]))
                     for key in metric_keys} for name in strata_names}
    return {"metrics": strata["whole/midwall"], "strata": strata, "exams": exams,
            "sequences": len(rows), "examinations": len(exams),
            "evaluated_positions": sum(row["evaluated_positions"] for row in rows),
            "query_points": sum(row["query_points"] for row in rows)}


def landmark_initializations(path):
    """读取共同检测器输出，只将 ED 预测转换为查询点；不读取参考坐标。"""
    with np.load(path, allow_pickle=False) as data:
        ids = data["patient_name"].astype(str)
        prediction, transforms = data["pred"], data["input_to_mm"]
        frames, times = data["frame_indices"], data["timestamps_seconds"]
    if (len(set(ids)) != len(ids) or prediction.shape != (len(ids),10,3,2)
            or transforms.shape != (len(ids),3,3) or frames.shape != (len(ids),10)
            or times.shape != (len(ids),10) or not np.isfinite(prediction).all()):
        raise ValueError("Invalid common detector prediction artifact")
    query_m = (np.einsum("nij,nkj->nki",transforms[:,:2,:2],prediction[:,0]) + transforms[:,None,:2,2])/1000
    return {sid: dict(query_m=query_m[i], raw_frames=frames[i], timestamps=times[i]) for i,sid in enumerate(ids)}


def landmark_point_metrics(prediction_m, reference_m, side_m=None):
    difference = np.asarray(prediction_m)-np.asarray(reference_m)
    error = np.linalg.norm(difference,axis=-1)*1000
    if error.ndim not in (2,3) or error.shape[-2:] != (10,3) or not np.isfinite(error).all():
        raise ValueError("Three-landmark evaluation requires finite [10,3,2] tracks")
    distances = {}
    if side_m is not None:
        scale = np.asarray(side_m)
        if np.any(scale <= 0) or not np.isfinite(scale).all():
            raise ValueError("Physical side must be positive and finite")
        canonical = difference*256/(scale[..., None, None, None] if scale.ndim else scale)
        distances = dict(l1=np.abs(canonical).sum(-1), l2=np.linalg.norm(canonical, axis=-1))
    def summarize(times, points):
        values = error[..., times, :][..., points]
        result = dict(mre_mm=float(values.mean()), std_mm=float(values.std(ddof=0)),
            sdr_percent={f"{x}mm":float((values<=x).mean()*100) for x in (2,3,4)})
        for norm, distance in distances.items():
            selected = distance[..., times, :][..., points]
            thresholds = (1,2,4) if norm == "l1" else (1,2,4,8,16)
            for threshold in thresholds:
                result[f"{norm}_delta_{threshold}"] = float((selected < threshold).mean())
            result[f"{norm}_delta_avg"] = float(np.mean([result[f"{norm}_delta_{t}"] for t in thresholds]))
            result[f"{norm}_mte"] = float(np.median(selected, axis=-2).mean())
        return result
    return dict(all_frames=summarize(slice(None), slice(None)), endpoint=summarize([0,-1], slice(None)),
                middle=summarize(slice(1,-1), slice(None)),
                per_point={str(i):summarize(slice(None), slice(i,i+1)) for i in range(3)}), error
