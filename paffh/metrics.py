import copy
from typing import Dict, List, Tuple
import numpy as np


def get_segments(
    frame_wise_label: np.ndarray,
    id2class_map: Dict[int, str],
    bg_class: str = "background",
) -> Tuple[List[int], List[int], List[int]]:
    """
    Args:
        frame-wise label: frame-wise prediction or ground truth. 1D numpy array
    Return:
        segment-label array: list (excluding background class)
        start index list
        end index list
    """
    labels = []
    starts = []
    ends = []
    frame_wise_label = [id2class_map[frame_wise_label[i]] for i in range(len(frame_wise_label))]
    last_label = frame_wise_label[0]
    if frame_wise_label[0] != bg_class:
        labels.append(frame_wise_label[0])
        starts.append(0)
    for i in range(len(frame_wise_label)):
        if frame_wise_label[i] != last_label:
            if frame_wise_label[i] != bg_class:
                labels.append(frame_wise_label[i])
                starts.append(i)
            if last_label != bg_class:
                ends.append(i)
            last_label = frame_wise_label[i]
    # Preserve the reference endpoint convention for the final segment.
    if last_label != bg_class:
        ends.append(i)
    return labels, starts, ends


def levenshtein(pred: List[int], gt: List[int], norm: bool = True) -> float:
    """
    Levenshtein distance(Edit Distance)
    Args:
        pred: segments list
        gt: segments list
    Return:
        if norm == True:
            (1 - average_edit_distance) * 100
        else:
            edit distance
    """
    n, m = len(pred), len(gt)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if pred[i - 1] == gt[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    if norm:
        if max(n, m) == 0:
            score = 100.0
        else:
            score = (1 - dp[n][m] / max(n, m)) * 100
    else:
        score = dp[n][m]
    return score


def get_n_samples(
    p_label: List[int],
    p_start: List[int],
    p_end: List[int],
    g_label: List[int],
    g_start: List[int],
    g_end: List[int],
    iou_threshold: float,
) -> Tuple[int, int, int]:
    """
    Args:
        p_label, p_start, p_end: return values of get_segments(pred)
        g_label, g_start, g_end: return values of get_segments(gt)
        threshold: threshold (0.1, 0.25, 0.5)
    Return:
        tp: true positive
        fp: false positve
        fn: false negative
    """
    tp = 0
    fp = 0
    hits = np.zeros(len(g_label))
    if len(g_label) == 0:
        return 0.0, float(len(p_label)), 0.0
    for j in range(len(p_label)):
        intersection = np.minimum(p_end[j], g_end) - np.maximum(p_start[j], g_start)
        union = np.maximum(p_end[j], g_end) - np.minimum(p_start[j], g_start)
        IoU = (1.0 * intersection / union) * ([p_label[j] == g_label[x] for x in range(len(g_label))])
        idx = np.array(IoU).argmax()
        if IoU[idx] >= iou_threshold and not hits[idx]:
            tp += 1
            hits[idx] = 1
        else:
            fp += 1
    fn = len(g_label) - sum(hits)
    return float(tp), float(fp), float(fn)


class ScoreMeter(object):
    def __init__(
            self,
            id2class_map: Dict[int, str],
            iou_thresholds: Tuple[float] = (0.1, 0.25, 0.5),
            ignore_index: int = 255,
    ) -> None:
        self.iou_thresholds = iou_thresholds
        self.ignore_index = ignore_index
        self.id2class_map = id2class_map
        self.edit_score = 0
        self.tp = [0 for _ in range(len(iou_thresholds))]
        self.fp = [0 for _ in range(len(iou_thresholds))]
        self.fn = [0 for _ in range(len(iou_thresholds))]
        self.n_correct = 0
        self.n_frames = 0
        self.n_videos = 0

    def update(
        self,
        outputs: np.ndarray,
        gts: np.ndarray,
    ) -> None:
        if len(outputs.shape) == 3:
            preds = outputs.argmax(axis=1)
        elif len(outputs.shape) == 2:
            preds = copy.copy(outputs)
        for pred, gt in zip(preds, gts):
            pred = pred[gt != self.ignore_index]
            gt = gt[gt != self.ignore_index]
            self.n_videos += 1
            self.n_frames += len(pred)

            self.n_correct += int((pred == gt).sum())
            p_label, p_start, p_end = get_segments(pred, self.id2class_map)
            g_label, g_start, g_end = get_segments(gt, self.id2class_map)
            self.edit_score += levenshtein(p_label, g_label, norm=True)
            for i, th in enumerate(self.iou_thresholds):
                tp, fp, fn = get_n_samples(p_label, p_start, p_end, g_label, g_start, g_end, th)
                self.tp[i] += tp
                self.fp[i] += fp
                self.fn[i] += fn

    def get_scores(self) -> Tuple[float, float, List[float]]:
        """
        Return:
            Accuracy
            Normlized Edit Distance
            F1 Score of Each Threshold
        """
        acc = 100 * float(self.n_correct) / self.n_frames
        edit_score = float(self.edit_score) / self.n_videos
        f1s = []
        for i in range(len(self.iou_thresholds)):
            if (self.tp[i] + self.fp[i]) == 0:
                precision = 0.0
            else:
                precision = self.tp[i] / float(self.tp[i] + self.fp[i])
            if (self.tp[i] + self.fn[i]) == 0:
                recall = 0.0
            else:
                recall = self.tp[i] / float(self.tp[i] + self.fn[i])
            f1 = 2.0 * (precision * recall) / (precision + recall + 1e-7)
            f1 = np.nan_to_num(f1) * 100
            f1s.append(f1)
        return acc, edit_score, f1s


def argrelmax(prob: np.ndarray, threshold: float = 0.7) -> List[int]:
    """
    Calculate arguments of relative maxima.
    prob: np.array. boundary probability maps distributerd in [0, 1]
    prob shape is (T)
    ignore the peak whose value is under threshold
    Return:
        Index of peaks for each batch
    """
    prob[prob < threshold] = 0.0
    peak = np.concatenate(
        [
            np.ones((1), dtype=bool),
            (prob[:-2] < prob[1:-1]) & (prob[2:] < prob[1:-1]),
            np.zeros((1), dtype=bool),
        ],
        axis=0,
    )
    peak_idx = np.where(peak)[0].tolist()
    return peak_idx


class BoundaryRefinement:
    def __init__(self, boundary_th):
        self.boundary_th = boundary_th

    def _is_probability(self, x: np.ndarray) -> bool:
        assert x.ndim == 3
        if x.shape[1] == 1:
            if x.min() >= 0 and x.max() <= 1:
                return True
            else:
                return False
        else:
            _sum = np.sum(x, axis=1).astype(np.float32)
            _ones = np.ones_like(_sum, dtype=np.float32)
            return np.allclose(_sum, _ones)

    def _convert2probability(self, x: np.ndarray) -> np.ndarray:
        """
        Args: x (N, C, T)
        """
        assert x.ndim == 3
        if self._is_probability(x):
            return x
        else:
            if x.shape[1] == 1:
                prob = 1 / (1 + np.exp(-x))
            else:
                prob = np.exp(x) / np.sum(np.exp(x), axis=1)
            return prob.astype(np.float32)

    def _convert2label(self, x: np.ndarray) -> np.ndarray:
        assert x.ndim == 2 or x.ndim == 3
        if x.ndim == 2:
            return x.astype(np.int64)
        else:
            if not self._is_probability(x):
                x = self._convert2probability(x)
            label = np.argmax(x, axis=1)
            return label.astype(np.int64)

    def __call__(
        self,
        outputs: np.array,
        boundaries: np.ndarray,
        masks: np.ndarray,
    ) -> np.ndarray:
        """
        Get segments which is defined as the span b/w two boundaries,
        and decide their classes by majority vote.
        Args:
            outputs: numpy array. shape (N, C, T)
                the model output for frame-level class prediction.
            boundaries: numpy array.  shape (N, 1, T)
                boundary prediction.
            masks: np.array. np.bool. shape (N, 1, T)
                valid length for each video
        Return:
            preds: np.array. shape (N, T)
                final class prediction considering boundaries.
        """
        preds = self._convert2label(outputs)
        boundaries = self._convert2probability(boundaries)
        for i, (output, pred, boundary, mask) in enumerate(zip(outputs, preds, boundaries, masks)):
            boundary = boundary[mask]
            idx = argrelmax(boundary, threshold=self.boundary_th)
            T = pred.shape[0]
            idx.append(T)
            for j in range(len(idx) - 1):
                count = np.bincount(pred[idx[j]:idx[j + 1]])
                modes = np.where(count == count.max())[0]
                if len(modes) == 1:
                    mode = modes[0]
                else:
                    if outputs.ndim == 3:
                        prob_sum_max = -np.inf
                        for m in modes:
                            prob_sum = output[m, idx[j]:idx[j + 1]].sum()
                            if prob_sum_max < prob_sum:
                                mode = m
                                prob_sum_max = prob_sum
                    else:
                        mode = modes[0]
                preds[i, idx[j]:idx[j + 1]] = mode
        return preds
