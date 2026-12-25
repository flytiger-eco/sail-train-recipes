"""Adapt the verl custom reward signature to the GoLongRL scorer."""

from verl.utils.reward_score.golongrl import compute_score as score


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return score(data_source, solution_str, ground_truth, extra_info)
