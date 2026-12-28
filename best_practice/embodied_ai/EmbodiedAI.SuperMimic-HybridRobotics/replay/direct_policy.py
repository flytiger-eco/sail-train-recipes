"""Run the pinned SuperMimic trainer with graph capture disabled for policy updates only."""

import torch
from supermimic.scripts.train import main

# Register training tasks before replacing the policy update binding.
# isort: split
from supermimic.learners import policy_learner


class DirectPolicyUpdate(policy_learner.CapturedUpdate):
    """Keep the original eager path, including its input copies and stream ordering."""

    def __call__(self, inputs):
        if self._graph is not None:
            raise RuntimeError("Expected a fresh policy update")
        self._warmup = max(1, self._warmup)
        return super().__call__(inputs)


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one device in the prepared container")
    # This module binding is local to the training process and the policy learner.
    policy_learner.CapturedUpdate = DirectPolicyUpdate
    main()
