"""Check the real policy entry point and the AlpaSim service imports without allocating a model."""
import sys


def policy():
    from importlib.metadata import entry_points
    from alpagym_runtime.cosmos.rollout_backend import AlpagymRollout
    from cosmos_rl.rollout.rollout_base import RolloutRegistry
    from _a15_sde_inference_model import A15SDEInferenceModel
    from alpamayo1_5 import helper
    from transformers import AutoTokenizer
    entry, = entry_points(group='alpagym.policy_bundles', name='alpamayo1_5_sde')
    bundle = entry.load()()
    bundle.install_runtime_bridge()
    if RolloutRegistry.get_rollout_cls('alpagym_rollout') is not AlpagymRollout:
        raise RuntimeError('AlpaGym rollout was not registered')
    tokenizer = AutoTokenizer.from_pretrained('/opt/alpagym/sources/runtime/a15_sde_bundle',
                                               local_files_only=True, trust_remote_code=False)
    helper.BASE_PROCESSOR_NAME = '/assets/processor'
    print('Policy', A15SDEInferenceModel.__name__, type(helper.get_processor(tokenizer)).__name__)


def simulator():
    import alpasim_physics.server
    import alpasim_runtime.simulate
    from alpasim_runtime.daemon import engine
    if not hasattr(engine, '_recipe_session_seeds'):
        raise RuntimeError('AlpaSim did not use the per-run session seed allocation')
    print('Simulator', alpasim_runtime.simulate.__name__, alpasim_physics.server.__name__)


if __name__ == '__main__':
    {'policy': policy, 'simulator': simulator}[sys.argv[1]]()
