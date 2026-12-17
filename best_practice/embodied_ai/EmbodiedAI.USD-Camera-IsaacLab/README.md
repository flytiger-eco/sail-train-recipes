# IsaacLab USD Camera on M890

Experimental headless adapter for the IsaacLab 3.0.0 camera tutorial. Reuse the prepared G1 IsaacLab workspace, matching image, and CPython 3.12 usd-core 26.11 directory. Set ISAAC_WORKROOT, IMAGE and USD_DEPS. Run bash assets.sh once to prepare the ground USD and textures, then bash run.sh. The launcher selects one idle device, verifies its UUID inside an offline container and writes a unique test directory.

The official object-generation loop is pinned by SHA256. The adapter uses InteractiveScene with MJWarp and two Newton Warp sensors. Each cone uses a 48-sided convex mesh. The five saved snapshots contain RGB, depth, normals, integer semantic and instance segmentation, and derived object IDs. The latter assume one visible mesh per object. This workflow does not implement general RTX mesh-instance IDs, GUI display or point-cloud visualization. Camera output and motion differ from PhysX and RTX. The adapter was tested with site-specific paths. This parameterized launcher requires a prepared environment.

## Run on a prepared host

Set the following environment variables to the prepared [G1 workspace](../EmbodiedAI.Isaac-Velocity-Rough-G1/README.md), its Docker image and the directory containing the USD Python modules. Use absolute host paths. Run the example from the repository root on a host with an available card.

```bash
export ISAAC_WORKROOT=/absolute/path/to/g1_workspace
export IMAGE=embodiedai-isaac-velocity-rough-g1:M890
export USD_DEPS=/absolute/path/to/usd_python
cd best_practice/embodied_ai/EmbodiedAI.USD-Camera-IsaacLab
bash assets.sh
bash run.sh
```

The launcher prints the output directory and device index. The trial saves frames from two cameras at 640 by 480 pixels. The prepared-host validation covered 100 simulation steps. Inspect the frame arrays, labels and mapping before using derived object IDs. The independent simulation and reference renderer can disagree on body poses and object visibility.
