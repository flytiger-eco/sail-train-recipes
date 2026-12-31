# Agent skills

[ppu-model-onboarding](ppu-model-onboarding/SKILL.md) helps you choose a PPU software stack, adapt a model and verify training. See the [case guide](ppu-model-onboarding/references/recipe-delivery.md) for examples.

Edit skills in `skills/<name>/`. Both `.agents/skills` and `.claude/skills` are relative symlinks to this directory. Keep symlinks enabled when checking out the repository.

For use in another project, copy or symlink the entire skill folder, including `SKILL.md`, `scripts/`, `references/` and `assets/`. Keep training commands and defaults with the cases listed in the [model guides](../docs/README.md).
