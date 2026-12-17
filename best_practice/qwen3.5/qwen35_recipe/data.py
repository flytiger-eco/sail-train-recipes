# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Adapted from the BSD-3-Clause Megatron-LM-for-sail repository.
# https://github.com/flytiger-eco/Megatron-LM-for-sail/blob/eb8f1b19f39a8d58ec306f21984386e26265a397/examples/multimodal_dev/data/mock.py

"""Synthetic image and text batches for the Qwen3.5 recipes."""

from examples.multimodal_dev.data.mock import MockQwen35VLDataset
from examples.multimodal_dev.data.mock import (
    train_valid_test_datasets_provider as native_mock_datasets_provider,
)
from megatron.training import get_args

from .mock_vision_layout import interleave_image_spans, make_mock_image_layout


class RecipeMockQwen35VLDataset(MockQwen35VLDataset):
    """Select zero or more images with independently configurable spatial axes."""

    def __init__(self, *args, image_size_h=None, image_size_w=None, num_images=1, **kwargs):
        self.image_size_h = image_size_h
        self.image_size_w = image_size_w
        self.num_images = num_images
        super().__init__(*args, **kwargs)

    def _make_vision_layout(self):
        if self.image_size_h is None:
            self.image_size_h = self.image_size
        if self.image_size_w is None:
            self.image_size_w = self.image_size
        grid, merged, patches = make_mock_image_layout(
            self.image_size_h,
            self.image_size_w,
            self.num_images,
            self.patch_size,
            self.spatial_merge_size,
        )
        self.num_merged_tokens_per_image = merged
        self.total_patches_per_image = patches
        return grid, self.num_images * merged, self.num_images * patches

    def _num_vision_slots(self):
        vision_slots = self.num_images * (self.num_merged_tokens_per_image + 1)
        if self.seq_length < vision_slots:
            raise ValueError(
                f"seq_length={self.seq_length} cannot fit "
                f"{self.num_images} image(s) requiring {vision_slots} tokens"
            )
        return vision_slots

    def _insert_vision_tokens(self, text_tokens):
        return interleave_image_spans(
            text_tokens,
            self.num_images,
            self.num_merged_tokens_per_image,
            self.vision_start_token_id,
            self.image_token_id,
        )


def train_valid_test_datasets_provider(train_val_test_num_samples):
    """Use the native dataset provider with the recipe's mock geometry."""
    args = get_args()
    return native_mock_datasets_provider(
        train_val_test_num_samples,
        dataset_cls=RecipeMockQwen35VLDataset,
        dataset_options={
            "image_size_h": getattr(args, "image_size_h", None),
            "image_size_w": getattr(args, "image_size_w", None),
            "num_images": getattr(args, "num_images", 1),
        },
    )
