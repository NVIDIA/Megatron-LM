# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Save Ergo tokenizer assets even on Transformers releases predating ErgoTokenizer."""

import shutil
from copy import copy
from pathlib import Path

from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM


class ErgoPretrained(PreTrainedCausalLM):
    """The text-only Ergo release has a portable tokenizer and generation config."""

    ARTIFACTS = []
    OPTIONAL_ARTIFACTS = ["generation_config"]

    def save_artifacts(self, save_directory, original_source_path=None, additional_files=None):
        # Saving a floating-point export strips quantization metadata. Keep the
        # input wrapper usable for another MXFP4 import in the same process.
        source_config = self.config
        self._config = copy(source_config)
        try:
            super().save_artifacts(save_directory, original_source_path, additional_files)
        finally:
            self._config = source_config

        tokenizer = getattr(self, "_tokenizer", None)
        if tokenizer is not None and not self._copies_source_files("tokenizer", tokenizer):
            tokenizer.save_pretrained(save_directory)
            return
        if set(self.init_kwargs) - self.LOAD_ONLY_KWARGS:
            self.tokenizer.save_pretrained(save_directory)
            return

        # ErgoTokenizer does not ship in all supported training images. An untouched
        # tokenizer can be exported verbatim without constructing the HF runtime.
        source = original_source_path or self.model_name_or_path
        if source is None:
            return
        directory = Path(source)
        target = Path(save_directory)
        patterns = self.SOURCE_ARTIFACT_FILES["tokenizer"]
        if directory.is_dir():
            for pattern in patterns:
                for file in directory.glob(pattern):
                    if file.is_file():
                        output = target / file.relative_to(directory)
                        output.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(file, output)
        else:
            self._copy_custom_modeling_files(
                source, target, file_patterns=patterns, revision=self.init_kwargs.get("revision")
            )
