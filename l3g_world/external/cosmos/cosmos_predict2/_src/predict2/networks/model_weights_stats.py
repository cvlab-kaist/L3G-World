# Modified by the L3G-World authors for inference.
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn




class WeightTrainingStat(nn.Module, ABC):
    """Compatibility buffers required by the official Cosmos base checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self._initialize_tracking_buffers()

    def _initialize_tracking_buffers(self) -> None:
        """Initialize tracking buffers with default values."""
        tracking_buffers = {
            "accum_video_sample_counter": torch.tensor(0, dtype=torch.int64),
            "accum_image_sample_counter": torch.tensor(0, dtype=torch.int64),
            "accum_iteration": torch.tensor(0, dtype=torch.int64),
            "accum_train_in_hours": torch.tensor(0.0, dtype=torch.float32),
        }

        for name, tensor in tracking_buffers.items():
            self.register_buffer(name, tensor)


    @abstractmethod
    def forward(self, *args, **kwargs) -> Any:
        pass
