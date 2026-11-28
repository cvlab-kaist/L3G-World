# Modified by the L3G-World authors for inference.
"""Inference model construction, adapted from ZipSplat/glue-factory (Apache-2.0)."""

from abc import ABCMeta, abstractmethod
from copy import copy
from omegaconf import OmegaConf
from torch import nn
from splatfactory import get_logger

logger = get_logger(__name__)


class MetaModel(ABCMeta):
    def __prepare__(name, bases, **kwargs):
        configuration = OmegaConf.create()
        for base in bases:
            for key in ("base_default_conf", "default_conf"):
                update = getattr(base, key, {})
                if isinstance(update, dict):
                    update = OmegaConf.create(update)
                configuration = OmegaConf.merge(configuration, update)
        return {"base_default_conf": configuration}


class BaseModel(nn.Module, metaclass=MetaModel):
    default_conf = {"name": None}
    required_data_keys = []
    strict_conf = False

    def __init__(self, conf):
        super().__init__()
        defaults = OmegaConf.merge(self.base_default_conf, self.default_conf)
        if self.strict_conf:
            OmegaConf.set_struct(defaults, True)
        self.conf = OmegaConf.merge(defaults, conf)
        OmegaConf.set_readonly(self.conf, True)
        OmegaConf.set_struct(self.conf, True)
        self.required_data_keys = copy(self.required_data_keys)
        self._init(self.conf)
        logger.info(f"Created {self.__class__.__name__}")

    def forward(self, data):
        def check_keys(expected, given):
            for key in expected:
                if key not in given:
                    raise KeyError(f"Missing inference input: {key}")
                if isinstance(expected, dict):
                    check_keys(expected[key], given[key])

        check_keys(self.required_data_keys, data)
        return self._forward(data)

    @abstractmethod
    def _init(self, conf):
        raise NotImplementedError

    @abstractmethod
    def _forward(self, data):
        raise NotImplementedError
