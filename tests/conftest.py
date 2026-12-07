import pytest

from glyphfix.classification.variants import VariantTable
from glyphfix.config import load_config, resolve_font


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def font(cfg):
    return resolve_font(cfg, "traditional")


@pytest.fixture(scope="session")
def font_sc(cfg):
    return resolve_font(cfg, "simplified")


@pytest.fixture(scope="session")
def variants(cfg):
    return VariantTable(cfg["acceptable_variants"])
