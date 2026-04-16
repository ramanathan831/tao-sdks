"""Brev platform handler for TAO SDK.

Runs jobs on Brev GPU instances via the ``brev`` CLI. When installed,
registers automatically via the ``tao_sdk.handlers`` entry point group.
"""

from tao_sdk_brev.handler import BrevHandler

__all__ = ["BrevHandler"]
