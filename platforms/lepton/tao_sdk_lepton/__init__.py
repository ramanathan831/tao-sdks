"""Lepton (DGX Cloud) platform handler for TAO SDK.

This package provides the LeptonHandler execution handler. When installed,
it registers automatically via the ``tao_sdk.handlers`` entry point group,
making Lepton available as a backend in the TAO SDK.

Usage::

    pip install tao-sdk-lepton

    from tao_sdk import TaoExecutionSDK
    sdk = TaoExecutionSDK(creds_file="secrets.json")
    # Lepton handler is auto-discovered via entry point
"""

from tao_sdk.handlers.lepton import LeptonHandler

__all__ = ["LeptonHandler"]
