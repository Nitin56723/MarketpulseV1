"""
Data Lake and Storage module for MarketPulse.

Implements the Medallion Architecture (Bronze -> Silver -> Gold)
using JSON landing files and partitioned Apache Parquet datasets.
"""

from marketpulse.storage.data_lake import DataLake, LakeValidationReport

__all__ = ["DataLake", "LakeValidationReport"]
