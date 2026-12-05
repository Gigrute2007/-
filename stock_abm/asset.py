"""单股票市场中的产品资料和最近成交价。"""

from dataclasses import dataclass


@dataclass
class Stock:
    """total_shares 为发行在外股数，price_cents 初始为给定的参考价。"""

    asset_id: str
    price_cents: int
    total_shares: int
