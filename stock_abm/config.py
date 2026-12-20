"""实验的初始条件，以及每一步可传给策略的外部环境。"""

from dataclasses import dataclass
from typing import Literal


ArrivalMode = Literal["fixed", "random"]


@dataclass(frozen=True)
class BookRules:
    """跨步订单有效期含申报当步，最迟在本交易时段结束时到期。"""

    ttl_steps: int = 5
    session_steps: int = 20

    def __post_init__(self) -> None:
        for value in (self.ttl_steps, self.session_steps):
            if type(value) is not int or value < 1:
                raise ValueError("订单有效期和交易时段长度须为正整数")


@dataclass(frozen=True)
class MarketRules:
    """按主体限制最大净空头股数；可用基点限制每步允许申报的价格。"""

    allow_short: bool = False
    max_short_shares: int = 0
    price_limit_bps: int | None = None
    fee_bps: int = 0
    margin_bps: int | None = None  # 空值为现货。非空值启用研究用的类期货结算。
    book: BookRules | None = None  # None 保留原单步模式及其输出格式

    def __post_init__(self) -> None:
        if self.book is not None and not isinstance(self.book, BookRules):
            raise ValueError("book 必须为 BookRules 实例或 None")
        if type(self.allow_short) is not bool:
            raise ValueError("allow_short 必须是布尔值")
        if type(self.max_short_shares) is not int or self.max_short_shares < 0:
            raise ValueError("max_short_shares 必须是非负整数")
        if self.allow_short and self.max_short_shares == 0:
            raise ValueError("启用做空时 max_short_shares 必须为正整数")
        if self.price_limit_bps is not None and (
            type(self.price_limit_bps) is not int or self.price_limit_bps < 0
        ):
            raise ValueError("price_limit_bps 必须为 None 或非负整数")
        if type(self.fee_bps) is not int or not 0 <= self.fee_bps <= 10_000:
            raise ValueError("手续费率须为 0 至 10000 之间的整数基点")
        if self.margin_bps is not None:
            if type(self.margin_bps) is not int or not 1 <= self.margin_bps <= 10_000:
                raise ValueError("保证金比例须为 1 至 10000 之间的整数基点")
            if not self.allow_short or self.price_limit_bps is None or self.price_limit_bps >= self.margin_bps:
                raise ValueError("类期货须允许做空，且每步限幅必须小于保证金比例")
            if (self.book and self.book.session_steps > 1
                    and self.margin_bps * (10_000 - self.price_limit_bps) < 20_000 * self.price_limit_bps):
                raise ValueError("保证金率不足以覆盖从时段最低价到最高价的存量空头风险")

    def fee(self, notional_cents: int) -> int:
        """每一侧按整单累计成交金额向上取整到分。拆分成交只扣新增部分。"""
        return (notional_cents * self.fee_bps + 9_999) // 10_000

    def buy_capacity(self, cash_cents: int, limit_cents: int) -> int:
        """可支付买入限价和整单手续费的最大现货股数。"""
        return cash_cents * 10_000 // (limit_cents * (10_000 + self.fee_bps))

    @property
    def min_shares(self) -> int:
        """每名主体允许的净持仓下限（股）。"""
        return -self.max_short_shares if self.allow_short else 0

    def price_bounds(self, reference_cents: int) -> tuple[int, int] | None:
        """根据步初参考价计算可申报的整数分闭区间。1 基点 = 1/10000。"""
        if type(reference_cents) is not int or reference_cents <= 0:
            raise ValueError("参考价必须为正整数分")
        if self.price_limit_bps is None:
            return None
        # 把最大变动金额向下取整，确保上下边界均在配置的百分比以内。
        change_cents = reference_cents * self.price_limit_bps // 10_000
        return max(1, reference_cents - change_cents), reference_cents + change_cents


@dataclass(frozen=True)
class Environment:
    """signal 的单位为百分点，正值会提高规则投资者的目标股票仓位。"""

    signal: int = 0

    def __post_init__(self) -> None:
        if type(self.signal) is not int:
            raise ValueError("外部环境信号必须是整数百分点")


@dataclass(frozen=True)
class Config:
    """现金和价格以分计，股数以一股计，各主体起点相同。"""

    seed: int = 42
    steps: int = 100
    num_agents: int = 10
    initial_cash_cents: int = 100_000
    initial_shares: int = 100
    initial_price_cents: int = 1_000
    asset_id: str = "STK1"
    rules: MarketRules = MarketRules()
    arrival_mode: ArrivalMode = "fixed"

    def __post_init__(self) -> None:
        if not isinstance(self.rules, MarketRules):
            raise ValueError("rules 必须是 MarketRules 实例")
        if self.rules.margin_bps is not None and self.initial_shares != 0:
            raise ValueError("类期货须从零净合约开始，设置 initial_shares=0")
        if self.arrival_mode not in ("fixed", "random"):
            raise ValueError("arrival_mode 必须为 fixed 或 random")
        if not isinstance(self.asset_id, str) or not self.asset_id.strip():
            raise ValueError("股票编号必须是非空字符串")
        for name, minimum in (
            ("seed", 0),
            ("steps", 0),
            ("num_agents", 1),
            ("initial_cash_cents", 0),
            ("initial_shares", 0),
            ("initial_price_cents", 1),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} 必须是大于或等于 {minimum} 的整数")
