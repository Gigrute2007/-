"""行为表的数据字典与可见时间。每个新增字段都须明确用途。"""

import pandas as pd

from representation import BOOK_TARGETS, RAW_FIELDS, RULE_DERIVED, RULE_FEATURES


DESCRIPTIONS = {
    "experiment_id": "实验唯一标识", "time": "决策时点 t", "agent_id": "主体编号",
    "seed": "实验随机种子", "scenario": "规则场景，禁止用名称代替规则特征",
    "split": "训练、验证或测试集合", "train_single": "单规则训练选择标记",
    "train_multi": "等样本量的多规则训练选择标记",
    "return": "上一步价格变化 / 上期价格", "mean_gap": "近五个已知价格均值减现价，再除以现价",
    "volume": "上步成交量按当前价折算 / 初始市场权益",
    "imbalance": "五档买卖量之差 / 总深度，空簿填零",
    "has_depth": "任一侧有报价为1", "spread": "最优卖价减最优买价，再除以现价，缺边填零",
    "two_sided": "两侧同时有报价为1", "previous_side": "本主体上一申报方向，初始为0",
    "position": "有符号净头寸按现价折算 / 初始个人权益", "cash": "个人账面现金 / 初始个人权益",
    "free_cash": "扣除保证金及挂单预留后的现金 / 初始个人权益",
    "signal": "外部信号百分点 / 100", "has_limit": "存在限幅为1，区分不限幅和零限幅",
    "limit": "单边涨跌幅基点 / 10000", "upper_gap": "距时段上界差价 / 现价，无限幅填零",
    "lower_gap": "距时段下界差价 / 现价，无限幅填零", "fee": "单边手续费基点 / 10000",
    "short_allowed": "允许做空为1", "short_cap": "最大空头数量按现价折算 / 初始个人权益",
    "margin": "保证金率，现货为0", "is_contract": "类期货为1，股票为0",
    "bid_depth": "五档买量按现价折算 / 初始市场权益", "ask_depth": "五档卖量按现价折算 / 初始市场权益",
    "free_sell": "可用卖出额度按现价折算 / 初始个人权益", "reserved": "挂单冻结与保证金之和 / 初始个人权益",
    "live": "个人在簿单数", "session_progress": "本时段已完成步数 / 时段步数",
    "previous_operation": "本主体上次操作码，初始为0", "ttl": "订单有效步数，含提交步",
    "session_length": "固定参考价时段的步数",
    "y_side": "卖出-1，无方向申报0，买入1。撤单及持有均为0",
    "y_aggressiveness": "方向乘以限价相对现价偏离；仅对方向申报有效",
    "y_size": "申报数量按当前价折算 / 初始个人权益；仅对方向申报有效",
    "y_has_order": "提交或替换为1，持有和撤单为0，含遭拒的申报意图",
    "y_operation": "0持有，1提交，2撤单，3撤旧重报。表示意图，不保证受理",
}
RAW = dict(zip(RAW_FIELDS, [
    "上一步价差", "近期均价减现价", "上步成交量", "五档买量减卖量", "双边报价价差，缺边填零",
    "净头寸", "现金", "可用现金", "距上界差价", "距下界差价", "空头额度上限", "五档买量",
    "五档卖量", "可卖数量", "保证金及挂单冻结金额",
], strict=True))


def dictionary(samples: pd.DataFrame) -> pd.DataFrame:
    rows = []
    quantities = {"volume", "imbalance", "position", "short_cap", "bid_depth", "ask_depth", "free_sell"}
    for col in samples.columns:
        prefix, _, key = col.partition("_")
        tag, unit, timing = "索引/划分", "标识", "仅整理时使用"
        if prefix in ("x", "raw"):
            timing = "t 决策前"
            tag = "规则或规则派生" if "x_" + key in RULE_FEATURES + RULE_DERIVED else "状态"
            if prefix == "raw":
                unit = "股或合约份数" if key in quantities else "分"
                text = RAW[key]
            else:
                unit = "比例或无量纲"
                if key in {"session_length", "ttl"}:
                    unit = "步"
                elif key == "live":
                    unit = "张"
                elif key in {"previous_operation", "previous_side", "short_allowed", "is_contract",
                             "has_limit", "two_sided", "has_depth"}:
                    unit = "类别码"
                text = DESCRIPTIONS[key]
        else:
            text = DESCRIPTIONS[col]
            if col in BOOK_TARGETS:
                tag, timing = "目标", "t 决策产生，禁止输入"
                unit = "比例" if col in {"y_size", "y_aggressiveness"} else "类别码"
        rows.append({"字段": col, "用途": tag, "可见时点": timing, "单位": unit,
                     "适用市场": "股票与类期货", "定义": text})
    return pd.DataFrame(rows)
