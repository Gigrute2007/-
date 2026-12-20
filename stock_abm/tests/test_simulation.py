"""从一组主体决策开始，核对完整实验、三张数据表和监督学习接口。"""

import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from config import Config, Environment, MarketRules
from dataset import JSON_COLUMNS, build_tables, export_tables, supervised_xy, tables_from_result
from order import Action, Side
from simulation import SimulationResult, run_simulation
from strategy import DecisionView, RuleStrategy


def tables(result: SimulationResult) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return tables_from_result(result)


class SimulationTests(unittest.TestCase):
    def test_shuffle_has_an_independent_stream_and_records_every_rank(self) -> None:
        class DrawOnly:
            def decide(self, view: DecisionView, rng: np.random.Generator) -> Action:
                # 固定报价，隔离成交后账户和价格的反馈，只比较各主体抽到的随机数。
                return Action(Side.BUY if view.agent_id % 2 else Side.SELL,
                              100, int(rng.integers(1, 5)))

        config = Config(steps=12, num_agents=5)
        fixed = run_simulation(config, strategy_factory=lambda _: DrawOnly())
        shuffled = replace(config, arrival_mode="random")
        result = run_simulation(shuffled, strategy_factory=lambda _: DrawOnly())
        self.assertEqual(result, run_simulation(shuffled, strategy_factory=lambda _: DrawOnly()))
        self.assertEqual(fixed.actions, result.actions)
        self.assertNotEqual(fixed.arrival_orders, result.arrival_orders)
        events, _, transitions = tables(result)
        for t, sequence in enumerate(result.arrival_orders):
            ranks = [transitions.at[t, f"arrival_rank_a{i}"] for i in sequence]
            self.assertEqual(ranks, [1, 2, 3, 4, 5])
            submitted = events.loc[(events.timestamp == t + 1) &
                                   events.event_type.str.endswith("_submitted"), "agent_id"]
            self.assertEqual(tuple(submitted), sequence)
        self.assertTrue(transitions.arrival_mode.eq("random").all())
        x, _ = supervised_xy(transitions)
        self.assertFalse(any(c.startswith("arrival_") for c in x))

    def test_random_order_cannot_be_fabricated_or_mislabeled(self) -> None:
        with self.assertRaises(ValueError):
            Config(arrival_mode="unknown")
        result = run_simulation(Config(num_agents=2, steps=1))
        inputs = (result.states, result.actions, result.events, result.environments, "unit")
        with self.assertRaises(ValueError):
            build_tables(*inputs, arrival_mode="random")
        for sequence in [(2, 1), (1, 1), (True, 2)]:
            with self.assertRaises(ValueError):
                build_tables(*inputs, arrival_mode="fixed", arrival_orders=[sequence])

    def test_seed_reproduces_actions_events_states_and_tables(self) -> None:
        config = Config(steps=30)
        first = run_simulation(config)
        second = run_simulation(config)
        self.assertEqual(first, second)
        for first_table, second_table in zip(tables(first), tables(second)):
            pd.testing.assert_frame_equal(first_table, second_table)
        changed = run_simulation(replace(config, seed=config.seed + 1))
        self.assertNotEqual(first.actions, changed.actions)
        self.assertNotEqual(first.states, changed.states)

    def test_every_step_balances_and_agrees_with_trade_tape(self) -> None:
        config = Config(steps=40)
        result = run_simulation(config)
        last_price = config.initial_price_cents
        for state in result.states:
            with self.subTest(time=state["time"]):
                cash = [state[f"a{i}_cash_cents"] for i in range(1, config.num_agents + 1)]
                shares = [state[f"a{i}_shares"] for i in range(1, config.num_agents + 1)]
                self.assertTrue(all(v >= 0 for v in cash + shares))
                self.assertEqual(sum(cash), state["total_cash_cents"])
                self.assertEqual(sum(shares), state["total_shares"])
                self.assertEqual(sum(cash), config.num_agents * config.initial_cash_cents)
                self.assertEqual(sum(shares), config.num_agents * config.initial_shares)
                fills = [r["parameters"] for r in result.events
                         if r["timestamp"] == state["time"] and r["event_type"] == "trade"]
                self.assertEqual(state["trade_count"], len(fills))
                self.assertEqual(state["volume"], sum(f["quantity"] for f in fills))
                if fills:
                    last_price = fills[-1]["price_cents"]
                self.assertEqual(state["price_cents"], last_price)

    def test_rule_strategy_reaches_short_floor_with_clipped_order(self) -> None:
        # 初始均无股票；看空的规则主体与另一主体成交，会得到真实的负持仓。
        class Buyer:
            def decide(self, view: DecisionView, rng: np.random.Generator) -> Action:
                return Action(Side.BUY, view.price_cents, 3)

        rules = MarketRules(allow_short=True, max_short_shares=3, price_limit_bps=0)
        config = Config(num_agents=2, steps=2, initial_shares=0, initial_cash_cents=10_000,
                        initial_price_cents=100, rules=rules)
        result = run_simulation(config, strategy_factory=lambda i: RuleStrategy() if i == 1 else Buyer(),
                                environment_at=lambda _: Environment(-100))
        self.assertEqual(result.actions[0][1], Action(Side.SELL, 100, 3))
        self.assertEqual(result.actions[1][1], Action(Side.HOLD))
        self.assertEqual((result.states[1]["a1_shares"], result.states[1]["a2_shares"]), (-3, 3))
        self.assertEqual(result.states[1]["total_cash_cents"], 20_000)
        self.assertEqual(result.states[1]["total_shares"], 0)
        self.assertEqual(sum(e["event_type"] == "trade" for e in result.events), 1)
        active = replace(config, num_agents=6, steps=16)
        first, second = run_simulation(active), run_simulation(active)
        self.assertEqual(first, second)
        self.assertNotEqual(first.actions, run_simulation(replace(active, seed=700)).actions)

    def test_rule_strategy_can_cover_with_limited_cash_and_negative_equity(self) -> None:
        # 净值为 150 - 3×100 = -150 分；涨跌幅锁定时 150 分最多买回一股。
        rules = MarketRules(allow_short=True, max_short_shares=5, price_limit_bps=0)
        view = DecisionView(agent_id=1, cash_cents=150, shares=-3, price_cents=100,
                            time=0, environment=Environment(-100), rules=rules)
        rng = np.random.default_rng(7)
        self.assertEqual(RuleStrategy().decide(view, rng), Action(Side.BUY, 100, 1))
        self.assertEqual(RuleStrategy().decide(replace(view, cash_cents=0), rng), Action(Side.HOLD))

    def test_every_transition_uses_consecutive_states_and_joint_decision(self) -> None:
        config = Config(num_agents=4, steps=12)
        result = run_simulation(config, experiment_id="panel", environment_at=lambda t: Environment(t - 5))
        events, states, transitions = tables(result)
        x, y = supervised_xy(transitions)
        self.assertEqual((len(states), len(transitions), len(x), len(y)), (13, 12, 12, 12))
        fields = set(result.states[0]) - {"time"}
        expected_action_fields = {f"action_a{i}_{field}" for i in range(1, config.num_agents + 1)
                                  for field in ("side", "quantity", "limit_cents")}
        self.assertEqual(set(x.columns), {f"state_{k}" for k in fields} | expected_action_fields | {"env_signal"})
        self.assertEqual(set(y.columns), {f"next_{k}" for k in fields})
        self.assertTrue(all(pd.api.types.is_numeric_dtype(dtype) for dtype in [*x.dtypes, *y.dtypes]))
        for step in range(config.steps):
            with self.subTest(step=step):
                row = transitions.iloc[step]
                self.assertEqual((row["experiment_id"], row["time"], row["end_time"]), ("panel", step, step + 1))
                self.assertEqual(x.at[step, "env_signal"], step - 5)
                for field in fields:
                    self.assertEqual(x.at[step, f"state_{field}"], states.at[step, field])
                    self.assertEqual(y.at[step, f"next_{field}"], states.at[step + 1, field])
                for identity, action in result.actions[step].items():
                    self.assertEqual(x.at[step, f"action_a{identity}_side"], int(action.side))
                    self.assertEqual(x.at[step, f"action_a{identity}_limit_cents"], action.limit_cents)
                    self.assertEqual(x.at[step, f"action_a{identity}_quantity"], action.quantity)
                ids = events.loc[events["timestamp"] == step + 1, "event_id"].tolist()
                self.assertEqual(row["event_count"], len(ids))
                if ids:
                    self.assertEqual(list(range(row["first_event_id"], row["last_event_id"] + 1)), ids)
                else:
                    self.assertTrue(pd.isna(row["first_event_id"]) and pd.isna(row["last_event_id"]))

    def test_zero_steps_and_hold_only_preserve_schemas(self) -> None:
        class AlwaysHold:
            def decide(self, view: DecisionView, rng: np.random.Generator) -> Action:
                return Action(Side.HOLD)

        config = Config(num_agents=1, initial_cash_cents=0, initial_shares=0, steps=3)
        empty = run_simulation(replace(config, steps=0))
        holds = run_simulation(config, strategy_factory=lambda _: AlwaysHold())
        empty_events, initial, empty_transitions = tables(empty)
        hold_events, history, hold_transitions = tables(holds)
        self.assertEqual(len(initial), 1)
        self.assertEqual(len(history), 4)
        self.assertEqual(len(hold_transitions), 3)
        self.assertTrue(empty_events.empty and hold_events.empty and empty_transitions.empty)
        self.assertEqual(list(empty_events.columns), list(hold_events.columns))
        self.assertEqual(list(empty_transitions.columns), list(hold_transitions.columns))
        self.assertTrue((hold_transitions["event_count"] == 0).all())
        self.assertTrue(hold_transitions[["first_event_id", "last_event_id"]].isna().all().all())
        self.assertTrue((history["price_cents"] == config.initial_price_cents).all())
        self.assertTrue(hold_transitions["rule_price_limit_bps"].isna().all())
        for empty_values, hold_values in zip(supervised_xy(empty_transitions), supervised_xy(hold_transitions)):
            self.assertEqual(empty_values.shape, (0, hold_values.shape[1]))
            self.assertTrue(all(pd.api.types.is_numeric_dtype(dtype) for dtype in empty_values.dtypes))

    def test_csv_round_trip_preserves_json_and_nullable_identifiers(self) -> None:
        result = run_simulation(Config(steps=8, asset_id="教学股票"), experiment_id="实验甲")
        events, states, transitions = tables(result)
        self.assertTrue(any(r["related_event_id"] is not None for r in result.events))
        self.assertTrue(any(r["agent_id"] is None for r in result.events))
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            export_tables(events, states, transitions, folder)
            with (folder / "events.csv").open(encoding="utf-8-sig", newline="") as file:
                records = list(csv.DictReader(file))
            self.assertEqual(len(records), len(result.events))
            for original, record in zip(result.events, records):
                self.assertEqual(record["experiment_id"], "实验甲")
                self.assertEqual(record["asset_id"], "教学股票")
                for column in ("event_id", "timestamp", "agent_id", "related_event_id"):
                    expected = "" if original[column] is None else str(original[column])
                    self.assertEqual(record[column], expected)
                for column in JSON_COLUMNS:
                    self.assertEqual(json.loads(record[column]), original[column])
            read_states = pd.read_csv(folder / "market_states.csv", encoding="utf-8-sig")
            read_transitions = pd.read_csv(folder / "transitions.csv", encoding="utf-8-sig",
                                           dtype={"first_event_id": "Int64", "last_event_id": "Int64"})
            pd.testing.assert_frame_equal(read_states, states)
            pd.testing.assert_frame_equal(read_transitions, transitions)

    def test_strategies_observe_opening_accounts_price_and_environment(self) -> None:
        observations: dict[tuple[int, int], DecisionView] = {}

        class RecordingStrategy:
            def decide(self, view: DecisionView, rng: np.random.Generator) -> Action:
                observations[view.time, view.agent_id] = view
                if view.agent_id == 1:
                    return Action(Side.SELL, view.price_cents + 1, 1)
                return Action(Side.BUY, view.price_cents + 2, 1)

        rules = MarketRules(allow_short=True, max_short_shares=5, price_limit_bps=250)
        config = Config(num_agents=2, steps=4, rules=rules)
        result = run_simulation(config, strategy_factory=lambda _: RecordingStrategy(),
                                environment_at=lambda t: Environment(signal=2 * t - 1))
        self.assertEqual(len(observations), 2 * config.steps)
        self.assertEqual(result.rules, rules)
        _, _, transitions = tables(result)
        for field, value in [("rule_allow_short", True), ("rule_max_short_shares", 5),
                             ("rule_price_limit_bps", 250)]:
            self.assertTrue((transitions[field] == value).all(), field)
        for t in range(config.steps):
            # 每期都会改变成交价，两位投资者决策时都应看到相同的期初价格。
            self.assertEqual(result.states[t + 1]["price_cents"], config.initial_price_cents + t + 1)
            for i in (1, 2):
                view = observations[t, i]
                self.assertEqual(view.rules, rules)
                self.assertEqual(view.environment.signal, 2 * t - 1)
                self.assertEqual(view.price_cents, result.states[t]["price_cents"])
                self.assertEqual(view.cash_cents, result.states[t][f"a{i}_cash_cents"])
                self.assertEqual(view.shares, result.states[t][f"a{i}_shares"])


if __name__ == "__main__":
    unittest.main()
