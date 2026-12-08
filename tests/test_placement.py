import unittest

import jax
import jax.numpy as jnp

from craftax.craftax_classic.constants import Achievement, Action, BlockType
from craftax.craftax_classic.envs.craftax_state import EnvParams, StaticEnvParams
from craftax.craftax_classic.game_logic import craftax_step
from craftax.craftax_classic.track_creator import (
    craftax_step_tracked,
    initialize_tracked_state,
)
from craftax.craftax_classic.world_gen import generate_world


class PlacementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.static_params = StaticEnvParams(
            num_players=2,
            map_size=(16, 16),
            max_zombies=1,
            max_cows=0,
            max_skeletons=0,
            max_arrows=0,
        )
        cls.params = EnvParams(
            spawn_zombie_base_chance=0.0, spawn_zombie_night_chance=0.0
        )
        cls.rng = jax.random.PRNGKey(0)
        cls.initial_state = generate_world(cls.rng, cls.params, cls.static_params)
        cls.initial_state = cls.initial_state.replace(
            map=jnp.full_like(cls.initial_state.map, BlockType.GRASS.value),
            player_position=jnp.array([[4, 3], [4, 5]]),
            player_direction=jnp.array([Action.RIGHT.value, Action.LEFT.value]),
        )
        cls.step = staticmethod(jax.jit(craftax_step, static_argnums=4))

    def test_movement_and_table_placement_on_same_square(self):
        target = (4, 4)
        for builder in (0, 1):
            mover = 1 - builder
            for wood in (2, 1):
                for moves_toward_table in (True, False):
                    with self.subTest(
                        builder=builder,
                        wood=wood,
                        moves_toward_table=moves_toward_table,
                    ):
                        movement = (
                            self.initial_state.player_direction[mover]
                            if moves_toward_table
                            else Action.UP.value
                        )
                        actions = (
                            jnp.zeros_like(self.initial_state.player_direction)
                            .at[builder]
                            .set(Action.PLACE_TABLE.value)
                            .at[mover]
                            .set(movement)
                        )
                        inventory = self.initial_state.inventory
                        state = self.initial_state.replace(
                            inventory=inventory.replace(
                                wood=inventory.wood.at[builder].set(wood)
                            )
                        )
                        step_args = (
                            self.rng,
                            state,
                            actions,
                            self.params,
                            self.static_params,
                        )
                        standard, reward = self.step(*step_args)
                        tracked, tracking, tracked_reward = craftax_step_tracked(
                            *step_args, initialize_tracked_state(self.static_params)
                        )

                        placed = wood == 2
                        expected_tile = (
                            BlockType.CRAFTING_TABLE if placed else BlockType.GRASS
                        )
                        if not moves_toward_table:
                            expected_position = [
                                3,
                                int(state.player_position[mover, 1]),
                            ]
                        elif placed:
                            expected_position = state.player_position[mover].tolist()
                        else:
                            expected_position = list(target)

                        for result, rewards in (
                            (standard, reward),
                            (tracked, tracked_reward),
                        ):
                            self.assertEqual(
                                int(result.map[target]), expected_tile.value
                            )
                            self.assertEqual(
                                result.player_position[mover].tolist(),
                                expected_position,
                            )
                            self.assertEqual(
                                int(result.player_direction[mover]), int(movement)
                            )
                            self.assertEqual(
                                int(result.inventory.wood[builder]), wood - 2 * placed
                            )
                            self.assertEqual(
                                bool(
                                    result.achievements[
                                        builder, Achievement.PLACE_TABLE.value
                                    ]
                                ),
                                placed,
                            )
                            self.assertEqual(float(rewards[builder]), float(placed))
                        self.assertEqual(
                            int(tracking.table_map[target]), builder if placed else -1
                        )

    def test_stone_and_plant_placement_with_another_player_on_target(self):
        target = (4, 4)
        state = self.initial_state.replace(
            inventory=self.initial_state.inventory.replace(
                stone=jnp.array([1, 0]), sapling=jnp.array([1, 0])
            )
        )
        occupied = state.replace(
            player_position=state.player_position.at[1].set(jnp.array(target))
        )
        dead_player = occupied.replace(
            player_health=occupied.player_health.at[1].set(0)
        )
        scenarios = (
            ("standing", occupied, Action.NOOP, False),
            ("leaving", occupied, Action.UP, False),
            ("empty", state, Action.NOOP, True),
            ("dead player", dead_player, Action.NOOP, True),
        )
        placements = (
            (Action.PLACE_STONE, BlockType.STONE, "stone"),
            (Action.PLACE_PLANT, BlockType.PLANT, "sapling"),
        )
        for action, tile, material in placements:
            for scenario, initial, other_action, placed in scenarios:
                with self.subTest(action=action.name, target=scenario):
                    actions = jnp.array([action.value, other_action.value])
                    args = (self.rng, initial, actions, self.params, self.static_params)
                    standard, reward, *_ = self.step(*args)
                    tracked, _, tracked_reward = craftax_step_tracked(
                        *args, initialize_tracked_state(self.static_params)
                    )
                    other_position = (
                        [3, 4]
                        if other_action == Action.UP
                        else initial.player_position[1].tolist()
                    )
                    for result, rewards in (
                        (standard, reward),
                        (tracked, tracked_reward),
                    ):
                        self.assertEqual(
                            int(result.map[target]),
                            tile.value if placed else BlockType.GRASS.value,
                        )
                        self.assertEqual(
                            result.player_position[1].tolist(), other_position
                        )
                        self.assertEqual(
                            int(getattr(result.inventory, material)[0]), 1 - placed
                        )
                        self.assertEqual(
                            bool(
                                result.achievements[0, Achievement[action.name].value]
                            ),
                            placed,
                        )
                        self.assertEqual(float(rewards[0]), float(placed))
                        self.assertEqual(
                            int(result.growing_plants_mask.sum()),
                            int(placed and action == Action.PLACE_PLANT),
                        )
