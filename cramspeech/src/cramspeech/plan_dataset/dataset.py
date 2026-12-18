"""
The episodes a plan model learns from: the oracle conversation of each drawn
instruction, the splits of a dataset and their export.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from enum import StrEnum
from hashlib import sha256
from math import ceil
from pathlib import Path
from random import Random

from krrood.adapters.json_field import JSONField
from krrood.adapters.json_serializer import from_json, to_json
from krrood.utils import get_full_class_name
from typing_extensions import Any, Iterable, Iterator, Self, Sequence

from cramspeech.plan_dataset.command_binder import (
    ChoiceBalance,
    DrawnInstruction,
    InstructionDrawer,
    UtteranceStyle,
)
from cramspeech.plan_dataset.commands import (
    CommandCatalog,
    CommandFamily,
)
from cramspeech.plan_dataset.exceptions import (
    TooFewEpisodes,
    TooFewWorlds,
)
from cramspeech.plan_dataset.simulation import SituationKind
from cramspeech.plan_dataset.trajectories import (
    OracleTrajectoryBuilder,
    QueryStrategy,
)
from cramspeech.planning_core.conversation import PlanningConversation
from cramspeech.planning_core.eql import EqlQuery, WorldQueryEngine
from cramspeech.planning_core.world import WorldGraph


# %% episodes
class DatasetSplit(StrEnum):
    """
    The parts of a dataset, each with worlds of its own.
    """

    TRAIN = "train"
    """
    The episodes a model learns from.
    """

    VALIDATION = "validation"
    """
    The episodes that choose among the checkpoints of a training run.
    """

    TEST = "test"
    """
    The episodes that measure the final model in houses like the training houses.
    """

    OUT_OF_DISTRIBUTION = "out_of_distribution"
    """
    The episodes that measure the final model in worlds unlike the training houses.
    """

    BENCHMARK = "benchmark"
    """
    The fixed episodes that decide between the variants of a training run.
    """


class DatasetFileName(StrEnum):
    """
    The names of the files of an exported dataset.
    """

    MANIFEST = "manifest.json"
    """
    What the export asked for and what it wrote.
    """

    EPISODE_SUFFIX = ".jsonl"
    """
    The end of the name of the file of a split, which holds one episode per line.
    """


@dataclass(frozen=True, kw_only=True)
class TaskBundle:
    """
    One episode: a world, an instruction about it with its goal and plan, and the
    conversation of an oracle that plans it.
    """

    world_graph: WorldGraph
    """
    The world as the map shows it.
    """

    drawn_instruction: DrawnInstruction
    """
    The instruction with the state it starts in, its goal and its shortest plan.
    """

    conversation: PlanningConversation
    """
    The queries of the oracle, their answers and the plan.
    """

    query_strategy: QueryStrategy
    """
    How the oracle asked. An episode in which the strategy changed nothing has
    :attr:`QueryStrategy.ONE_BY_ONE`.
    """

    def shown_identifiers(self, *, queries: Sequence[EqlQuery]) -> frozenset[str]:
        """
        :param queries: The queries of a planner, in order.
        :return: The identifiers a plan may name after them: those of the drawn
            instruction, without the rooms, places and objects that no answer showed
            and the robot does not stand at.
        """
        state = self.drawn_instruction.state
        engine = WorldQueryEngine.from_snapshot(
            snapshot=state.to_believed_snapshot(world_graph=self.world_graph)
        )
        for query in queries:
            engine.execute_query(query=query)
        hidden_identifiers = (
            self.world_graph.rooms_by_identifier.keys()
            | self.world_graph.places_by_identifier.keys()
            | self.world_graph.objects_by_identifier.keys()
            | {item.identifier for item in self.world_graph.held_objects}
        ) - (engine.revealed_location_identifiers | engine.revealed_object_identifiers)
        return self.drawn_instruction.allowed_identifiers - hidden_identifiers

    def to_json_line(self) -> str:
        """
        :return: The episode as one line of JSON, the same bytes for an equal episode.
        """
        return (
            json.dumps(
                self.sort_set_items(data=to_json(self)),
                ensure_ascii=False,
            )
            + "\n"
        )

    @classmethod
    def sort_set_items(cls, *, data: Any) -> Any:
        """
        :param data: JSON data as :func:`to_json` writes it.
        :return: The data with the items of every set sorted, since a set keeps no
            order of its own.
        """
        if isinstance(data, list):
            return [cls.sort_set_items(data=item) for item in data]
        if not isinstance(data, dict):
            return data
        sorted_data = {
            key: cls.sort_set_items(data=value) for key, value in data.items()
        }
        if sorted_data.get(JSONField.COLLECTION_TYPE) in (
            get_full_class_name(set),
            get_full_class_name(frozenset),
        ):
            sorted_data[JSONField.ITEMS] = sorted(
                sorted_data[JSONField.ITEMS],
                key=lambda item: json.dumps(item, sort_keys=True),
            )
        return sorted_data

    @classmethod
    def read_json_lines(cls, *, path: Path) -> list[TaskBundle]:
        """
        :param path: The file of a split.
        :return: Its episodes, in order.
        """
        return [
            from_json(json.loads(line))
            for line in path.read_text(encoding="utf-8").splitlines()
        ]

    @classmethod
    def read_split(
        cls,
        *,
        dataset_directory: Path,
        split: DatasetSplit,
        first_episode: int = 0,
        episode_count: int | None = None,
    ) -> list[TaskBundle]:
        """
        :param dataset_directory: The directory a dataset was exported to.
        :param split: The split to read from.
        :param first_episode: The position of the first episode to read.
        :param episode_count: How many episodes to read, or none for all that follow.
        :return: The episodes, in order.
        :raises TooFewEpisodes: If the split ends before the last one.
        """
        episodes = cls.read_json_lines(
            path=dataset_directory / f"{split}{DatasetFileName.EPISODE_SUFFIX}"
        )
        end_episode = (
            len(episodes) if episode_count is None else first_episode + episode_count
        )
        if len(episodes) < end_episode:
            raise TooFewEpisodes(
                needed_count=end_episode, available_count=len(episodes)
            )
        return episodes[first_episode:end_episode]


@dataclass(kw_only=True)
class EpisodeGenerator:
    """
    Draws the episodes of the splits of a dataset, so that no world and no instruction
    belongs to two splits.
    """

    catalog: CommandCatalog
    """
    The commands the instructions are made of.
    """

    seed: int
    """
    Makes the episodes of each split the same on every run.
    """

    episodes_per_world: int = 2
    """
    The most episodes one world gives.
    """

    maximum_draws_per_world: int = 20
    """
    How often an instruction is drawn in one world before the next world is taken.
    """

    maximum_expanded_states: int = 2000
    """
    How many nodes the search for the plan of one command expands before the draw is
    given up.
    """

    split_by_world: dict[str, DatasetSplit] = field(default_factory=dict)
    """
    The split each world so far belongs to, by the digest of the world.
    """

    split_by_instruction: dict[str, DatasetSplit] = field(default_factory=dict)
    """
    The split each instruction so far belongs to, by its sentence in lower case.
    """

    stream_name: str = ""
    """
    Tells the draws of one shard of a split from those of every other shard.
    """

    strategy_shares: dict[QueryStrategy, float] = field(
        default_factory=lambda: {
            QueryStrategy.ONE_BY_ONE: 0.5,
            QueryStrategy.BATCHED: 0.2,
            QueryStrategy.SPECIFIC: 0.2,
            QueryStrategy.RECOVERING: 0.1,
        }
    )
    """
    The share of the episodes each query strategy gets.
    """

    maximum_query_turn_count: int = 8
    """
    The most turns of queries of a conversation, as many as the inference allows. An
    instruction that needs more is asked in batches.
    """

    def generate_split(
        self,
        *,
        split: DatasetSplit,
        world_graphs: Iterable[WorldGraph],
        episode_count: int,
    ) -> list[TaskBundle]:
        """
        :param split: The split to draw.
        :param world_graphs: The worlds of the split, of which those of another split
            are passed over.
        :param episode_count: How many episodes the split gets.
        :return: The episodes, in the order of their worlds.
        :raises TooFewWorlds: If the worlds give fewer episodes.
        """
        drawer = InstructionDrawer(
            catalog=self.catalog,
            random_number_generator=Random(f"{self.seed}:{split}:{self.stream_name}"),
            maximum_expanded_states=self.maximum_expanded_states,
        )
        strategy_balance = ChoiceBalance(shares=self.strategy_shares)
        episodes = []
        for world_graph in world_graphs:
            if (
                self.split_by_world.setdefault(world_graph.source_digest, split)
                != split
            ):
                continue
            episodes += self.draw_world_episodes(
                split=split,
                world_graph=world_graph,
                drawer=drawer,
                strategy_balance=strategy_balance,
                episode_count=min(
                    self.episodes_per_world, episode_count - len(episodes)
                ),
            )
            if len(episodes) == episode_count:
                return episodes
        raise TooFewWorlds(
            split_name=split,
            episode_count=episode_count,
            generated_count=len(episodes),
        )

    def draw_world_episodes(
        self,
        *,
        split: DatasetSplit,
        world_graph: WorldGraph,
        drawer: InstructionDrawer,
        strategy_balance: ChoiceBalance[QueryStrategy],
        episode_count: int,
    ) -> list[TaskBundle]:
        """
        :param split: The split the episodes belong to.
        :param world_graph: The world of the episodes.
        :param drawer: Draws the instructions of the split.
        :param strategy_balance: Chooses how the oracle asks, and keeps count.
        :param episode_count: How many episodes the world gives at most.
        :return: Episodes with different instructions that no other split has.
        """
        episodes: list[TaskBundle] = []
        sentences: set[str] = set()
        for _ in range(self.maximum_draws_per_world):
            if len(episodes) == episode_count:
                break
            drawn_instruction = drawer.draw(world_graph=world_graph)
            if drawn_instruction is None:
                continue
            sentence = drawn_instruction.sentence.casefold()
            if (
                sentence in sentences
                or self.split_by_instruction.setdefault(sentence, split) != split
            ):
                continue
            sentences.add(sentence)
            drawer.record_kept_instruction(drawn_instruction=drawn_instruction)
            strategy = strategy_balance.choose_rarest(
                random_number_generator=drawer.random_number_generator
            )
            builder = OracleTrajectoryBuilder(
                world_graph=world_graph, strategy=strategy
            )
            conversation = builder.build_conversation(
                drawn_instruction=drawn_instruction
            )
            if len(conversation.exchanges) > self.maximum_query_turn_count:
                strategy = QueryStrategy.BATCHED
                conversation = replace(builder, strategy=strategy).build_conversation(
                    drawn_instruction=drawn_instruction
                )
            if strategy is not QueryStrategy.ONE_BY_ONE and conversation == replace(
                builder, strategy=QueryStrategy.ONE_BY_ONE
            ).build_conversation(drawn_instruction=drawn_instruction):
                strategy = QueryStrategy.ONE_BY_ONE
            strategy_balance.record_choice(choice=strategy)
            episodes.append(
                TaskBundle(
                    world_graph=world_graph,
                    drawn_instruction=drawn_instruction,
                    conversation=conversation,
                    query_strategy=strategy,
                )
            )
        return episodes

    def claim_episodes(
        self, *, split: DatasetSplit, episodes: Iterable[TaskBundle]
    ) -> None:
        """
        :param split: A split that has been drawn.
        :param episodes: Its episodes, whose world and instruction no later split draws.
        """
        for episode in episodes:
            self.split_by_world[episode.world_graph.source_digest] = split
            self.split_by_instruction[episode.drawn_instruction.sentence.casefold()] = (
                split
            )


# %% worlds
@dataclass(kw_only=True)
class WorldGraphSource(ABC):
    """
    Worlds that a split draws its episodes in, which can be read in stripes.
    """

    @abstractmethod
    def read_world_graphs(
        self, *, start: int = 0, stride: int = 1
    ) -> Iterator[WorldGraph]:
        """
        :param start: The number of the first world to take.
        :param stride: How many worlds lie between two that are taken, plus one.
        :return: Every *stride*-th world from *start* on, in order. The worlds in
            between are skipped before they are parsed.
        """


# %% export
@dataclass(frozen=True, kw_only=True)
class SplitSource:
    """
    The worlds of one split and how many episodes they give.
    """

    split: DatasetSplit
    """
    The split.
    """

    world_source: WorldGraphSource
    """
    The worlds the split draws its episodes in.
    """

    episode_count: int
    """
    How many episodes the split gets.
    """


@dataclass(frozen=True, kw_only=True)
class SplitSummary:
    """
    What the file of a split holds.
    """

    episode_count: int
    """
    How many episodes the split holds.
    """

    file_digest: str
    """
    The SHA-256 digest of the file of the split, which proves that it is unchanged.
    """

    distinct_sentence_count: int
    """
    How many different instructions the episodes have, ignoring case.
    """

    command_family_counts: dict[CommandFamily, int]
    """
    How many commands each family of commands gave.
    """

    situation_counts: dict[SituationKind, int]
    """
    How many episodes each situation gave.
    """

    style_counts: dict[UtteranceStyle, int]
    """
    How many episodes each way of speaking gave.
    """

    strategy_counts: dict[QueryStrategy, int]
    """
    How many episodes each query strategy gave.
    """

    query_counts: dict[int, int]
    """
    How many episodes asked a number of queries, the mistakes not counted.
    """

    @classmethod
    def from_episodes(
        cls,
        *,
        episodes: Sequence[TaskBundle],
        file_digest: str,
        catalog: CommandCatalog,
    ) -> Self:
        """
        :param episodes: The episodes of a split, in the order of its file.
        :param file_digest: The digest of the file.
        :param catalog: The commands the instructions are made of.
        :return: The counts over the episodes.
        """
        return cls(
            episode_count=len(episodes),
            file_digest=file_digest,
            distinct_sentence_count=len(
                {episode.drawn_instruction.sentence.casefold() for episode in episodes}
            ),
            command_family_counts=dict(
                Counter(
                    catalog.family_by_path[path]
                    for episode in episodes
                    for path in episode.drawn_instruction.command_paths
                )
            ),
            situation_counts=dict(
                Counter(
                    episode.drawn_instruction.situation_kind for episode in episodes
                )
            ),
            style_counts=dict(
                Counter(episode.drawn_instruction.style for episode in episodes)
            ),
            strategy_counts=dict(
                Counter(episode.query_strategy for episode in episodes)
            ),
            query_counts=dict(
                sorted(
                    Counter(
                        len(episode.conversation.queries) for episode in episodes
                    ).items()
                )
            ),
        )


@dataclass(frozen=True, kw_only=True)
class DatasetManifest:
    """
    What an export asked for and what it wrote.
    """

    seed: int
    """
    The seed of the episodes.
    """

    splits: dict[DatasetSplit, SplitSummary]
    """
    What the file of each split holds.
    """


@dataclass(frozen=True, kw_only=True)
class ShardTask:
    """
    One shard of a split source: the episodes of a stripe of its worlds, which a worker
    process can draw alone.
    """

    generator: EpisodeGenerator
    """
    Draws the shard, with the worlds and instructions that earlier splits have taken.
    """

    split: DatasetSplit
    """
    The split of the shard.
    """

    world_source: WorldGraphSource
    """
    The worlds of the whole split source.
    """

    shard_number: int
    """
    Which stripe of the worlds the shard draws in.
    """

    shard_count: int
    """
    How many shards the split source has, which is the stride of the stripes.
    """

    episode_count: int
    """
    How many episodes the shard draws.
    """

    def draw_episodes(self) -> list[TaskBundle]:
        """
        :return: The episodes of the shard.
        """
        return self.generator.generate_split(
            split=self.split,
            world_graphs=self.world_source.read_world_graphs(
                start=self.shard_number, stride=self.shard_count
            ),
            episode_count=self.episode_count,
        )


@dataclass(kw_only=True)
class DatasetExporter:
    """
    Writes the splits of a dataset into a folder, one file per split and a manifest.
    """

    output_directory: Path
    """
    The folder the files go into.
    """

    generator: EpisodeGenerator
    """
    Draws the episodes.
    """

    worker_count: int = 1
    """
    How many processes draw at once. It changes the speed of the export, never its
    files.
    """

    episodes_per_shard: int = 100
    """
    How many episodes one shard draws.
    """

    def export(self, *, split_sources: Sequence[SplitSource]) -> DatasetManifest:
        """
        :param split_sources: The worlds of the splits, in the order they are drawn,
            so that an earlier split keeps a world or an instruction that a later one
            draws too. The episodes of several sources of one split share its file.
        :return: The manifest, which is written next to the files of the splits.
        """
        episodes_by_split: dict[DatasetSplit, list[TaskBundle]] = {}
        for source_number, source in enumerate(split_sources):
            episodes = self.draw_source(source=source, source_number=source_number)
            self.generator.claim_episodes(split=source.split, episodes=episodes)
            episodes_by_split.setdefault(source.split, []).extend(episodes)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        summaries = {}
        for split, episodes in episodes_by_split.items():
            text = "".join(episode.to_json_line() for episode in episodes)
            (
                self.output_directory / f"{split}{DatasetFileName.EPISODE_SUFFIX}"
            ).write_text(text, encoding="utf-8")
            summaries[split] = SplitSummary.from_episodes(
                episodes=episodes,
                file_digest=sha256(text.encode()).hexdigest(),
                catalog=self.generator.catalog,
            )
        manifest = DatasetManifest(seed=self.generator.seed, splits=summaries)
        (self.output_directory / DatasetFileName.MANIFEST).write_text(
            json.dumps(to_json(manifest), indent=2), encoding="utf-8"
        )
        return manifest

    def draw_source(
        self, *, source: SplitSource, source_number: int
    ) -> list[TaskBundle]:
        """
        :param source: The worlds of a split and how many episodes they give.
        :param source_number: The place of the source among all sources of the export.
        :return: Its episodes, drawn in shards of :attr:`episodes_per_shard`, each with
            a generator of its own. The shards are the same for any number of workers.
        """
        shard_count = ceil(source.episode_count / self.episodes_per_shard)
        tasks = [
            ShardTask(
                generator=replace(
                    self.generator,
                    stream_name=f"{source_number}:{shard_number}",
                    split_by_world=dict(self.generator.split_by_world),
                    split_by_instruction=dict(self.generator.split_by_instruction),
                ),
                split=source.split,
                world_source=source.world_source,
                shard_number=shard_number,
                shard_count=shard_count,
                episode_count=min(
                    self.episodes_per_shard,
                    source.episode_count - shard_number * self.episodes_per_shard,
                ),
            )
            for shard_number in range(shard_count)
        ]
        if self.worker_count == 1:
            shards = list(map(ShardTask.draw_episodes, tasks))
        else:
            with ProcessPoolExecutor(max_workers=self.worker_count) as pool:
                shards = list(pool.map(ShardTask.draw_episodes, tasks))
        return [episode for shard in shards for episode in shard]
