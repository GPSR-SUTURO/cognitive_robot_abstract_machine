"""
Reads ProcTHOR houses into world graphs, puts objects into the CRAM maps and exports
the dataset.

This is the only module of the plan dataset that needs the semantic digital twin.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import sys
from collections import Counter
from dataclasses import dataclass, field, replace
from enum import Enum, StrEnum
from functools import cached_property
from hashlib import sha256
from itertools import cycle, islice
from pathlib import Path
from random import Random

from krrood.code_generation.naming import to_snake_case
from semantic_digital_twin.predefined_maps.apartment_environment import (
    ApartmentEnvironment,
)
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.semantic_annotations import semantic_annotations
from semantic_digital_twin.semantic_annotations.mixins import (
    IsGraspable,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Apple,
    Armchair,
    Bottle,
    Bowl,
    Cup,
    Furniture,
    Knife,
    Mug,
    Plate,
    SaltContainer,
    Sponge,
    Spoon,
    TrashCan,
    TumbleDryer,
)
from semantic_digital_twin.world_description.world_entity import (
    SemanticAnnotation,
)
from semantic_digital_twin.world_source import WorldSource
from typing_extensions import Any, Iterator, Self

from cramspeech.inference.world_reader import (
    HouseholdItemType,
    WorldGraphBuilder,
    WorldGraphReader,
    type_name_to_room_kind,
    type_name_to_words,
)
from cramspeech.plan_dataset.commands import (
    CommandCatalog,
)
from cramspeech.plan_dataset.dataset import (
    DatasetExporter,
    DatasetSplit,
    EpisodeGenerator,
    SplitSource,
    WorldGraphSource,
)
from cramspeech.planning_core.conversation import MultiTurnChatFormatter
from cramspeech.planning_core.world import (
    PlaceCapability,
    PlaceNode,
    WorldGraph,
)


# %% ProcTHOR types
@dataclass(frozen=True)
class ProcthorRenaming:
    """
    A type that ProcTHOR and CRAM call by different names.
    """

    procthor_name: str
    """
    The name in ProcTHOR.
    """

    cram_name: str
    """
    The name in CRAM.
    """


class RenamedProcthorType(ProcthorRenaming, Enum):
    """
    The ProcTHOR types that CRAM calls by another name.
    """

    ARMCHAIR = "ArmChair", Armchair.__name__
    """
    The same furniture in another spelling.
    """

    BASKETBALL = "BasketBall", "Basketball"
    """
    One word in English. CRAM has no class for it.
    """

    BUTTER_KNIFE = "ButterKnife", Knife.__name__
    """
    CRAM does not tell kinds of knives apart.
    """

    CLOTHES_DRYER = "ClothesDryer", TumbleDryer.__name__
    """
    The same furniture under another name.
    """

    DISH_SPONGE = "DishSponge", Sponge.__name__
    """
    CRAM does not tell kinds of sponges apart.
    """

    GARBAGE_CAN = "GarbageCan", TrashCan.__name__
    """
    The same furniture under another name.
    """

    SALT_SHAKER = "SaltShaker", SaltContainer.__name__
    """
    The same object under another name.
    """


@dataclass(frozen=True)
class ProcthorFurniture:
    """
    Furniture of ProcTHOR that CRAM has no class for.
    """

    procthor_name: str
    """
    The name in ProcTHOR.
    """

    capabilities: frozenset[PlaceCapability] = frozenset()
    """
    What the furniture can be used for.
    """


class UnmodeledProcthorFurniture(ProcthorFurniture, Enum):
    """
    The ProcTHOR types that are furniture although CRAM has no class for them.
    """

    CART = "Cart"
    """
    A cart, which ProcTHOR fixes in place.
    """

    OTTOMAN = "Ottoman", frozenset({PlaceCapability.SEAT})
    """
    A padded seat without a back.
    """

    SAFE = "Safe"
    """
    A safe, which is empty in every house.
    """

    SHELVING_UNIT = "ShelvingUnit", frozenset({PlaceCapability.SUPPORTING_SURFACE})
    """
    Open shelves on top of each other.
    """

    STOOL = "Stool", frozenset({PlaceCapability.SEAT})
    """
    A seat without a back.
    """

    TELEVISION = "Television"
    """
    A television, which ProcTHOR fixes in place.
    """

    TV_STAND = "TVStand", frozenset({PlaceCapability.SUPPORTING_SURFACE})
    """
    The low furniture a television stands on.
    """


class IgnoredProcthorType(StrEnum):
    """
    The ProcTHOR types that are left out of a world, together with what is on them.
    """

    DESK_LAMP = "DeskLamp"
    """
    A lamp on furniture.
    """

    DESKTOP = "Desktop"
    """
    A desktop computer.
    """

    FAUCET = "Faucet"
    """
    A part of a sink.
    """

    FLOOR_LAMP = "FloorLamp"
    """
    A lamp on the floor.
    """

    PAINTING = "Painting"
    """
    A picture on a wall.
    """

    PAPER_TOWEL_ROLL = "PaperTowelRoll"
    """
    A roll of kitchen paper.
    """

    PLUNGER = "Plunger"
    """
    A tool to unblock a toilet.
    """

    ROOM_DECOR = "RoomDecor"
    """
    Decoration that is on no furniture.
    """

    TABLE_TOP_DECOR = "TableTopDecor"
    """
    Decoration on furniture.
    """

    TOILET = "Toilet"
    """
    A toilet.
    """

    TOILET_PAPER = "ToiletPaper"
    """
    A roll of toilet paper.
    """


# %% ProcTHOR houses
class ProcthorKey(StrEnum):
    """
    The keys of a ProcTHOR house that are read.
    """

    ROOMS = "rooms"
    """
    The rooms of a house.
    """

    OBJECTS = "objects"
    """
    The items that stand on the floor or hang on a wall.
    """

    IDENTIFIER = "id"
    """
    The name of a room, such as ``room|4``, or of an item, such as ``Bed|4|0`` in the
    same room.
    """

    ROOM_TYPE = "roomType"
    """
    The type of a room.
    """

    POSITION = "position"
    """
    The center of an item.
    """

    HEIGHT = "y"
    """
    The coordinate of a position that points up.
    """

    CHILDREN = "children"
    """
    The items on or in an item, which is missing if there are none.
    """


@dataclass(frozen=True, kw_only=True)
class ProcthorRoom:
    """
    A room of a ProcTHOR house.
    """

    number: str
    """
    The number that the identifiers of the items in the room contain.
    """

    type_name: str
    """
    The type of the room.
    """

    @classmethod
    def from_json(cls, *, data: dict[str, Any]) -> Self:
        """
        :param data: A room of a house.
        :return: The parsed room.
        """
        _, number = data[ProcthorKey.IDENTIFIER].split("|")
        return cls(number=number, type_name=data[ProcthorKey.ROOM_TYPE])


@dataclass(frozen=True, kw_only=True)
class ProcthorItem:
    """
    A piece of furniture or an object of a ProcTHOR house.
    """

    type_name: str
    """
    The type of the item.
    """

    room_number: str
    """
    The number of the room the item is in.
    """

    center_height: float
    """
    The height of the center of the item above the floor, in meters.
    """

    held_items: tuple[ProcthorItem, ...]
    """
    The items on or in this one, without those of an ignored type.
    """

    @classmethod
    def from_json(cls, *, data: dict[str, Any]) -> Self:
        """
        :param data: An item of a house.
        :return: The parsed item.
        """
        type_name, *location_parts = data[ProcthorKey.IDENTIFIER].split("|")
        return cls(
            type_name=type_name,
            room_number=next(part for part in location_parts if part.isdigit()),
            center_height=data[ProcthorKey.POSITION][ProcthorKey.HEIGHT],
            held_items=cls.read_items(data=data.get(ProcthorKey.CHILDREN, [])),
        )

    @classmethod
    def read_items(cls, *, data: list[dict[str, Any]]) -> tuple[Self, ...]:
        """
        :param data: Items of a house.
        :return: The parsed items, without those of an ignored type.
        """
        ignored_types = set(IgnoredProcthorType)
        items = (cls.from_json(data=item) for item in data)
        return tuple(item for item in items if item.type_name not in ignored_types)


@dataclass(kw_only=True)
class ProcthorWorldGraphSource(WorldGraphSource):
    """
    Reads the houses of a ProcTHOR archive.
    """

    archive_path: Path
    """
    A compressed file with one house in JSON per line, such as ``train.jsonl.gz``.
    """

    first_house: int = 0
    """
    The number of the first house of the archive the source reads.
    """

    end_house: int | None = None
    """
    The number after the last house the source reads, or none for all houses to the
    end of the archive.
    """

    top_height_tolerance: float = 0.02
    """
    How far the center of an object on top of furniture may be below the top, in meters.
    """

    @cached_property
    def item_types(self) -> dict[str, HouseholdItemType]:
        """
        The types of furniture and of objects with a class, by their ProcTHOR name.
        """
        modeled_types = {
            name: HouseholdItemType.from_annotation_class(annotation_class=value)
            for name, value in vars(semantic_annotations).items()
            if isinstance(value, type) and issubclass(value, SemanticAnnotation)
        }
        unmodeled_furniture = {
            furniture.procthor_name: HouseholdItemType(
                label=type_name_to_words(type_name=furniture.procthor_name),
                category_labels=(type_name_to_words(type_name=Furniture.__name__),),
                is_place=True,
                capabilities=furniture.capabilities,
            )
            for furniture in UnmodeledProcthorFurniture
        }
        renamed_types = {
            renamed.procthor_name: modeled_types.get(
                renamed.cram_name,
                HouseholdItemType(
                    label=type_name_to_words(type_name=renamed.cram_name)
                ),
            )
            for renamed in RenamedProcthorType
        }
        return modeled_types | unmodeled_furniture | renamed_types

    def read_world_graphs(
        self, *, start: int = 0, stride: int = 1
    ) -> Iterator[WorldGraph]:
        """
        :raises UnknownRoomKind: If a house has a room of no known kind.
        """
        archive_name, *_ = self.archive_path.name.split(".")
        with gzip.open(self.archive_path) as archive:
            for house_number, line in islice(
                enumerate(archive), self.first_house + start, self.end_house, stride
            ):
                yield self.read_house(
                    line=line.rstrip(),
                    world_identifier=f"{archive_name}_{house_number:05}",
                )

    def read_house(self, *, line: bytes, world_identifier: str) -> WorldGraph:
        """
        :param line: A house in JSON.
        :param world_identifier: The name of the house.
        :return: The graph of the house.
        :raises UnknownRoomKind: If the house has a room of no known kind.
        """
        house = json.loads(line)
        builder = WorldGraphBuilder()
        rooms = [ProcthorRoom.from_json(data=room) for room in house[ProcthorKey.ROOMS]]
        floors = {
            room.number: builder.add_room(
                kind=type_name_to_room_kind(type_name=room.type_name)
            )
            for room in rooms
        }
        for item in ProcthorItem.read_items(data=house[ProcthorKey.OBJECTS]):
            self.add_item(
                item=item,
                place=floors[item.room_number],
                is_enclosed=False,
                builder=builder,
            )
        return builder.build(
            world_identifier=world_identifier,
            source_digest=sha256(line).hexdigest(),
        )

    def add_item(
        self,
        *,
        item: ProcthorItem,
        place: PlaceNode,
        is_enclosed: bool,
        builder: WorldGraphBuilder,
    ) -> None:
        """
        Add an item and everything it holds. An item that holds something is a place.

        :param item: The item to add.
        :param place: The place the item is at.
        :param is_enclosed: Whether the place hides the item while it is closed.
        :param builder: Collects the world.
        """
        item_type = self.item_types.get(
            item.type_name,
            HouseholdItemType(label=type_name_to_words(type_name=item.type_name)),
        )
        if not item_type.is_place and not item.held_items:
            builder.add_object(
                item_type=item_type, place=place, is_enclosed=is_enclosed
            )
            return
        furniture = builder.add_place(
            item_type=item_type, room_identifier=place.room_identifier
        )
        lowest_center_on_top = 2 * item.center_height - self.top_height_tolerance
        for held_item in item.held_items:
            self.add_item(
                item=held_item,
                place=furniture,
                is_enclosed=PlaceCapability.OPENABLE in furniture.capabilities
                and held_item.center_height < lowest_center_on_top,
                builder=builder,
            )


# %% objects for maps that have none
@dataclass(kw_only=True)
class ObjectSpawner:
    """
    Puts objects onto the furniture of a world graph that has none, such as a predefined
    CRAM map.
    """

    object_classes: tuple[type[IsGraspable], ...] = (
        Apple,
        Mug,
        Cup,
        Bowl,
        Bottle,
        Plate,
        Spoon,
    )
    """
    The kinds of object put into a map.
    """

    minimum_object_count: int = 1
    """
    The fewest objects put into a map.
    """

    maximum_object_count: int = 4
    """
    The most objects put into a map.
    """

    def spawn_objects(
        self, *, world_graph: WorldGraph, random_number_generator: Random
    ) -> WorldGraph:
        """
        :param world_graph: A map.
        :param random_number_generator: Chooses the objects and their furniture.
        :return: The graph itself if it has objects or no furniture whose surface lies
            in plain sight, else the graph with objects on such furniture.
        """
        surfaces = [place for place in world_graph.places if place.has_open_surface]
        if world_graph.objects or not surfaces:
            return world_graph
        builder = WorldGraphBuilder(
            rooms=list(world_graph.rooms),
            places=list(world_graph.places),
            held_objects=list(world_graph.held_objects),
            label_counts=Counter(
                [
                    *(room.kind for room in world_graph.rooms),
                    *(item.label for item in world_graph.places),
                    *(item.label for item in world_graph.held_objects),
                ]
            ),
        )
        for _ in range(
            random_number_generator.randint(
                self.minimum_object_count, self.maximum_object_count
            )
        ):
            builder.add_object(
                item_type=HouseholdItemType.from_annotation_class(
                    annotation_class=random_number_generator.choice(self.object_classes)
                ),
                place=random_number_generator.choice(surfaces),
                is_enclosed=False,
            )
        return builder.build(
            world_identifier=world_graph.world_identifier,
            source_digest=builder.compute_digest(),
        )


@dataclass(kw_only=True)
class FurnishedMapSource(WorldGraphSource):
    """
    The predefined CRAM maps in turn, each time with other objects, without end.
    """

    predefined_maps: tuple[type[WorldSource], ...]
    """
    The maps.
    """

    seed: str
    """
    Makes the objects the same on every run, with the number of the stripe added.
    """

    def read_world_graphs(
        self, *, start: int = 0, stride: int = 1
    ) -> Iterator[WorldGraph]:
        """
        Differs from :meth:`WorldGraphSource.read_world_graphs` in drawing other objects
        for each *start*, so that a stripe is a stream of worlds of its own.
        """
        maps = [
            WorldGraphReader(world=world_source().create_world()).read_world_graph(
                world_identifier=to_snake_case(world_source.__name__)
            )
            for world_source in self.predefined_maps
        ]
        spawner = ObjectSpawner()
        random_number_generator = Random(f"{self.seed}:{start}")
        for world_graph in islice(cycle(maps), start, None):
            yield spawner.spawn_objects(
                world_graph=world_graph,
                random_number_generator=random_number_generator,
            )


# %% export
class ProcthorArchiveName(StrEnum):
    """
    The file names of the ProcTHOR archives, one per split of the houses.
    """

    TRAIN = "train.jsonl.gz"
    """
    The houses to train in.
    """

    VALIDATION = "val.jsonl.gz"
    """
    The houses to validate and to decide between variants in.
    """

    TEST = "test.jsonl.gz"
    """
    The houses to test in.
    """


class ExportOption(StrEnum):
    """
    The options of ``gpsr-export-dataset``.
    """

    ARCHIVE_DIRECTORY = "--archive-directory"
    """
    Sets :attr:`DatasetExportCommandLine.archive_directory`.
    """

    OUTPUT_DIRECTORY = "--output-directory"
    """
    Sets :attr:`DatasetExportCommandLine.output_directory`.
    """

    SEED = "--seed"
    """
    Sets :attr:`DatasetExportCommandLine.seed`.
    """

    TRAIN_EPISODES = "--train-episodes"
    """
    Sets :attr:`DatasetExportCommandLine.train_episode_count`.
    """

    WORKERS = "--workers"
    """
    Sets :attr:`DatasetExportCommandLine.worker_count`.
    """

    PREVIEW = "--preview"
    """
    Sets :attr:`DatasetExportCommandLine.preview_episode_count`.
    """


@dataclass(kw_only=True)
class DatasetExportCommandLine:
    """
    The settings of an export of the dataset started from the command line.
    """

    archive_directory: Path = Path("data/procthor_houses/_archives")
    """
    The folder with the ProcTHOR archives.
    """

    output_directory: Path = Path("data/gpsr_planner_dataset")
    """
    The folder the files of the dataset go into.
    """

    seed: int = 0
    """
    Makes the dataset the same on every run.
    """

    train_episode_count: int = 8000
    """
    How many episodes the training split gets.
    """

    validation_episode_count: int = 400
    """
    How many episodes the validation split gets.
    """

    test_episode_count: int = 400
    """
    How many episodes the test split gets.
    """

    out_of_distribution_episode_count: int = 250
    """
    How many episodes the predefined CRAM maps give for testing.
    """

    benchmark_house_episode_count: int = 200
    """
    How many episodes of the benchmark are in validation houses of its own.
    """

    benchmark_map_episode_count: int = 50
    """
    How many episodes of the benchmark are on the predefined CRAM maps, with other
    instructions than the out-of-distribution split.
    """

    first_benchmark_house: int = 500
    """
    The number of the first house of the validation archive that the benchmark draws
    in. The validation split draws in the houses before it.
    """

    predefined_maps: tuple[type[WorldSource], ...] = (
        KitchenEnvironment,
        ApartmentEnvironment,
    )
    """
    The CRAM maps that no training house resembles.
    """

    worker_count: int = field(default_factory=lambda: os.cpu_count() or 1)
    """
    How many processes draw the episodes at once. It changes the speed, never the files.
    """

    preview_episode_count: int = 0
    """
    How many training episodes to show in the log instead of writing the dataset, or 0
    to write it.
    """

    @classmethod
    def run(cls) -> None:
        """
        Read the settings from the command line and write the dataset, or show a
        preview of it.
        """
        logging.basicConfig(level=logging.INFO)
        settings = cls.from_arguments(arguments=sys.argv[1:])
        logger = logging.getLogger(__name__)
        exporter = DatasetExporter(
            output_directory=settings.output_directory,
            generator=EpisodeGenerator(
                catalog=CommandCatalog.from_resource(), seed=settings.seed
            ),
            worker_count=settings.worker_count,
        )
        if settings.preview_episode_count:
            [training_source, *_] = settings.split_sources()
            formatter = MultiTurnChatFormatter()
            for episode in exporter.draw_source(
                source=replace(
                    training_source, episode_count=settings.preview_episode_count
                ),
                source_number=0,
            ):
                logger.info(
                    "%s\n%s",
                    episode.query_strategy,
                    formatter.render_conversation(conversation=episode.conversation),
                )
            return
        manifest = exporter.export(split_sources=settings.split_sources())
        logger.info(
            "Wrote %s into %s.",
            {
                split: summary.episode_count
                for split, summary in manifest.splits.items()
            },
            settings.output_directory,
        )

    @classmethod
    def from_arguments(cls, *, arguments: list[str]) -> Self:
        """
        :param arguments: The command line after the program name.
        :return: The settings the options set, the defaults for the others.
        """
        defaults = cls()
        parser = argparse.ArgumentParser(
            description="Write the splits of the GPSR planner dataset and its "
            "benchmark."
        )
        parser.add_argument(
            ExportOption.ARCHIVE_DIRECTORY,
            type=Path,
            default=defaults.archive_directory,
            help=f"folder of the ProcTHOR archives (default: {defaults.archive_directory})",
        )
        parser.add_argument(
            ExportOption.OUTPUT_DIRECTORY,
            type=Path,
            default=defaults.output_directory,
            help=f"folder of the dataset (default: {defaults.output_directory})",
        )
        parser.add_argument(
            ExportOption.SEED,
            type=int,
            default=defaults.seed,
            help=f"seed of the episodes (default: {defaults.seed})",
        )
        parser.add_argument(
            ExportOption.TRAIN_EPISODES,
            type=int,
            default=defaults.train_episode_count,
            help=f"episodes of the training split (default: {defaults.train_episode_count})",
        )
        parser.add_argument(
            ExportOption.WORKERS,
            type=int,
            default=defaults.worker_count,
            help=f"processes that draw at once (default: {defaults.worker_count})",
        )
        parser.add_argument(
            ExportOption.PREVIEW,
            type=int,
            default=defaults.preview_episode_count,
            help="show this many training episodes in the log and write nothing",
        )
        options = parser.parse_args(arguments)
        return cls(
            archive_directory=options.archive_directory,
            output_directory=options.output_directory,
            seed=options.seed,
            train_episode_count=options.train_episodes,
            worker_count=options.workers,
            preview_episode_count=options.preview,
        )

    def split_sources(self) -> list[SplitSource]:
        """
        :return: The worlds of every split and of the benchmark, in the order they are
            drawn.
        """
        return [
            SplitSource(
                split=DatasetSplit.TRAIN,
                world_source=self.read_houses(archive_name=ProcthorArchiveName.TRAIN),
                episode_count=self.train_episode_count,
            ),
            SplitSource(
                split=DatasetSplit.VALIDATION,
                world_source=self.read_houses(
                    archive_name=ProcthorArchiveName.VALIDATION,
                    end_house=self.first_benchmark_house,
                ),
                episode_count=self.validation_episode_count,
            ),
            SplitSource(
                split=DatasetSplit.TEST,
                world_source=self.read_houses(archive_name=ProcthorArchiveName.TEST),
                episode_count=self.test_episode_count,
            ),
            SplitSource(
                split=DatasetSplit.OUT_OF_DISTRIBUTION,
                world_source=self.furnish_maps(split=DatasetSplit.OUT_OF_DISTRIBUTION),
                episode_count=self.out_of_distribution_episode_count,
            ),
            SplitSource(
                split=DatasetSplit.BENCHMARK,
                world_source=self.read_houses(
                    archive_name=ProcthorArchiveName.VALIDATION,
                    first_house=self.first_benchmark_house,
                ),
                episode_count=self.benchmark_house_episode_count,
            ),
            SplitSource(
                split=DatasetSplit.BENCHMARK,
                world_source=self.furnish_maps(split=DatasetSplit.BENCHMARK),
                episode_count=self.benchmark_map_episode_count,
            ),
        ]

    def read_houses(
        self,
        *,
        archive_name: ProcthorArchiveName,
        first_house: int = 0,
        end_house: int | None = None,
    ) -> ProcthorWorldGraphSource:
        """
        :param archive_name: The archive of a split of the houses.
        :param first_house: The number of the first house to read.
        :param end_house: The number after the last house to read, or none for all.
        :return: The source of those houses.
        """
        return ProcthorWorldGraphSource(
            archive_path=self.archive_directory / archive_name,
            first_house=first_house,
            end_house=end_house,
        )

    def furnish_maps(self, *, split: DatasetSplit) -> FurnishedMapSource:
        """
        :param split: The split the maps are for, which gives them other objects than
            the maps of another split.
        :return: The source of the predefined maps.
        """
        return FurnishedMapSource(
            predefined_maps=self.predefined_maps, seed=f"{self.seed}:{split}"
        )
