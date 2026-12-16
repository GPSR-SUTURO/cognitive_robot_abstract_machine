"""
The homes the GPSR demonstration can run in: the kitchen environment and houses of the
ProcTHOR dataset, with furniture and objects.
"""

from __future__ import annotations

# %% import
import json
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from pathlib import Path

import coraplex
import numpy
import semantic_digital_twin
from krrood.patterns.path_enumeration import PathEnumeration
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.adapters.package_resolver import SearchPathFileResolver
from semantic_digital_twin.adapters.procthor.procthor_parser import ProcTHORParser
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.predefined_maps.kitchen_environment import KitchenEnvironment
from semantic_digital_twin.reasoning.queries import find_the_room_of_an_object
from semantic_digital_twin.semantic_annotations.mixins import (
    HasRootBody,
    HasSupportingSurface,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Bread,
    Cereal,
    CounterTop,
    Cup,
    Desk,
    DiningTable,
    Human,
    Milk,
    SideTable,
    Spoon,
)
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Color, Scale
from semantic_digital_twin.world_source import WorldSource
from typing_extensions import Any, Self

from exceptions import NoSpaceForObject
from free_spots import FreeSpotFinder, create_upright_pose


# %% files
class ModelFile(PathEnumeration):
    """
    The meshes of the objects and the model of the operator.
    """

    BOWL = Path(coraplex.__file__).parents[2] / "resources" / "objects" / "bowl.stl"
    """
    A bowl.
    """

    BREAD = Path(coraplex.__file__).parents[2] / "resources" / "objects" / "bread.stl"
    """
    A loaf of bread.
    """

    CEREAL = (
        Path(coraplex.__file__).parents[2] / "resources" / "objects" / "cereal_box.glb"
    )
    """
    A box of corn flakes.
    """

    CUP = (
        Path(coraplex.__file__).parents[2] / "resources" / "objects" / "jeroen_cup.stl"
    )
    """
    A cup.
    """

    MILK = (
        Path(coraplex.__file__).parents[2] / "resources" / "objects" / "milk_carton.glb"
    )
    """
    A milk carton.
    """

    SPOON = Path(coraplex.__file__).parents[2] / "resources" / "objects" / "spoon.stl"
    """
    A spoon.
    """

    HUMAN = (
        Path(coraplex.__file__).parents[2]
        / "resources"
        / "objects"
        / "human"
        / "human.urdf"
    )
    """
    The rigid human, whose meshes lie beside it.
    """


class HouseFile(PathEnumeration):
    """
    The houses of the ProcTHOR dataset that come with the semantic digital twin.
    """

    HOUSE_1 = (
        Path(semantic_digital_twin.__file__).parents[2]
        / "resources"
        / "procthor_json"
        / "house_1.json"
    )
    """
    Four rooms of about 8 by 10 meters in all, with a counter top, a desk, a dining
    table and two side tables.
    """

    HOUSE_3 = (
        Path(semantic_digital_twin.__file__).parents[2]
        / "resources"
        / "procthor_json"
        / "house_3.json"
    )
    """
    Four rooms of about 12 by 9 meters in all, with a counter top, two dining tables and
    two side tables.
    """


# %% objects
@dataclass(kw_only=True)
class LooseObject:
    """
    An object that stands on a piece of furniture, free to be picked up.
    """

    name: str
    """
    The name of the object and its body.
    """

    annotation_type: type[HasRootBody]
    """
    The kind of the object.
    """

    model_file: ModelFile
    """
    The mesh of the object.
    """

    surface_name: str
    """
    The name of the body of the furniture the object stands on.
    """

    def add_to_world(self, *, world: World) -> None:
        """
        Stand the object on the side of its surface that faces the middle of the room,
        where the robot reaches it without leaning over the furniture.

        :param world: The world that holds the surface.
        :raises NoSpaceForObject: If the surface has no free spot for the object.
        """
        placed_object = self.annotation_type.get_annotation_specification(
            name=self.name,
            root_specification=BodySpecification.mesh(
                self.name,
                str(self.model_file),
                connection_specification=Connection6DoFSpecification(),
                parent_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(z=-10.0),
            ),
        ).spawn(world)
        [surface] = [
            annotation
            for annotation in world.get_semantic_annotations_by_type(
                HasSupportingSurface
            )
            if annotation.root.name.name == self.surface_name
        ]
        room = find_the_room_of_an_object(surface)
        spots = FreeSpotFinder(surface=surface).find_spots(
            placed_object=placed_object,
            close_to=room.floor.as_bounding_box_collection_in_frame(world.root)
            .bounding_box()
            .center,
        )
        if not spots:
            raise NoSpaceForObject(placed_object=placed_object, surface=surface)
        placed_object.root.parent_connection.origin = create_upright_pose(
            placed_object=placed_object, spot=spots[0]
        ).homogeneous_matrix


# %% ProcTHOR houses
class HouseKey(StrEnum):
    """
    The keys of a ProcTHOR house file that describe its furniture.
    """

    OBJECTS = "objects"
    """
    The furniture of the house.
    """

    ASSET = "assetId"
    """
    The model of a piece of furniture.
    """

    IDENTIFIER = "id"
    """
    The name of an item within its house, which starts with its kind.
    """

    CHILDREN = "children"
    """
    The items standing on a piece of furniture.
    """

    POSITION = "position"
    """
    The center of an item, in meters.
    """

    ROTATION = "rotation"
    """
    The rotation of an item, in degrees.
    """


@dataclass(frozen=True, kw_only=True)
class HouseFurnitureKind:
    """
    How furniture of a ProcTHOR house is built without the models of the dataset: as a
    box of a usual footprint.
    """

    asset_prefix: str
    """
    How the names of the models of this kind begin.
    """

    annotation_type: type[HasSupportingSurface]
    """
    The kind of furniture.
    """

    depth: float
    """
    The size from front to back, in meters.
    """

    width: float
    """
    The size from side to side, in meters.
    """


class HouseFurniture(Enum):
    """
    The kinds of furniture that are taken over from a ProcTHOR house.
    """

    COUNTER_TOP = HouseFurnitureKind(
        asset_prefix="Countertop", annotation_type=CounterTop, depth=0.7, width=1.8
    )
    """
    Kitchen counters, whatever their shape.
    """

    DESK = HouseFurnitureKind(
        asset_prefix="Desk", annotation_type=Desk, depth=0.6, width=1.2
    )
    """
    Desks.
    """

    DINING_TABLE = HouseFurnitureKind(
        asset_prefix="Dining_Table",
        annotation_type=DiningTable,
        depth=0.8,
        width=1.4,
    )
    """
    Dining tables.
    """

    SIDE_TABLE = HouseFurnitureKind(
        asset_prefix="Side_Table", annotation_type=SideTable, depth=0.45, width=0.5
    )
    """
    Side tables.
    """


@dataclass(frozen=True, kw_only=True)
class HouseObjectKind:
    """
    How an object of a ProcTHOR house is built.
    """

    annotation_type: type[HasRootBody]
    """
    The kind of the object.
    """

    model_file: ModelFile
    """
    The mesh of the object.
    """


class HouseObject(Enum):
    """
    The kinds of objects that are taken over from a ProcTHOR house, each named like the
    kind in the house file.
    """

    Bowl = HouseObjectKind(annotation_type=Bowl, model_file=ModelFile.BOWL)
    """
    Bowls.
    """

    Bread = HouseObjectKind(annotation_type=Bread, model_file=ModelFile.BREAD)
    """
    Loaves of bread.
    """

    Cup = HouseObjectKind(annotation_type=Cup, model_file=ModelFile.CUP)
    """
    Cups.
    """

    Spoon = HouseObjectKind(annotation_type=Spoon, model_file=ModelFile.SPOON)
    """
    Spoons.
    """


@dataclass(kw_only=True)
class HouseItem:
    """
    One piece of furniture of a ProcTHOR house and what stands on it.
    """

    asset: str
    """
    The model of the furniture.
    """

    house_T_item: HomogeneousTransformationMatrix
    """
    Where the center of the furniture is, in the frame of the house.
    """

    child_kinds: list[str]
    """
    The kind of each item on the furniture.
    """

    @classmethod
    def from_json(cls, *, payload: dict[str, Any]) -> Self:
        """
        :param payload: The entry of the furniture in the house file, whose axes are
            those of Unity: y points up and the system is left-handed.
        :return: The furniture in the axes of the semantic digital twin.
        """
        position = payload[HouseKey.POSITION]
        return cls(
            asset=payload[HouseKey.ASSET],
            house_T_item=HomogeneousTransformationMatrix.from_xyz_rpy(
                x=position["z"],
                y=-position["x"],
                z=position["y"],
                yaw=-numpy.deg2rad(payload[HouseKey.ROTATION]["y"]),
            ),
            child_kinds=[
                child[HouseKey.IDENTIFIER].split("|")[0]
                for child in payload.get(HouseKey.CHILDREN, [])
            ],
        )

    @property
    def kind(self) -> HouseFurnitureKind | None:
        """
        How the furniture is built, or None if it is left out.
        """
        return next(
            (
                furniture.value
                for furniture in HouseFurniture
                if self.asset.startswith(furniture.value.asset_prefix)
            ),
            None,
        )


# %% scenes
@dataclass(kw_only=True)
class GpsrScene:
    """
    A home with furniture and objects, and an operator who gives the robot instructions
    in it.
    """

    world_source: WorldSource
    """
    The rooms of the home, with the furniture they come with.
    """

    robot_start: HomogeneousTransformationMatrix
    """
    Where the robot starts, with the operator in front of it.
    """

    furniture: list[SemanticAnnotationWithRootSpecification] = field(
        default_factory=list
    )
    """
    Further furniture.
    """

    objects: list[LooseObject] = field(default_factory=list)
    """
    The objects on the furniture.
    """

    operator_distance: float = 1.1
    """
    How far in front of where the robot starts the operator stands, in meters.
    """

    @classmethod
    def from_procthor_house(
        cls, *, house_file: HouseFile, robot_start: HomogeneousTransformationMatrix
    ) -> Self:
        """
        :param house_file: The house.
        :param robot_start: Where the robot starts.
        :return: The house with the furniture of :class:`HouseFurniture` and the objects
            of :class:`HouseObject` it holds.
        """
        furniture = []
        objects = []
        payloads = json.loads(house_file.read_text())[HouseKey.OBJECTS]
        for item in (HouseItem.from_json(payload=payload) for payload in payloads):
            kind = item.kind
            if kind is None:
                continue
            furniture_name = f"{kind.annotation_type.__name__}_{len(furniture) + 1}"
            furniture.append(
                kind.annotation_type.get_annotation_specification(
                    name=furniture_name,
                    root_specification=BodySpecification.box(
                        furniture_name,
                        # The item's center is half as high as its top.
                        Scale(kind.depth, kind.width, 2 * float(item.house_T_item.z)),
                        color=Color(0.72, 0.53, 0.34),
                        parent_T_self=item.house_T_item,
                    ),
                )
            )
            for child_kind in item.child_kinds:
                if child_kind not in HouseObject.__members__:
                    continue
                house_object = HouseObject[child_kind].value
                objects.append(
                    LooseObject(
                        name=f"{child_kind}_{len(objects) + 1}",
                        annotation_type=house_object.annotation_type,
                        model_file=house_object.model_file,
                        surface_name=furniture_name,
                    )
                )
        return cls(
            world_source=ProcTHORParser.from_file(str(house_file)),
            robot_start=robot_start,
            furniture=furniture,
            objects=objects,
        )

    def populate(self, *, world: World) -> None:
        """
        Add the furniture, the objects and the operator.

        :param world: The world of :attr:`world_source`.
        """
        for furniture in self.furniture:
            furniture.spawn(world)
        with world.modify_world():
            for surface in world.get_semantic_annotations_by_type(HasSupportingSurface):
                if surface.supporting_surface is None:
                    surface.calculate_supporting_surface()
        for loose_object in self.objects:
            loose_object.add_to_world(world=world)
        self.add_operator(world=world)

    def add_operator(self, *, world: World) -> None:
        """
        Stand the operator in front of where the robot starts, facing it.

        :param world: The world to add the operator to.
        """
        operator_world = URDFParser.from_file(
            str(ModelFile.HUMAN),
            path_resolver=SearchPathFileResolver(
                root_directories=[str(ModelFile.HUMAN.parent)]
            ),
        ).create_world()
        operator_root = operator_world.root
        world.merge_world(
            operator_world,
            root_connection=FixedConnection(
                parent=world.root,
                child=operator_root,
                parent_T_connection_expression=self.robot_start
                @ HomogeneousTransformationMatrix.from_xyz_rpy(
                    x=self.operator_distance, yaw=numpy.pi
                ),
            ),
        )
        with world.modify_world():
            world.add_semantic_annotation(Human(root=operator_root))


class SceneName(StrEnum):
    """
    The scenes the demonstration can run in, as the command line names them.
    """

    KITCHEN = "kitchen"
    """
    The kitchen environment with milk, a spoon, a bowl, a cup and cereal.
    """

    REARRANGED_KITCHEN = "rearranged-kitchen"
    """
    The kitchen environment with other objects on other furniture.
    """

    HOUSE_1 = "house-1"
    """
    The ProcTHOR house of :attr:`HouseFile.HOUSE_1`.
    """

    HOUSE_3 = "house-3"
    """
    The ProcTHOR house of :attr:`HouseFile.HOUSE_3`.
    """

    def create_scene(self) -> GpsrScene:
        """
        :return: A new scene of this name.
        """
        match self:
            case SceneName.KITCHEN:
                return GpsrScene(
                    world_source=KitchenEnvironment(),
                    robot_start=HomogeneousTransformationMatrix.from_xyz_rpy(
                        x=1.6, y=2.0, yaw=numpy.pi / 2
                    ),
                    objects=[
                        LooseObject(
                            name="milk",
                            annotation_type=Milk,
                            model_file=ModelFile.MILK,
                            surface_name="counter_top",
                        ),
                        LooseObject(
                            name="spoon",
                            annotation_type=Spoon,
                            model_file=ModelFile.SPOON,
                            surface_name="sideboard",
                        ),
                        LooseObject(
                            name="bowl",
                            annotation_type=Bowl,
                            model_file=ModelFile.BOWL,
                            surface_name="coffee_table",
                        ),
                        LooseObject(
                            name="cup",
                            annotation_type=Cup,
                            model_file=ModelFile.CUP,
                            surface_name="desk",
                        ),
                        LooseObject(
                            name="cereal",
                            annotation_type=Cereal,
                            model_file=ModelFile.CEREAL,
                            surface_name="dining_table",
                        ),
                    ],
                )
            case SceneName.REARRANGED_KITCHEN:
                return GpsrScene(
                    world_source=KitchenEnvironment(),
                    robot_start=HomogeneousTransformationMatrix.from_xyz_rpy(
                        x=1.6, y=-0.9
                    ),
                    objects=[
                        LooseObject(
                            name="bread",
                            annotation_type=Bread,
                            model_file=ModelFile.BREAD,
                            surface_name="dining_table",
                        ),
                        LooseObject(
                            name="cup",
                            annotation_type=Cup,
                            model_file=ModelFile.CUP,
                            surface_name="coffee_table",
                        ),
                        LooseObject(
                            name="milk",
                            annotation_type=Milk,
                            model_file=ModelFile.MILK,
                            surface_name="desk",
                        ),
                        LooseObject(
                            name="bowl",
                            annotation_type=Bowl,
                            model_file=ModelFile.BOWL,
                            surface_name="counter_top",
                        ),
                    ],
                )
            case SceneName.HOUSE_1:
                return GpsrScene.from_procthor_house(
                    house_file=HouseFile.HOUSE_1,
                    robot_start=HomogeneousTransformationMatrix.from_xyz_rpy(
                        x=2.0, y=-2.3, yaw=numpy.pi / 2
                    ),
                )
            case SceneName.HOUSE_3:
                return GpsrScene.from_procthor_house(
                    house_file=HouseFile.HOUSE_3,
                    robot_start=HomogeneousTransformationMatrix.from_xyz_rpy(
                        x=9.5, y=-5.0, yaw=-numpy.pi / 2
                    ),
                )
