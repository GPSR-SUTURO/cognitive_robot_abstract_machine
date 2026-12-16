"""
Turns the steps of a plan the plan model wrote into actions of the robot, one step at a
time, when the robot gets to it.
"""

from __future__ import annotations

# %% import
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import partial

import numpy
from coraplex.robot_plans.actions.composite.searching import (
    SearchRoomAction,
    SearchSurfaceAction,
)
from coraplex.robot_plans.actions.composite.transporting import (
    MoveAndPickUpAction,
    MoveAndPlaceAction,
)
from coraplex.robot_plans.actions.core.navigation import (
    NavigateAction,
    PathPlanningNavigateAction,
)
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from cramph.context import StatechartContext
from cramph.node import StatechartNode
from cramph.threaded_nodes import FunctionCall
from cramspeech.inference.world_reader import ReadWorld
from cramspeech.planning_core.plan_language import (
    CommandPlan,
    CountObjectsStep,
    FindObjectStep,
    GiveStep,
    NavigateToLocationStep,
    NavigateToPersonStep,
    ObjectSuperlative,
    PersonName,
    PickUpStep,
    PlaceStep,
    PlanStep,
    SayStep,
    SayToken,
)
from cramspeech.planning_core.world import ObjectNode, PlaceNode, WorldGraph
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    Point2,
    Point3,
    Pose,
    Pose2D,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
from semantic_digital_twin.semantic_annotations.mixins import (
    HasRootBody,
    HasSupportingSurface,
    IsGraspable,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor, Room
from typing_extensions import Callable

from exceptions import StepNotSupported
from free_spots import FreeSpotFinder, create_upright_pose, find_supporting_surface


# %% speech
@dataclass(kw_only=True)
class RobotSpeech:
    """
    What the robot says for the tokens of the plan language.
    """

    robot_name: str = "Toya"
    """
    The name of the robot.
    """

    team_name: str = "SUTURO"
    """
    The name of the team.
    """

    team_country: str = "Germany"
    """
    The home country of the team.
    """

    team_affiliation: str = "the University of Bremen"
    """
    Where the team is from.
    """

    read_clock: Callable[[], datetime] = datetime.now
    """
    Tells the current time.
    """

    def create_text(self, *, text: SayToken | str, result: str | None) -> str:
        """
        :param text: The text of a say step.
        :param result: What the last search or count found out, None if there was none.
        :return: The sentence to speak.
        """
        now = self.read_clock()
        sentences = {
            SayToken.RESULT: (
                "I have no result to report."
                if result is None
                else f"The answer is: {result}."
            ),
            SayToken.GREETING: f"Hello, I am {self.robot_name}.",
            SayToken.TIME: f"It is {now:%H:%M}.",
            SayToken.TODAY: f"Today is {now:%A, %B} {now.day}.",
            SayToken.TOMORROW: (
                f"Tomorrow is {now + timedelta(days=1):%A, %B} "
                f"{(now + timedelta(days=1)).day}."
            ),
            SayToken.ABOUT_MYSELF: (
                f"I am {self.robot_name}, the household robot of team "
                f"{self.team_name} from {self.team_affiliation}."
            ),
            SayToken.TEAM_NAME: f"My team is called {self.team_name}.",
            SayToken.TEAM_COUNTRY: f"My team is from {self.team_country}.",
            SayToken.TEAM_AFFILIATION: f"My team is from {self.team_affiliation}.",
            SayToken.WEEKDAY: f"Today is {now:%A}.",
            SayToken.DAY_OF_MONTH: f"Today is day {now.day} of the month.",
            SayToken.NOT_FOUND: "I am sorry, I could not find that.",
            SayToken.CANNOT_DO: "I am sorry, I cannot do that.",
        }
        return sentences.get(text, text)


# %% names
@dataclass(kw_only=True)
class NamedWorld:
    """
    What the names in the plans of one instruction stand for, in the world they were
    written for.
    """

    read_world: ReadWorld
    """
    The annotations of the world and the nodes the plan model saw of them.
    """

    graph: WorldGraph
    """
    The graph the plan model queried.
    """

    def get_location(self, *, identifier: str) -> Room | HasRootBody:
        """
        :param identifier: The name of a room or a place in a plan.
        :return: The room or the furniture it stands for.
        """
        return self.read_world.locations_by_identifier[identifier]

    def get_floor(self, *, identifier: str) -> Floor:
        """
        :param identifier: The name of a room or a place in a plan.
        :return: The floor of the room it is or lies in.
        """
        place = self.graph.places_by_identifier.get(identifier)
        room_identifier = identifier if place is None else place.room_identifier
        return self.read_world.locations_by_identifier[room_identifier].floor

    def find_places(self, *, identifier: str) -> list[PlaceNode]:
        """
        :param identifier: The name of a room or a place in a plan.
        :return: The place, or every place in the room.
        """
        return [
            place
            for place in self.graph.places
            if identifier in (place.identifier, place.room_identifier)
        ]

    def find_objects(
        self, *, words: str, location_identifier: str
    ) -> list[IsGraspable]:
        """
        :param words: What a plan calls an object, such as ``milk`` or ``milk_1``.
        :param location_identifier: The room or place to look at.
        :return: The objects there that go by the words.
        """
        place_identifiers = {
            place.identifier
            for place in self.find_places(identifier=location_identifier)
        }
        return [
            item
            for item, node in self.read_world.object_nodes.items()
            if isinstance(node, ObjectNode)
            and node.place_identifier in place_identifiers
            and words.casefold() in node.names
        ]

    def get_place_identifier(self, *, item: IsGraspable) -> str:
        """
        :param item: An object that is at a place.
        :return: The name of the place.
        """
        return self.read_world.object_nodes[item].place_identifier


def order_by_superlative(
    *, items: list[IsGraspable], superlative: ObjectSuperlative
) -> list[IsGraspable]:
    """
    :param items: Objects to compare.
    :param superlative: What they are compared by; weight is judged by the size, since
        the world holds no weights.
    :return: The objects, the one the superlative describes first.
    """
    if superlative is ObjectSuperlative.THINNEST:
        return sorted(items, key=lambda item: item.root.combined_mesh.extents.min())
    return sorted(
        items,
        key=lambda item: item.root.combined_mesh.extents.prod(),
        reverse=superlative
        in (
            ObjectSuperlative.BIGGEST,
            ObjectSuperlative.LARGEST,
            ObjectSuperlative.HEAVIEST,
        ),
    )


# %% mapping
@dataclass(kw_only=True)
class StepMapper:
    """
    Maps the steps of the plans of one instruction to actions, keeping track of where
    the robot is, what it found and what it holds in between.

    .. warning:: Map a step only once the one before it was carried out, since its
        actions are made for the world as it is then.
    """

    named_world: NamedWorld
    """
    What the names in the plans stand for.
    """

    robot: AbstractRobot
    """
    The robot that carries out the plans.
    """

    operator_pose: Pose2D
    """
    Where the robot stands in front of the operator who gave the instruction.
    """

    operator_location_identifier: str
    """
    The room the operator is in.
    """

    location_identifier: str
    """
    The room or place the robot is at.
    """

    speak: Callable[[str], None]
    """
    Says a sentence.
    """

    speech: RobotSpeech = field(default_factory=RobotSpeech)
    """
    What the robot says for the tokens of the plan language.
    """

    driving_clearance: float = 0.1
    """
    How much further than its radius the base keeps away from obstacles, in meters, at
    least the distance at which collision avoidance starts to push the base away.
    """

    standing_clearance: float = 0.15
    """
    The least :attr:`driving_clearance` where the base comes to a stand, in meters.
    """

    hand_over_distance: float = 0.65
    """
    How far in front of the robot it lets go of what it gives the operator, in meters.
    """

    hand_over_height: float = 0.9
    """
    How high above the floor the robot lets go of what it gives, in meters.
    """

    found_object: IsGraspable | None = None
    """
    The object the last search found.
    """

    result: str | None = None
    """
    What the last comparing search or count found out.
    """

    @property
    def action_creators(
        self,
    ) -> dict[
        type[PlanStep], Callable[[PlanStep, StatechartContext], list[StatechartNode]]
    ]:
        """
        Creates the actions of each kind of step the robot can carry out.
        """
        return {
            NavigateToLocationStep: self.create_drive_to_location,
            NavigateToPersonStep: self.create_drive_to_operator,
            FindObjectStep: self.create_search,
            PickUpStep: self.create_pick_up,
            PlaceStep: self.create_placing,
            GiveStep: self.create_hand_over,
            CountObjectsStep: self.create_count,
            SayStep: self.create_saying,
        }

    @property
    def arm(self) -> Arm:
        """
        The arm the robot picks up with.
        """
        return self.robot.all_arms[0]

    @property
    def held_object(self) -> IsGraspable | None:
        """
        The object the robot holds in the world, None if its hand is empty.
        """
        held_bodies = self.arm.end_effector.held_bodies
        return next(
            (
                item
                for item in self.named_world.read_world.object_nodes
                if item.root in held_bodies
            ),
            None,
        )

    def is_supported(self, *, step: PlanStep) -> bool:
        """
        :param step: A step of a plan.
        :return: Whether the robot can carry out steps of this kind. The only person it
            can go to or give something to is the operator.
        """
        if isinstance(step, (NavigateToPersonStep, GiveStep)):
            return step.person == PersonName.OPERATOR
        return type(step) in self.action_creators

    def find_unsupported_steps(self, *, command: CommandPlan) -> list[PlanStep]:
        """
        :param command: The plan of one command.
        :return: The steps of it the robot cannot carry out.
        """
        return [step for step in command.steps if not self.is_supported(step=step)]

    def find_refusal(self, *, step: PlanStep) -> SayToken | None:
        """
        :param step: The next step of a plan.
        :return: What the robot has to say instead of carrying out the step: that the
            object is not there, or that it cannot put it down or give it. None if
            nothing speaks against the step.
        """
        match step:
            case FindObjectStep() | PickUpStep() if (
                self.choose_object(step=step) is None
            ):
                return SayToken.NOT_FOUND
            case GiveStep() if self.held_object is None:
                return SayToken.CANNOT_DO
            case PlaceStep() if self.choose_placing_pose(step=step) is None:
                return SayToken.CANNOT_DO
            case _:
                return None

    def choose_object(self, *, step: FindObjectStep | PickUpStep) -> IsGraspable | None:
        """
        :param step: A step that names an object.
        :return: The object where the robot is that the step is about, None if there is
            none. A pick-up is about what the last search found if that goes by its name.
        """
        matches = self.named_world.find_objects(
            words=step.item_name, location_identifier=self.location_identifier
        )
        if isinstance(step, FindObjectStep) and step.superlative is not None:
            matches = order_by_superlative(items=matches, superlative=step.superlative)
        if isinstance(step, PickUpStep) and self.found_object in matches:
            return self.found_object
        return matches[0] if matches else None

    def create_actions(
        self, *, step: PlanStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :param step: The next step of a plan.
        :param context: The context of the statechart the actions run in.
        :return: The actions that carry out the step, in order.
        :raises StepNotSupported: If the robot cannot carry out such a step.
        """
        if not self.is_supported(step=step):
            raise StepNotSupported(step=step)
        return self.action_creators[type(step)](step=step, context=context)

    # %% driving

    def create_drive_to_location(
        self, *, step: NavigateToLocationStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :param step: The step to carry out.
        :param context: The context of the statechart the actions run in.
        :return: The drive to the free place closest to the middle of the room or the
            furniture, facing that middle.
        """
        location = self.named_world.get_location(identifier=step.location)
        floor = self.named_world.get_floor(identifier=step.location)
        target = (floor if isinstance(location, Room) else location).root
        middle = (
            target.collision.as_bounding_box_collection_in_frame(context.world.root)
            .bounding_box()
            .center
        )
        standing_point = self.find_standing_point(
            floor=floor,
            close_to=Point2(x=middle.x, y=middle.y, reference_frame=context.world.root),
        )
        return self.create_drive(
            goal=Pose2D(
                standing_point,
                yaw=numpy.arctan2(
                    float(middle.y - standing_point.y),
                    float(middle.x - standing_point.x),
                ),
            ),
            goal_location_identifier=step.location,
        )

    def create_drive_to_operator(
        self, *, step: NavigateToPersonStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :param step: The step to carry out.
        :param context: The context of the statechart the actions run in.
        :return: The drive back to where the robot got the instruction.
        """
        return self.create_drive(
            goal=self.operator_pose,
            goal_location_identifier=self.operator_location_identifier,
        )

    def create_drive(
        self, *, goal: Pose2D, goal_location_identifier: str
    ) -> list[StatechartNode]:
        """
        :param goal: Where the base is to stand.
        :param goal_location_identifier: The room or place that is at.
        :return: The drive there around the furniture, with the arm held close. It first
            backs off from furniture the robot stands too close to after it reached for
            something.
        """
        start = Pose2D(
            self.find_standing_point(
                floor=self.named_world.get_floor(identifier=self.location_identifier),
                close_to=Point2.from_pose(self.robot.root.global_pose),
            ),
            yaw=float(self.robot.root.global_pose.yaw),
        )
        self.location_identifier = goal_location_identifier
        return [
            ParkArmsAction(arms=self.robot.all_arms),
            NavigateAction(planar_goal_pose=start),
            PathPlanningNavigateAction(
                start=start,
                planar_goal_pose=goal,
                obstacle_clearance=self.driving_clearance,
            ),
        ]

    def find_standing_point(self, *, floor: Floor, close_to: Point2) -> Point2:
        """
        :param floor: The floor to stand on.
        :param close_to: The place to stand close to.
        :return: The closest point to it, in the frame of the world root, where the base
            keeps :attr:`standing_clearance` from obstacles.
        """
        free_space = floor.navigable_space(
            robot=self.robot, margin=self.standing_clearance
        )
        world = floor.root._world
        return world.transform(
            free_space.nearest_free_point(point=close_to), world.root
        )

    # %% looking

    def create_search(
        self, *, step: FindObjectStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :param step: The step to carry out.
        :param context: The context of the statechart the actions run in.
        :return: The search of the place for the object, or of the room if the robot was
            only told to go there.
        """
        item = self.choose_object(step=step)
        if step.superlative is not None:
            self.result = self.named_world.read_world.object_nodes[item].label
        self.found_object = item
        location = self.named_world.get_location(identifier=self.location_identifier)
        place_identifier = self.named_world.get_place_identifier(item=item)
        self.location_identifier = place_identifier
        return self.create_look_for(
            item=item, location=location, place_identifier=place_identifier
        )

    def create_look_for(
        self,
        *,
        item: IsGraspable,
        location: Room | HasRootBody,
        place_identifier: str,
    ) -> list[StatechartNode]:
        """
        :param item: The object to look for.
        :param location: The room or the furniture to search.
        :param place_identifier: The name of the place the world holds the object at.
        :return: The search for an object of the kind, with the arm held close.
        """
        park = ParkArmsAction(arms=self.robot.all_arms)
        if isinstance(location, Room):
            return [
                park,
                SearchRoomAction(
                    object_type=type(item),
                    room=location,
                    detects_only_in_room=True,
                    obstacle_clearance=self.driving_clearance,
                ),
            ]
        return [
            park,
            SearchSurfaceAction(
                object_type=type(item),
                surface=find_supporting_surface(location=location),
                floors=[self.named_world.get_floor(identifier=place_identifier)],
                obstacle_clearance=self.driving_clearance,
            ),
        ]

    def create_count(
        self, *, step: CountObjectsStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :param step: The step to carry out.
        :param context: The context of the statechart the actions run in.
        :return: The note of how many objects the world holds at the place, which the
            robot already faces.
        """
        items = self.named_world.find_objects(
            words=step.item_name, location_identifier=self.location_identifier
        )
        self.result = str(len(items))
        return [ParkArmsAction(arms=self.robot.all_arms)]

    # %% handling objects

    def create_pick_up(
        self, *, step: PickUpStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :param step: The step to carry out.
        :param context: The context of the statechart the actions run in.
        :return: The pick-up from wherever the object can be reached, after which the
            arm is held close.
        """
        return [
            MoveAndPickUpAction.from_graspable_by_closest_grasps(
                graspable=self.choose_object(step=step),
                arm=self.arm,
                context=context,
                free_floor_clearance=self.driving_clearance,
            ),
            ParkArmsAction(arms=self.robot.all_arms),
        ]

    def create_placing(
        self, *, step: PlaceStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :param step: The step to carry out.
        :param context: The context of the statechart the actions run in.
        :return: The placing at :meth:`choose_placing_pose`, after which the arm is held
            close.
        """
        self.location_identifier = step.location
        return [
            MoveAndPlaceAction.from_reachable_standing_position(
                graspable=self.held_object,
                goal_pose=self.choose_placing_pose(step=step),
                arm=self.arm,
                context=context,
                free_floor_clearance=self.driving_clearance,
            ),
            ParkArmsAction(arms=self.robot.all_arms),
        ]

    def choose_placing_pose(self, *, step: PlaceStep) -> Pose | None:
        """
        :param step: A step that puts down what the robot holds.
        :return: Where to put it: on the free spot closest to the robot, on the place of
            the step or the first open furniture in its room with space. None if there
            is no such spot or the robot holds nothing.
        """
        placed_object = self.held_object
        if placed_object is None:
            return None
        robot_position = self.robot.root.global_pose.position
        for surface in self.find_surfaces(identifier=step.location):
            spots = FreeSpotFinder(surface=surface).find_spots(
                placed_object=placed_object, close_to=robot_position
            )
            if spots:
                return self.turn_to_approach(
                    upright_pose=create_upright_pose(
                        placed_object=placed_object, spot=spots[0]
                    ),
                    placed_object=placed_object,
                    heading=numpy.arctan2(
                        float(spots[0].y - robot_position.y),
                        float(spots[0].x - robot_position.x),
                    ),
                )
        return None

    def create_hand_over(
        self, *, step: GiveStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :param step: The step to carry out.
        :param context: The context of the statechart the actions run in.
        :return: Letting go of the object in front of the operator's hands, and saying
            so.

        .. warning:: The robot does not feel whether the operator took hold of the
            object, so this is only for simulation.
        """
        given_object = self.held_object
        label = self.named_world.read_world.object_nodes[given_object].label
        root_T_hands = self.operator_pose.pose.homogeneous_matrix @ (
            HomogeneousTransformationMatrix.from_xyz_rpy(
                x=self.hand_over_distance, z=self.hand_over_height
            )
        )
        hands = root_T_hands.position
        return [
            PlaceAction(
                arm=self.arm,
                graspable=given_object,
                goal_pose=self.turn_to_approach(
                    upright_pose=create_upright_pose(
                        placed_object=given_object,
                        spot=Point3(
                            x=hands.x,
                            y=hands.y,
                            z=hands.z,
                            reference_frame=context.world.root,
                        ),
                    ),
                    placed_object=given_object,
                    heading=float(self.operator_pose.yaw),
                ),
            ),
            self.create_sentence(text=f"Here is the {label}."),
            ParkArmsAction(arms=self.robot.all_arms),
        ]

    def find_surfaces(self, *, identifier: str) -> list[HasSupportingSurface]:
        """
        :param identifier: The name of the place or room to put something down at.
        :return: The surface of the place, or those of the open furniture in the room,
            which objects can stand on.
        """
        location = self.named_world.get_location(identifier=identifier)
        locations = (
            [
                self.named_world.get_location(identifier=place.identifier)
                for place in self.named_world.find_places(identifier=identifier)
                if place.has_open_surface
            ]
            if isinstance(location, Room)
            else [location]
        )
        surfaces = (find_supporting_surface(location=item) for item in locations)
        return [surface for surface in surfaces if surface is not None]

    def turn_to_approach(
        self, *, upright_pose: Pose, placed_object: IsGraspable, heading: float
    ) -> Pose:
        """
        :param upright_pose: The upright pose of the object, turned like the world root.
        :param placed_object: The object in the gripper.
        :param heading: The direction the robot reaches in, in radians.
        :return: The pose turned about the vertical so that the gripper points along the
            heading when it puts the object there. An object held from above keeps the
            turn it has.
        """
        object_V_approach = placed_object.root._world.transform(
            self.arm.end_effector.approach_axis, placed_object.root
        ).to_np()[:2]
        if numpy.linalg.norm(object_V_approach) < 0.5:
            yaw = float(placed_object.root.global_pose.yaw)
        else:
            yaw = heading - numpy.arctan2(object_V_approach[1], object_V_approach[0])
        return Pose.from_xyz_rpy(
            x=float(upright_pose.x),
            y=float(upright_pose.y),
            z=float(upright_pose.z),
            yaw=yaw,
            reference_frame=upright_pose.reference_frame,
        )

    # %% speaking

    def create_saying(
        self, *, step: SayStep, context: StatechartContext
    ) -> list[StatechartNode]:
        """
        :param step: The step to carry out.
        :param context: The context of the statechart the actions run in.
        :return: The sentence of the step.
        """
        return [
            self.create_sentence(
                text=self.speech.create_text(text=step.text, result=self.result)
            )
        ]

    def create_sentence(self, *, text: str) -> StatechartNode:
        """
        :param text: The sentence.
        :return: The node that says it.
        """
        return FunctionCall(function=partial(self.speak, text))
