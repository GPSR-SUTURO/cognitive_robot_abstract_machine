"""
Looking up the semantic annotation class a spoken or written name refers to.
"""

from __future__ import annotations

# %% Imports
import inspect
import re
from dataclasses import dataclass

from krrood.utils import recursive_subclasses

from semantic_digital_twin.exceptions import (
    AmbiguousSemanticAnnotationName,
    UnknownSemanticAnnotationName,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import Room
from semantic_digital_twin.world_description.world_entity import SemanticAnnotation


# %% Name lookup


@dataclass
class SemanticAnnotationClassFinder:
    """
    Finds the semantic annotation class a spoken or written object name refers to, such
    as ``"cola"`` for a class ``Cola`` or ``"pringles can"`` for ``PringlesCan``.

    Names match regardless of case and of spaces, underscores and hyphens between words.
    A name no class has exactly falls back to the concrete classes whose name contains
    it, such as ``"counter"`` for ``CounterTop``.
    """

    word_separators: str = " _-"
    """
    The characters that separate the words of a name and are ignored when matching.
    """

    def find(self, name: str) -> type[SemanticAnnotation]:
        """
        :param name: The name of an object, such as ``"cola"`` or ``"pringles_can"``.
        :return: The semantic annotation class with that name, or else the one concrete
            class whose name contains it.
        :raises UnknownSemanticAnnotationName: If no class has or contains that name.
        :raises AmbiguousSemanticAnnotationName: If several classes have that name, or
            none has it and several concrete classes contain it.
        """
        return self.select_single_match(
            name, self.classes_named(name) or self.concrete_classes_containing(name)
        )

    def find_place(self, name: str) -> type[SemanticAnnotation]:
        """
        Differs from :meth:`find` in that a name no class has exactly, but that contains
        the name of a room, refers to that room, such as ``"living room table"`` for
        :class:`LivingRoom`.

        :param name: The name of a place, such as ``"kitchen"`` or ``"living room
            table"``.
        :return: The class with that name, else the room the name contains, else the one
            concrete class whose name contains it.
        :raises UnknownSemanticAnnotationName: If no class matches the name.
        :raises AmbiguousSemanticAnnotationName: If the name contains several room
            names.
        """
        return self.select_single_match(
            name,
            self.classes_named(name)
            or self.rooms_mentioned(name)
            or self.concrete_classes_containing(name),
        )

    def classes_named(self, name: str) -> set[type[SemanticAnnotation]]:
        """
        :param name: The name of an object.
        :return: The semantic annotation classes with exactly that name.
        """
        comparable_name = self.comparable_name(name)
        return {
            annotation_class
            for annotation_class in recursive_subclasses(SemanticAnnotation)
            if self.comparable_name(annotation_class.__name__) == comparable_name
        }

    def concrete_classes_containing(self, name: str) -> set[type[SemanticAnnotation]]:
        """
        :param name: The name of an object.
        :return: The concrete semantic annotation classes whose name contains it.
        """
        comparable_name = self.comparable_name(name)
        return {
            annotation_class
            for annotation_class in recursive_subclasses(SemanticAnnotation)
            if comparable_name in self.comparable_name(annotation_class.__name__)
            and not inspect.isabstract(annotation_class)
        }

    def rooms_mentioned(self, name: str) -> set[type[Room]]:
        """
        :param name: The name of a place.
        :return: The concrete room classes whose name the place's name contains.
        """
        comparable_name = self.comparable_name(name)
        return {
            room_class
            for room_class in recursive_subclasses(Room)
            if self.comparable_name(room_class.__name__) in comparable_name
            and not inspect.isabstract(room_class)
        }

    def find_furniture_beside_room(self, name: str) -> type[SemanticAnnotation] | None:
        """
        :param name: The name of a place that contains the name of a room, such as
            ``"living room cupboard"``.
        :return: The class named by the rest of the name, such as :class:`Cupboard`;
            ``None`` if the name contains no single room or the rest names no class.
        """
        rooms = self.rooms_mentioned(name)
        if len(rooms) != 1:
            return None
        [room_class] = rooms
        furniture_name = self.comparable_name(name).replace(
            self.comparable_name(room_class.__name__), ""
        )
        return next(iter(self.classes_named(furniture_name)), None)

    def find_room_of_place(
        self, *, place_name: str, sentence: str
    ) -> type[Room] | None:
        """
        :param place_name: The name of a place in a room, such as ``"cupboard"``.
        :param sentence: What was said about the place, such as ``"Put it on the
            cupboard in the living room"``.
        :return: The class of the room the sentence names right before the place or,
            after ``in``, right after it; ``None`` if it names none or several.
        """
        separator = f"[{re.escape(self.word_separators)}]+"
        place_words = separator.join(
            re.escape(word) for word in re.split(separator, place_name)
        )
        rooms: set[type[Room]] = set()
        for mention in re.finditer(rf"\b{place_words}\b", sentence, re.IGNORECASE):
            words_before = self.comparable_name(sentence[: mention.start()])
            words_after = re.match(
                r"\s+in\s+(?:the\s+)?(.*)",
                sentence[mention.end() :],
                re.IGNORECASE | re.DOTALL,
            )
            rooms.update(
                room_class
                for room_class in self.rooms_mentioned(sentence)
                if words_before.endswith(self.comparable_name(room_class.__name__))
                or (
                    words_after is not None
                    and self.comparable_name(words_after[1]).startswith(
                        self.comparable_name(room_class.__name__)
                    )
                )
            )
        return next(iter(rooms)) if len(rooms) == 1 else None

    def select_single_match(
        self, name: str, matches: set[type[SemanticAnnotation]]
    ) -> type[SemanticAnnotation]:
        """
        :param name: The name the classes were found for.
        :param matches: The classes found for the name.
        :return: The only class found.
        :raises UnknownSemanticAnnotationName: If no class was found.
        :raises AmbiguousSemanticAnnotationName: If several classes were found.
        """
        if not matches:
            raise UnknownSemanticAnnotationName(name=name)
        if len(matches) > 1:
            raise AmbiguousSemanticAnnotationName(name=name, matches=list(matches))
        return next(iter(matches))

    def comparable_name(self, name: str) -> str:
        """
        :param name: A class name or object name.
        :return: The name in lower case without word separators.
        """
        return name.translate(str.maketrans("", "", self.word_separators)).lower()
