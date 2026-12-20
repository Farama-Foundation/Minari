from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Union

import numpy as np

from minari.dataset.step_data import StepData


@dataclass(frozen=True)
class EpisodeBuffer:
    """Contains the data of a single episode."""

    id: Optional[int] = None
    seed: Optional[int] = None
    options: Optional[dict] = None
    observations: Union[None, list, dict, tuple] = None
    actions: Union[None, list, dict, tuple] = None
    rewards: list = field(default_factory=list)
    terminations: list = field(default_factory=list)
    truncations: list = field(default_factory=list)
    infos: Optional[dict] = None

    def add_step_data(
        self, step_data: StepData, *, store_none: bool = True
    ) -> EpisodeBuffer:
        """Add step data dictionary to episode buffer.

        Keys for numeric scalars or arrays can appear or disappear in the info
        dictionary and its nested dictionaries. Missing values are filled with
        ``NaN``, and a key whose value is ``None`` counts as missing. A warning
        names the padded keys, and the keys that mix booleans and numbers. Arrays
        must keep the same shape at every step. Lists, and ``None`` inside tuples,
        are rejected. Use a ``StepDataCallback`` to convert them to NumPy arrays and
        to keep dictionary keys inside tuples consistent.

        If the step is rejected, the data already in the buffer is not changed. The
        rejected step is lost, so do not add later steps of the same episode.

        Args:
            step_data (StepData): dictionary with data for a single step
            store_none (bool): If True (default), a non-numeric scalar such as a
                string can be ``None`` in the reset info, and ``None`` is stored. Set
                to False for storage formats that can't store ``None``, such as HDF5.

        Returns:
            EpisodeBuffer: episode buffer with appended data

        Raises:
            ValueError: If the structure of the observation or the action changes, if
                a missing info can't be filled, if an info contains a list or a tuple
                with ``None``, or if an info changes its structure or shape, or
                changes between numeric and non-numeric values.
        """
        try:
            import jax.tree_util as jtu
        except ImportError:
            raise ImportError(
                'jax is not installed. Please install it using `pip install "minari[create]"`'
            )

        def _append(data, buffer):
            if isinstance(buffer, list):
                buffer.append(data)
                return buffer
            else:
                return [buffer, data]

        def _match(data, buffer):
            # Pair every value with its buffer. Raise an error if they don't match.
            leaves, structure = jtu.tree_flatten(data)
            return structure, leaves, structure.flatten_up_to(buffer)

        def _append_all(structure, leaves, buffers):
            return structure.unflatten(map(_append, leaves, buffers))

        # Check the whole step before appending anything, so that an error does not
        # leave the buffer with more observations than actions or rewards.
        observation, action = step_data["observation"], step_data["action"]
        reward = step_data["reward"]
        terminated, truncated = step_data["terminated"], step_data["truncated"]
        matched_infos = matched_observations = matched_actions = None
        info, buffered_infos = step_data["info"], self.infos
        # Key paths of the padded values, mapped to the kind of value that is
        # converted to float64, or to None if the dtype does not change.
        padded: dict[str, Optional[str]] = {}
        mixed: list[str] = []
        if buffered_infos is None:
            # There is no previous info, but the values must still be supported.
            _check_same_structure(info, info, has_series=False)
        else:
            if not _have_same_keys(info, buffered_infos):
                info, buffered_infos = self._pad_missing_infos(
                    info, buffered_infos, store_none, padded
                )
            _check_same_structure(
                info, buffered_infos, has_series=len(self) > 0, mixed=mixed
            )
            matched_infos = _match(info, buffered_infos)
        if self.observations is not None:
            matched_observations = _match(observation, self.observations)
        if self.actions is not None:
            matched_actions = _match(action, self.actions)
        # Warn only about a step that is accepted.
        _warn_about_infos(padded, mixed)

        if matched_observations is None:
            observations = observation
        else:
            observations = _append_all(*matched_observations)

        if matched_actions is None:
            actions = jtu.tree_map(lambda x: [x], action)
        else:
            actions = _append_all(*matched_actions)

        if matched_infos is None:
            infos = jtu.tree_map(lambda x: [x], info)
        else:
            infos = _append_all(*matched_infos)

        self.rewards.append(reward)
        self.terminations.append(terminated)
        self.truncations.append(truncated)

        return EpisodeBuffer(
            id=self.id,
            seed=self.seed,
            options=self.options,
            observations=observations,
            actions=actions,
            rewards=self.rewards,
            terminations=self.terminations,
            truncations=self.truncations,
            infos=infos,
        )

    def _pad_missing_infos(
        self,
        info: Any,
        buffer: Any,
        store_none: bool,
        padded: dict[str, Optional[str]],
        path: str = "",
    ) -> tuple[Any, Any]:
        """Give the info of a step and the buffered infos the same dictionary keys.

        A key that the step does not provide gets a ``NaN`` entry for this step,
        and a key that the buffer does not know yet gets a ``NaN`` entry for each
        info that is already stored. A key whose value is ``None`` counts as not
        provided, except for a non-numeric scalar that is ``None`` at reset: if
        ``store_none`` is True, the buffer keeps that ``None``. The path of each
        padded value is added to ``padded``.
        """
        if not (isinstance(info, dict) and isinstance(buffer, dict)):
            return info, buffer

        import jax.tree_util as jtu

        def is_list(x):
            return isinstance(x, list)

        # Until the first step is added, the buffer holds the reset info as it is.
        # After that, every list in it is a series with one entry per stored info,
        # because infos that contain lists are rejected.
        has_series = len(self.rewards) > 0
        none_at_reset = set()
        if store_none and not has_series:
            none_at_reset = {key for key, value in buffer.items() if value is None}
        info = {key: value for key, value in info.items() if value is not None}
        buffer = {key: value for key, value in buffer.items() if value is not None}
        for key in [*buffer, *(key for key in info if key not in buffer)]:
            key_path = f"{path}/{key}" if path else str(key)
            if key not in info:
                info[key] = jtu.tree_map_with_path(
                    lambda leaf_path, value: _missing_like(
                        value[-1] if has_series and is_list(value) else value,
                        _join_key_path(key_path, leaf_path),
                        padded,
                    ),
                    buffer[key],
                    is_leaf=is_list,
                )
            elif key in none_at_reset and _is_non_numeric_scalar(info[key]):
                buffer[key] = None
            elif key not in buffer:
                missing = jtu.tree_map_with_path(
                    lambda leaf_path, value: _missing_like(
                        value, _join_key_path(key_path, leaf_path), padded
                    ),
                    info[key],
                    is_leaf=is_list,
                )
                if has_series:
                    # Use the length of the buffered series, or one entry per
                    # observation if there is none yet.
                    series = jtu.tree_leaves(self.infos, is_leaf=is_list)
                    num_entries = len(series[0]) if series else len(self.rewards) + 1
                    missing = jtu.tree_map(lambda value: [value] * num_entries, missing)
                buffer[key] = missing
            else:
                info[key], buffer[key] = self._pad_missing_infos(
                    info[key], buffer[key], store_none, padded, key_path
                )

        return info, buffer

    def __len__(self) -> int:
        """Buffer length."""
        return len(self.rewards)


def _have_same_keys(info: Any, buffer: Any) -> bool:
    """Check that a nested info can be appended to the buffer without padding."""
    if info is None or buffer is None:
        # Padding handles a key whose value is None as a missing key.
        return False
    if not (isinstance(info, dict) and isinstance(buffer, dict)):
        return True
    if type(info) is not dict or type(buffer) is not dict:
        # Padding stores plain dictionaries, and JAX does not match them with
        # subclasses such as `OrderedDict`. Let padding convert both sides.
        return False
    return info.keys() == buffer.keys() and all(
        _have_same_keys(value, buffer[key]) for key, value in info.items()
    )


def _check_same_structure(
    info: Any,
    buffer: Any,
    has_series: bool,
    path: str = "",
    in_tuple: bool = False,
    mixed: Optional[list[str]] = None,
) -> None:
    """Check that every value is compatible with the buffered one.

    The structure and the shape must be the same. A value can't change between
    numeric and non-numeric. Lists, and ``None`` inside tuples, are not supported.
    The path of a value that changes between boolean and another number is added
    to ``mixed``.

    If ``has_series`` is False, the buffer holds the reset info as it is. Otherwise,
    it holds a list with one entry per stored info in place of every value.
    """
    if in_tuple and (info is None or buffer is None):
        # Padding only handles dictionary keys, and the storages can't store this.
        raise ValueError(
            f"The info key '{path}' is None in this step or in the reset info. Minari "
            "does not support None inside tuples. Use a StepDataCallback to replace "
            "it, for example with NaN."
        )
    elif isinstance(info, list):
        raise ValueError(
            f"The info key '{path}' has a value of type list. Minari does not support "
            "lists in infos. Use a StepDataCallback to convert the list to a NumPy "
            "array."
        )
    elif isinstance(info, (dict, tuple)):
        same_structure = type(info) is type(buffer) and len(info) == len(buffer)
        if same_structure and isinstance(info, dict):
            same_structure = info.keys() == buffer.keys()
        if same_structure:
            keys = info if isinstance(info, dict) else range(len(info))
            for key in keys:
                key_path = f"{path}/{key}" if path else str(key)
                _check_same_structure(
                    info[key],
                    buffer[key],
                    has_series,
                    key_path,
                    in_tuple=in_tuple or isinstance(info, tuple),
                    mixed=mixed,
                )
            return
    elif info is None:
        # Padding removes None, except if there is no buffered info to compare with.
        same_structure = buffer is None
    else:
        same_structure = not has_series or (isinstance(buffer, list) and bool(buffer))
        previous = buffer[-1] if has_series and same_structure else buffer
        # A list of lists, dictionaries or tuples is not a series of values.
        same_structure &= not isinstance(previous, (dict, list, tuple))
        if same_structure:
            shape = tuple(getattr(info, "shape", ()))
            previous_shape = tuple(getattr(previous, "shape", ()))
            if shape != previous_shape:
                raise ValueError(
                    f"The info key '{path}' has shape {shape}, but its previous "
                    f"value has shape {previous_shape}. Infos must keep the same "
                    "shape at every step. Use a StepDataCallback to give the values "
                    "a fixed shape."
                )
            # Only the reset info can have None here: see `_pad_missing_infos`.
            if previous is not None and _is_numeric(info) != _is_numeric(previous):
                raise ValueError(
                    f"The info key '{path}' has a value of type "
                    f"{type(info).__name__}, but its previous value has type "
                    f"{type(previous).__name__}. Infos can't change between numeric "
                    "and non-numeric values. Use a StepDataCallback to give the values "
                    "a fixed type."
                )
            if (
                mixed is not None
                and previous is not None
                and _mixes_booleans(info, previous)
            ):
                mixed.append(path)

    if not same_structure:
        raise ValueError(
            f"The info key '{path}' has a value of type {type(info).__name__} that "
            "does not have the same structure as its previous value. Infos can't "
            "change between single values, tuples and dictionaries, and tuples must "
            "keep the same length and the same nested keys. Use a StepDataCallback to "
            "give the values a fixed structure."
        )


def _is_numeric(value: Any) -> bool:
    """Check if a value is a boolean, a number, or an array of them."""
    if isinstance(value, (bool, int, float, complex)):
        return True
    return np.asarray(value).dtype.kind in "biufc"


def _is_non_numeric_scalar(value: Any) -> bool:
    """Check if a value is a scalar, such as a string, that NaN can't replace."""
    if isinstance(value, (dict, list, tuple, np.ndarray)):
        return False
    return not _is_numeric(value)


def _is_boolean(value: Any) -> bool:
    return np.asarray(value).dtype.kind == "b"


def _is_all_nan(value: Any) -> bool:
    array = np.asarray(value)
    return array.dtype.kind == "f" and bool(np.isnan(array).all())


def _mixes_booleans(value: Any, previous: Any) -> bool:
    """Check if one value is boolean and the other is another number.

    A ``NaN`` that fills a missing boolean does not count as a number.
    """
    if not (_is_numeric(value) and _is_numeric(previous)):
        return False
    if _is_all_nan(value) or _is_all_nan(previous):
        return False
    return _is_boolean(value) != _is_boolean(previous)


def _join_key_path(key_path: str, leaf_path: tuple) -> str:
    """Add a JAX key path inside the value of ``key_path`` to it."""
    names = [str(getattr(key, "key", getattr(key, "idx", key))) for key in leaf_path]
    return "/".join([key_path, *names])


def _format_keys(key_paths: Iterable[str]) -> str:
    return ", ".join(f"'{key_path}'" for key_path in key_paths)


def _warn_about_infos(padded: dict[str, Optional[str]], mixed: list[str]):
    """Warn about info values that are stored differently from how they are given.

    Python shows a warning with the same text only once by default, so a key is
    named again only if the set of keys changes.
    """
    # Point the warning at the code that calls `DataCollector.step`.
    stacklevel = 4
    if padded:
        message = (
            f"The info keys {_format_keys(sorted(padded))} are missing or None at some "
            "steps, so Minari fills the missing steps with NaN."
        )
        converted = {
            kind: sorted(key for key, value in padded.items() if value == kind)
            for kind in ("integer", "boolean")
        }
        if converted["integer"]:
            message += (
                f" The integer values of {_format_keys(converted['integer'])} are "
                "stored as float64 in the episodes where they are padded, so integers "
                "with an absolute value above 2**53 lose precision."
            )
        if converted["boolean"]:
            message += (
                f" The boolean values of {_format_keys(converted['boolean'])} are "
                "stored as float64 in the episodes where they are padded. NaN is "
                "truthy, so check them with np.isnan."
            )
        message += (
            " Minari pads later episodes in the same way, and does not repeat this "
            "warning for the same keys. Use a StepDataCallback to provide a value at "
            "every step."
        )
        warnings.warn(message, UserWarning, stacklevel=stacklevel)
    if mixed:
        warnings.warn(
            f"The info keys {_format_keys(sorted(set(mixed)))} change between "
            "booleans and other numbers, so Minari stores them as numbers: True is 1 "
            "and False is 0. Use a StepDataCallback to give the values a fixed type.",
            UserWarning,
            stacklevel=stacklevel,
        )


def _missing_like(value: Any, key_path: str, padded: dict[str, Optional[str]]) -> Any:
    """Return the ``NaN`` filling for a step in which ``value`` is not provided.

    The path of the value is added to ``padded``.
    """
    # A list is buffered element by element, so it can't be filled as one value.
    dtype = np.dtype(object) if isinstance(value, list) else np.asarray(value).dtype
    if dtype.kind in "biu":
        # Integers and booleans can't hold NaN.
        padded[key_path] = "boolean" if dtype.kind == "b" else "integer"
        dtype = np.dtype(np.float64)
    elif dtype.kind not in "fc":
        value_type = type(value).__name__
        if isinstance(value, list):
            hint = "convert the list to a numeric NumPy array"
        else:
            value_type += f" with dtype {dtype}"
            hint = "provide a value at every step"
        raise ValueError(
            f"The info key '{key_path}' is missing or None at some steps, and its "
            f"values of type {value_type} can't be filled with NaN. Only numeric "
            "scalars and numeric NumPy arrays can be missing at some steps. Use a "
            f"StepDataCallback to {hint}."
        )
    else:
        padded.setdefault(key_path, None)
    missing = np.full(np.shape(value), np.nan, dtype=dtype)
    return missing if isinstance(value, np.ndarray) else missing[()]
