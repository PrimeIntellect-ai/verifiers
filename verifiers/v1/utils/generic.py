"""Generic helpers shared across v1 modules."""

from typing import TypeVar, get_args, get_origin

from pydantic import BaseModel, ValidationError

from verifiers.v1.configs.sampling import SamplingConfig

T = TypeVar("T")


def prefix_validation_error(e: ValidationError, prefix: tuple) -> ValidationError:
    """`e` with `prefix` prepended to every error's loc. A sub-model validated
    inside a `mode="before"` validator surfaces its errors at the validator's own
    loc, so without re-raising prefixed the CLI renders a flag path missing the
    segments the user actually typed."""
    return ValidationError.from_exception_data(
        e.title,
        [
            {**err, "loc": prefix + tuple(err["loc"])}
            for err in e.errors(include_url=False)
        ],
    )


def deep_merge(base: dict, override: dict) -> dict:
    """`override` onto `base`, recursing into dicts, so a partial nested override
    keeps the untouched keys of the declared default. An override that switches a
    subtree's discriminator (`id`/`type`) replaces the subtree wholesale — the old
    plugin's fields must not leak into the new type's validation."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            switched = any(
                k in value and k in merged[key] and value[k] != merged[key][k]
                for k in ("id", "type")
            )
            merged[key] = value if switched else deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def merge_defaults(defaults: BaseModel, raw: dict | None) -> dict:
    """Fill in a raw config block with the values that `defaults` sets, e.g. a
    group's shared knobs under each member's own block.

    - Only fields that were set on `defaults` are filled in; its plain defaults are not.
    - Nested blocks are filled in key by key; a value already in `raw` is kept.
    - If `raw` names a different `id`/`type` for a block (at any depth), that block is
      taken from `raw` alone, so one plugin's fields never leak into another's.

    For example, with `defaults` set to `algo = {type = "grpo", kl = 0.1}`:
    `{}` becomes `{type = "grpo", kl = 0.1}`, `{kl = 0.5}` becomes
    `{type = "grpo", kl = 0.5}`, and `{type = "max_rl"}` stays `{type = "max_rl"}`.
    """
    raw = dict(raw or {})
    if isinstance(defaults, SamplingConfig):
        raw = SamplingConfig.model_validate(raw).model_dump(exclude_unset=True)
    identity = {
        k: getattr(defaults, k)
        for k in ("id", "type")
        if k in type(defaults).model_fields
    }
    if any(key in raw and raw[key] != value for key, value in identity.items()):
        return raw
    for name, value in defaults:
        if isinstance(value, BaseModel) and isinstance(raw.get(name), dict):
            raw[name] = merge_defaults(value, raw[name])
    block = {**identity, **_dump_set(defaults)}
    return deep_merge(block, raw)


def _dump_set(config: BaseModel) -> dict:
    """The fields set on `config`, including extra fields, as a nested dict. A
    sub-config the parent did not set still counts when its own fields changed after
    construction (pydantic then leaves the parent's field unmarked), but not when it
    only matches the field's default, which may itself be built with arguments. A
    dumped sub-config always includes its `id`/`type`, because `deep_merge` detects a
    switch only when both sides name it."""
    dump = {}
    for name, field in type(config).model_fields.items():
        value = getattr(config, name)
        if isinstance(value, BaseModel):
            nested = _dump_set(value)
            if name not in config.model_fields_set:
                default = field.get_default(
                    call_default_factory=True, validated_data=config.__dict__
                )
                if isinstance(default, BaseModel) and nested == _dump_set(default):
                    continue
            if nested or name in config.model_fields_set:
                keys = [k for k in ("id", "type") if k in type(value).model_fields]
                dump[name] = {**{k: getattr(value, k) for k in keys}, **nested}
        elif name in config.model_fields_set:
            dump[name] = config.model_dump(include={name})[name]
    # Extra fields of an `extra="allow"` model exist only because they were set.
    dump.update(config.model_dump(include=set(config.model_extra or {})))
    return dump


def concrete_type(
    cls: type, bound: type[T], *, origin: type | None = None
) -> type[T] | None:
    """Find a concrete bounded type through `cls`'s MRO, most-derived first."""
    if origin is not None:

        def resolve(base, bindings: dict) -> type[T] | None:
            parent = get_origin(base) or base
            if not isinstance(parent, type) or not issubclass(parent, origin):
                return None
            args = tuple(bindings.get(arg, arg) for arg in get_args(base))
            if parent is origin:
                return next(
                    (
                        arg
                        for arg in args
                        if isinstance(arg, type) and issubclass(arg, bound)
                    ),
                    None,
                )
            bindings = {
                **bindings,
                **dict(zip(getattr(parent, "__parameters__", ()), args)),
            }
            ancestors = parent.__dict__.get("__orig_bases__", parent.__bases__)
            # A direct declaration overrides the declarations inherited from other bases.
            for ancestor in sorted(
                ancestors, key=lambda base: get_origin(base) is not origin
            ):
                if concrete := resolve(ancestor, bindings):
                    return concrete
            return None

        return resolve(cls, {})
    for klass in cls.__mro__:
        for base in getattr(klass, "__orig_bases__", ()):
            for arg in get_args(base):
                if isinstance(arg, type) and issubclass(arg, bound):
                    return arg
    return None
