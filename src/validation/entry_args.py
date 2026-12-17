"""Translate editable Python settings into the existing argparse interface.

Explicit command-line arguments always take precedence over local settings.
No validation or model defaults are duplicated in the experiment internals.
"""
import sys


def resolve_argv(settings, argv=None):
    """Use script settings only when no explicit command-line arguments exist."""
    explicit = sys.argv[1:] if argv is None else list(argv)
    if explicit:
        return explicit
    args = []
    for key, value in settings.items():
        if value is None or value is False:
            continue
        flag = "--" + key.replace("_", "-")
        args.append(flag)
        if value is True:
            continue
        if isinstance(value, (tuple, list)):
            if not value:
                raise ValueError(f"{key}: use None to keep the parser default, not an empty list")
            args.extend(str(v) for v in value)
        else:
            args.append(str(value))
    return args
