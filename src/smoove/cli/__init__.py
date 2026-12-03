"""CLI for smoove."""

import typer

app = typer.Typer(
    name="smoove",
    help="Miscellaneous fast smoothing utilities",
    no_args_is_help=True,
)


@app.callback()
def callback() -> None:
    """Miscellaneous fast smoothing utilities"""
    pass


# Register subcommands below. Imports go here (bottom) to avoid circular imports.
from smoove.cli.onboard import onboard  # noqa: E402

app.command(name="onboard")(onboard)

__all__ = ["app"]
