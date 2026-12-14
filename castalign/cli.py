"""Command-line entry point: ``castalign graph [my_graph.db]``.

Also runs as ``python -m castalign graph [my_graph.db]``.
"""

import argparse


def main(argv=None):
    """Run the ``castalign`` command.

    Parameters
    ----------
    argv : list[str] or None, optional
        Arguments (without the program name); ``None`` uses ``sys.argv``.

    Returns
    -------
    int
        Exit code.
    """
    parser = argparse.ArgumentParser(prog="castalign", description="CASTalign tools.")
    commands = parser.add_subparsers(dest="command", required=True)
    graph = commands.add_parser("graph", help="Open a graph in the interactive graph window.")
    graph.add_argument("file", nargs="?", help="Graph file (.db, or a legacy .npz). Asks if omitted.")
    args = parser.parse_args(argv)
    if args.command == "graph":
        from .graph_window import run  # Imports Qt, so only when needed

        return run(args.file)
    return 0
