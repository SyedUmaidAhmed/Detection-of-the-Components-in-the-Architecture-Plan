"""Allow `python -m symbol_matcher ...` to call the CLI."""
from .cli import main

raise SystemExit(main())
