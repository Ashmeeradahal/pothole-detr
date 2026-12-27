set shell := ["bash", "-uc"]

default:
    @just --list

# Install dependencies, the training extra and the git hooks
setup:
    uv sync --all-groups --extra train
    uv run pre-commit install --install-hooks --hook-type pre-commit --hook-type commit-msg

# Run ruff, ty and the other hooks on every file
lint:
    uv run pre-commit run --all-files

test *ARGS:
    uv run pytest {{ARGS}}
