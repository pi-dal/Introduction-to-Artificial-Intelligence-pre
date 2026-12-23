# Project Agent Guidelines

- When making UI or using components, always check if components from `@antfu/design` can be reused, before making new components or creating inline DOM elements.
- Prefer semantic tokens from `@antfu/design` (`bg-base`, `bg-raised`, `bg-sunken`, `color-base`, `color-muted`, `border-base`, `color-active`) and preserve full light/dark mode parity.
- Python packages are managed with `uv`; Node/Vue/Slidev packages are managed with `pnpm`.
